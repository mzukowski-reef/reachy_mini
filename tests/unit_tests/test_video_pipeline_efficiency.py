"""Regression tests for keeping camera processing below the capture rate."""

from __future__ import annotations

import logging
import time
from threading import Lock
from unittest.mock import MagicMock

import gi

import reachy_mini.media.media_server as media_server_module

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

from reachy_mini.media.camera_constants import ReachyMiniLiteCamSpecs  # noqa: E402
from reachy_mini.media.camera_gstreamer import GStreamerCamera  # noqa: E402
from reachy_mini.media.media_server import GstMediaServer  # noqa: E402
from reachy_mini.media.webrtc_client_gstreamer import GstWebRTCClient  # noqa: E402

Gst.init([])


def _make_server(monkeypatch) -> GstMediaServer:  # type: ignore[no-untyped-def]
    monkeypatch.setenv("REACHY_MINI_PROCESSING_SIZE", "960x540")
    monkeypatch.setenv("REACHY_MINI_PROCESSING_FRAMERATE", "15")
    server = object.__new__(GstMediaServer)
    server._logger = logging.getLogger("test_video_pipeline_efficiency")
    server.camera_specs = ReachyMiniLiteCamSpecs()
    server._resolution = server.camera_specs.default_resolution
    server._video_ipc_enabled = True
    server._camera_auto_exposure_priority = False
    server._video_consumers = set()
    server._video_consumers_lock = Lock()
    server._video_demand_gate = None
    server._video_demand_selector = None
    server._video_camera_pad = None
    server._video_idle_pad = None
    server._loop = MagicMock()
    server._bus_sender = MagicMock()
    server._configure_processing_video()
    return server


def _factory_names(elements: list[Gst.Element]) -> list[str]:
    return [element.get_factory().get_name() for element in elements]


def test_v4l2_drops_compressed_frames_before_jpeg_decode(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Drop excess compressed frames before invoking the JPEG decoder."""
    server = _make_server(monkeypatch)

    elements = server._build_v4l2_source("/dev/video-test")

    assert _factory_names(elements) == [
        "v4l2src",
        "capsfilter",
        "queue",
        "videorate",
        "capsfilter",
        "tee",
        "jpegdec",
        "videoscale",
        "videoconvert",
    ]
    source = elements[0]
    assert source.get_property("do-timestamp") is True
    queue = elements[2]
    assert queue.get_name() == "source_mjpeg_queue"
    assert int(queue.get_property("leaky")) == 2
    assert queue.get_property("max-size-buffers") == 1
    assert queue.get_property("max-size-bytes") == 0
    assert queue.get_property("max-size-time") == 0
    assert queue.get_property("flush-on-eos") is True
    limiter = elements[3]
    assert limiter.get_property("drop-only") is True
    assert limiter.get_property("max-rate") == 15
    assert limiter.get_property("qos") is True
    limited_caps = elements[4].get_property("caps").to_string()
    assert "image/jpeg" in limited_caps
    assert "framerate=(fraction)15/1" in limited_caps
    assert elements[5].get_name() == "still_tee"
    decoder = elements[6]
    assert decoder.get_property("qos") is True


def test_noncritical_video_probe_lowers_streaming_thread_priority(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Demote the GStreamer task itself, not the thread building the pipeline."""
    server = _make_server(monkeypatch)
    element = MagicMock()
    src_pad = MagicMock()
    element.get_static_pad.return_value = src_pad
    sched_setscheduler = MagicMock()
    setpriority = MagicMock()
    monkeypatch.setattr(media_server_module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(media_server_module, "get_native_id", lambda: 1234)
    monkeypatch.setattr(
        media_server_module.os,
        "sched_setscheduler",
        sched_setscheduler,
    )
    monkeypatch.setattr(media_server_module.os, "setpriority", setpriority)

    server._deprioritize_streaming_thread_once(element, label="test-video")

    src_pad.add_probe.assert_called_once()
    probe_type, callback, user_data = src_pad.add_probe.call_args.args
    assert probe_type == Gst.PadProbeType.BUFFER
    assert callback(MagicMock(), MagicMock(), user_data) == Gst.PadProbeReturn.REMOVE
    sched_setscheduler.assert_called_once_with(
        1234,
        media_server_module.os.SCHED_IDLE,
        media_server_module.os.sched_param(0),
    )
    setpriority.assert_called_once_with(
        media_server_module.os.PRIO_PROCESS,
        1234,
        media_server_module.NONCRITICAL_VIDEO_THREAD_NICE,
    )


def test_shared_raw_stream_uses_processing_geometry(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Publish configured processing geometry to all downstream branches."""
    server = _make_server(monkeypatch)

    caps = server._processing_raw_caps().to_string()

    assert "width=(int)960" in caps
    assert "height=(int)540" in caps
    assert "framerate=(fraction)15/1" in caps


def test_rpi_h264_bitrate_follows_the_processing_area() -> None:
    """The Pi encoder rejects small frames at the 720p rate (5 Mbit/s)."""
    assert media_server_module.rpi_h264_bitrate(1280, 720) == 5_000_000
    assert media_server_module.rpi_h264_bitrate(480, 270) == 703_125
    assert media_server_module.rpi_h264_bitrate(640, 360) == 1_250_000
    assert media_server_module.rpi_h264_bitrate(1920, 1080) == 5_000_000


def test_rpi_encoder_branch_uses_the_processing_bitrate(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """The hardware encoder gets the bitrate of the processing stream's size."""
    server = _make_server(monkeypatch)
    made: dict[str, MagicMock] = {}

    def make(factory: str, name: str | None = None) -> MagicMock:
        element = MagicMock(name=factory)
        made.setdefault(factory, element)
        return element

    monkeypatch.setattr(media_server_module.Gst.ElementFactory, "make", make)

    server._build_rpi_encoder_branch(MagicMock(), MagicMock(), MagicMock())

    controls = next(
        call.args[1]
        for call in made["v4l2h264enc"].set_property.call_args_list
        if call.args[0] == "extra-controls"
    )
    assert server.processing_resolution == (960, 540)
    assert controls.get_value("video_bitrate") == media_server_module.rpi_h264_bitrate(
        960, 540
    )


def test_webrtc_client_does_not_upscale_to_camera_default() -> None:
    """Keep the daemon's negotiated geometry in the WebRTC client."""
    client = object.__new__(GstWebRTCClient)
    client._appsink_video = Gst.ElementFactory.make("appsink")
    client._doa = MagicMock()
    client._loop = MagicMock()
    client._bus_record = MagicMock()

    client._configure_video_sink_caps()

    caps = client._appsink_video.get_property("caps").to_string()
    assert caps == "video/x-raw, format=(string)BGR"
    assert client._appsink_video.get_property("sync") is False


def test_webrtc_client_bounds_received_media_backlog() -> None:
    """Discard stale decoded media before conversion and application delivery."""
    client = object.__new__(GstWebRTCClient)
    client._pipeline_record = Gst.Pipeline.new("test-receive-backlog")
    client._appsink_video = Gst.ElementFactory.make("appsink")
    client._appsink_audio = Gst.ElementFactory.make("appsink")
    client._loop = MagicMock()
    client._bus_record = MagicMock()
    client._configure_video_sink_caps()
    client._appsink_video.set_property("drop", True)
    client._appsink_video.set_property("max-buffers", 1)
    client._pipeline_record.add(client._appsink_video)
    source = Gst.ElementFactory.make("fakesrc")
    assert source is not None
    client._pipeline_record.add(source)
    pad = MagicMock()
    pad.get_name.return_value = "video_0"
    pad.link.side_effect = source.get_static_pad("src").link

    client._webrtcsrc_pad_added_cb(MagicMock(), pad)

    queue = client._pipeline_record.get_by_name("receive_video_queue")
    assert queue is not None
    assert int(queue.get_property("leaky")) == 2
    assert queue.get_property("max-size-buffers") == 1
    assert queue.get_property("max-size-bytes") == 0
    assert queue.get_property("max-size-time") == 0
    assert queue.get_property("flush-on-eos") is True
    assert all(
        element.get_factory().get_name() != "videorate"
        for element in client._iterate_gst(client._pipeline_record.iterate_elements())
    )


def test_webrtc_client_buffers_rtp_scheduler_jitter() -> None:
    """Keep complete keyframe bursts when the local process is descheduled."""
    client = object.__new__(GstWebRTCClient)
    client._doa = MagicMock()
    client._loop = MagicMock()
    client._bus_record = MagicMock()
    source = Gst.Bin.new("test-webrtc-source")
    webrtcbin = Gst.ElementFactory.make("webrtcbin", "webrtcbin0")
    assert source is not None
    assert webrtcbin is not None
    source.add(webrtcbin)

    client._configure_webrtcbin(source)

    assert webrtcbin.get_property("latency") == 200


def test_webrtc_vp8_encoder_limits_reference_error_propagation(
    monkeypatch,  # type: ignore[no-untyped-def]
) -> None:
    """Recover from a damaged VP8 reference without waiting for the default GOP."""
    server = _make_server(monkeypatch)
    encoder = Gst.ElementFactory.make("vp8enc")
    assert encoder is not None

    server._encoder_setup(MagicMock(), "peer-a", "video_0", encoder)

    assert encoder.get_property("keyframe-max-dist") == 30
    assert int(encoder.get_property("error-resilient")) == 1
    assert encoder.get_property("deadline") == 1
    assert encoder.get_property("cpu-used") == 8
    assert encoder.get_property("threads") == 1
    assert encoder.get_property("dropframe-threshold") == 30


def test_incoming_audio_pipeline_discards_stale_playback(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Bound playback debt so CPU starvation cannot trigger catch-up bursts."""
    server = _make_server(monkeypatch)
    appsrc = Gst.ElementFactory.make("appsrc")
    queue = Gst.ElementFactory.make("queue")
    sink = Gst.ElementFactory.make("fakesink")
    assert appsrc is not None
    assert queue is not None
    assert sink is not None

    server._configure_incoming_audio_appsrc(appsrc)
    server._configure_incoming_audio_queue(queue)
    server._configure_incoming_audio_sink(sink)

    assert appsrc.get_property("block") is False
    assert appsrc.get_property("max-buffers") == 20
    assert appsrc.get_property("max-bytes") == 0
    assert appsrc.get_property("max-time") == 350 * Gst.MSECOND
    assert int(appsrc.get_property("leaky-type")) == 2
    assert int(queue.get_property("leaky")) == 2
    assert queue.get_property("max-size-buffers") == 20
    assert queue.get_property("max-size-bytes") == 0
    assert queue.get_property("max-size-time") == 350 * Gst.MSECOND
    assert queue.get_property("flush-on-eos") is True
    assert sink.get_property("max-lateness") == 300 * Gst.MSECOND
    assert sink.get_property("qos") is True


def test_ipc_client_does_not_upscale_to_camera_default() -> None:
    """Keep the daemon's negotiated geometry in the local IPC client."""
    client = object.__new__(GStreamerCamera)
    client._appsink_video = Gst.ElementFactory.make("appsink")

    client._configure_video_sink_caps()

    caps = client._appsink_video.get_property("caps").to_string()
    assert caps == "video/x-raw, format=(string){ NV12, I420, BGR }"


def test_video_pipeline_omits_disabled_ipc_branch(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Avoid all local BGR conversion when video IPC is disabled."""
    server = _make_server(monkeypatch)
    server._video_ipc_enabled = False
    pipeline = Gst.Pipeline.new("test-no-video-ipc")
    sink = Gst.ElementFactory.make("fakesink")
    pipeline.add(sink)

    server._configure_video("/dev/video-test", pipeline, sink)

    assert pipeline.get_by_name("queue_ipc") is None
    assert pipeline.get_by_name("ipc_videoconvert") is None
    queue_webrtc = pipeline.get_by_name("queue_webrtc")
    assert queue_webrtc is not None
    assert queue_webrtc.get_property("leaky") == 2
    assert queue_webrtc.get_property("max-size-buffers") == 1
    assert queue_webrtc.get_property("max-size-bytes") == 0
    assert queue_webrtc.get_property("max-size-time") == 0
    gate = pipeline.get_by_name("video_demand_gate")
    assert gate is not None
    assert pipeline.get_by_name("video_demand_selector") is not None
    assert gate.get_property("drop") is True

    server._set_video_consumer_active("peer-a", active=True)
    assert gate.get_property("drop") is False

    server._set_video_consumer_active("peer-a", active=False)
    assert gate.get_property("drop") is True


def _active_pad_when(selector: Gst.Element, expected: Gst.Pad | None) -> Gst.Pad | None:
    """Return the selector's active pad once it is `expected`, or after 5 s.

    GStreamer 1.28 takes a pad set as active once frames flow through it:
    before the stream starts it reports no active pad, though the one set is
    the one it starts with. 1.24 reports a pad as soon as it is set.
    """
    deadline = time.monotonic() + 5.0
    pad = selector.get_property("active-pad")
    while pad != expected and time.monotonic() < deadline:
        time.sleep(0.01)
        pad = selector.get_property("active-pad")
    return pad


def test_demand_selector_feeds_idle_frames_until_a_peer_watches(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Black idle frames pass until a WebRTC peer consumes video, the camera's while it does."""
    server = _make_server(monkeypatch)
    server._video_ipc_enabled = False
    server._video_demand_gate = Gst.ElementFactory.make("valve")
    pipeline = Gst.Pipeline.new("test-video-demand-selector")
    camera = Gst.ElementFactory.make("videotestsrc")
    camera.set_property("is-live", True)
    sink = Gst.ElementFactory.make("fakesink")
    pipeline.add(camera)
    pipeline.add(sink)
    selector = server._build_video_demand_selector(camera, pipeline)
    assert selector.link(sink)

    pipeline.set_state(Gst.State.PLAYING)
    try:
        idle = server._video_idle_pad
        assert _active_pad_when(selector, idle) == idle

        server._set_video_consumer_active("peer-a", active=True)
        camera_pad = server._video_camera_pad
        assert _active_pad_when(selector, camera_pad) == camera_pad

        server._set_video_consumer_active("peer-a", active=False)
        assert _active_pad_when(selector, idle) == idle
    finally:
        pipeline.set_state(Gst.State.NULL)


def test_webrtc_demand_gate_wraps_expensive_jpeg_processing(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Decode camera frames only while at least one WebRTC peer consumes video."""
    server = _make_server(monkeypatch)
    server._video_ipc_enabled = False

    elements = server._build_v4l2_source("/dev/video-test")

    assert _factory_names(elements) == [
        "v4l2src",
        "capsfilter",
        "queue",
        "videorate",
        "capsfilter",
        "tee",
        "valve",
        "jpegdec",
        "videoscale",
        "videoconvert",
    ]
    gate = elements[6]
    assert gate.get_property("drop") is True

    server._set_video_consumer_active("peer-a", active=True)
    assert gate.get_property("drop") is False

    server._set_video_consumer_active("peer-b", active=True)
    server._set_video_consumer_active("peer-a", active=False)
    assert gate.get_property("drop") is False

    server._set_video_consumer_active("peer-b", active=False)
    assert gate.get_property("drop") is True
