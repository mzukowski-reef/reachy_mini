"""Stills, photos and raw frames beside the camera stream."""

from __future__ import annotations

import logging
import platform
import struct
import time
from threading import Lock
from typing import Any
from unittest.mock import MagicMock

import gi
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import reachy_mini.media.media_server as media_server_module
import reachy_mini.media.raw_frames as raw_frames_module
from reachy_mini.daemon.app.dependencies import get_daemon
from reachy_mini.daemon.app.routers import camera as camera_router
from reachy_mini.daemon.daemon import CameraFrames
from reachy_mini.media.camera_constants import (
    GenericWebcamSpecs,
    ReachyMiniLiteCamSpecs,
    ReachyMiniWirelessCamSpecs,
)
from reachy_mini.media.camera_stills import (
    CameraMode,
    StillOutput,
    build_still_branch,
)
from reachy_mini.media.gstreamer_utils import get_raw_video_frame
from reachy_mini.media.media_server import GstMediaServer
from reachy_mini.media.raw_frames import (
    RawFrame,
    i420_to_bgr,
    nv12_to_bgr,
    pack_planes,
)

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

Gst.init([])

LOGGER = logging.getLogger("test_camera_stills")


def _jpeg_size(jpeg: bytes) -> tuple[int, int]:
    """Return the width and height a baseline JPEG's SOF0 header gives."""
    assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
    position = 2
    while position < len(jpeg):
        marker, length = struct.unpack(">HH", jpeg[position : position + 4])
        if marker == 0xFFC0:
            height, width = struct.unpack(">HH", jpeg[position + 5 : position + 9])
            return width, height
        position += 2 + length
    raise AssertionError("no SOF0 header")


def _sample(width: int, height: int, pts: int) -> Gst.Sample:
    buffer = Gst.Buffer.new_wrapped(bytes(width * height * 3 // 2))
    buffer.pts = pts
    caps = Gst.Caps.from_string(
        f"video/x-raw,format=I420,width={width},height={height},colorimetry=bt601"
    )
    return Gst.Sample.new(buffer, caps, None, None)


class _FakeSink:
    """An appsink that hands out prepared samples."""

    def __init__(self, samples: list[Gst.Sample]) -> None:
        self.samples = list(samples)

    def try_pull_sample(self, timeout: int) -> Gst.Sample | None:
        del timeout
        return self.samples.pop(0) if self.samples else None


@pytest.mark.parametrize("pixel_format", ["I420", "NV12"])
def test_raw_frame_checks_its_size(pixel_format: str) -> None:
    """A frame's bytes must fit its format and size."""
    RawFrame(format=pixel_format, width=4, height=2, data=bytes(12))
    with pytest.raises(ValueError):
        RawFrame(format=pixel_format, width=4, height=2, data=bytes(11))
    with pytest.raises(ValueError):
        RawFrame(format=pixel_format, width=3, height=2, data=bytes(9))
    with pytest.raises(ValueError):
        RawFrame(format="YUY2", width=4, height=2, data=bytes(16))


@pytest.mark.parametrize(
    ("pixel_format", "convert", "code"),
    [
        ("I420", i420_to_bgr, "COLOR_YUV2BGR_I420"),
        ("NV12", nv12_to_bgr, "COLOR_YUV2BGR_NV12"),
    ],
)
def test_numpy_yuv_conversion_matches_opencv(
    monkeypatch: pytest.MonkeyPatch, pixel_format: str, convert: Any, code: str
) -> None:
    """Without OpenCV the SDK converts as OpenCV does, within two levels."""
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(3)
    width, height = 48, 32
    planes = rng.integers(16, 236, width * height * 3 // 2, dtype=np.uint8)
    theirs = cv2.cvtColor(planes.reshape(height * 3 // 2, width), getattr(cv2, code))

    np.testing.assert_array_equal(convert(planes.tobytes(), width, height), theirs)
    monkeypatch.setattr(raw_frames_module, "HAS_OPENCV", False)
    ours = convert(planes.tobytes(), width, height)
    frame = RawFrame(
        format=pixel_format, width=width, height=height, data=planes.tobytes()
    )

    assert ours.shape == theirs.shape == (height, width, 3)
    assert int(np.abs(ours.astype(int) - theirs.astype(int)).max()) <= 2
    np.testing.assert_array_equal(frame.to_bgr(), ours)


def test_pack_planes_drops_row_padding() -> None:
    """Rows padded to a stride come out tightly packed, planes in order."""
    width, height = 6, 4
    y = np.arange(24, dtype=np.uint8).reshape(height, width)
    u = np.full((2, 3), 200, dtype=np.uint8)
    v = np.full((2, 3), 100, dtype=np.uint8)
    padded = np.zeros(8 * 4 + 4 * 2 + 4 * 2, dtype=np.uint8)
    padded[:32].reshape(4, 8)[:, :6] = y
    padded[32:40].reshape(2, 4)[:, :3] = u
    padded[40:48].reshape(2, 4)[:, :3] = v

    packed = pack_planes(
        padded.tobytes(), "I420", width, height, [0, 32, 40], [8, 4, 4]
    )

    assert packed == y.tobytes() + u.tobytes() + v.tobytes()


def test_pack_planes_drops_nv12_row_padding() -> None:
    """NV12's interleaved chroma rows lose their padding too."""
    width, height = 6, 4
    y = np.arange(24, dtype=np.uint8).reshape(height, width)
    uv = np.arange(100, 112, dtype=np.uint8).reshape(2, 6)
    padded = np.zeros(8 * 4 + 8 * 2, dtype=np.uint8)
    padded[:32].reshape(4, 8)[:, :6] = y
    padded[32:48].reshape(2, 8)[:, :6] = uv

    packed = pack_planes(padded.tobytes(), "NV12", width, height, [0, 32], [8, 8])

    assert packed == y.tobytes() + uv.tobytes()


@pytest.mark.parametrize("pixel_format", ["I420", "NV12"])
def test_raw_video_frame_unpads_a_real_buffer(pixel_format: str) -> None:
    """A YUV buffer whose rows GStreamer padded reads back packed."""
    pipeline = Gst.parse_launch(
        "videotestsrc num-buffers=1 pattern=white "
        f"! video/x-raw,format={pixel_format},width=6,height=4,colorimetry=bt601 "
        "! appsink name=out sync=false"
    )
    pipeline.set_state(Gst.State.PLAYING)
    try:
        frame = get_raw_video_frame(pipeline.get_by_name("out"), LOGGER)
        for _ in range(50):
            if frame is not None:
                break
            frame = get_raw_video_frame(pipeline.get_by_name("out"), LOGGER)
    finally:
        pipeline.set_state(Gst.State.NULL)

    assert frame is not None
    assert (frame.format, frame.width, frame.height) == (pixel_format, 6, 4)
    planes = np.frombuffer(frame.data, dtype=np.uint8)
    assert len(planes) == 36
    assert set(planes[:24].tolist()) == {235}
    assert set(planes[24:].tolist()) == {128}


def test_still_waits_for_a_frame_exposed_after_the_request() -> None:
    """A stale frame and one of the other mode's size are passed over."""
    asked = 10 * Gst.SECOND
    good = _sample(64, 36, asked + 5)
    sink = _FakeSink([_sample(64, 36, asked - 1), _sample(128, 72, asked + 1), good])
    output = StillOutput(
        pipeline=MagicMock(),
        source=MagicMock(),
        valve=MagicMock(),
        sink=sink,
        still=CameraMode(size=(64, 36), caps=()),
        photo=None,
        photo_settle_s=0.0,
        logger=LOGGER,
    )

    assert output._take(asked, (64, 36), 1.0, 0.0) is good
    output._valve.set_property.assert_called_with("drop", True)


def test_photo_waits_for_its_exposure_to_settle() -> None:
    """Frames within the settling time after the first photo frame are skipped."""
    asked = Gst.SECOND
    settled = _sample(128, 72, asked + Gst.SECOND // 2)
    sink = _FakeSink(
        [
            _sample(128, 72, asked + 1),
            _sample(128, 72, asked + Gst.SECOND // 10),
            settled,
        ]
    )
    output = StillOutput(
        pipeline=MagicMock(),
        source=MagicMock(),
        valve=MagicMock(),
        sink=sink,
        still=CameraMode(size=(64, 36), caps=()),
        photo=CameraMode(size=(128, 72), caps=()),
        photo_settle_s=0.25,
        logger=LOGGER,
    )

    assert output._take(asked, (128, 72), 1.0, 0.25) is settled


def test_still_times_out_without_a_frame() -> None:
    """No frame of the right size within the time is an error, valve closed."""
    output = StillOutput(
        pipeline=MagicMock(),
        source=MagicMock(),
        valve=MagicMock(),
        sink=_FakeSink([]),
        still=CameraMode(size=(64, 36), caps=()),
        photo=None,
        photo_settle_s=0.0,
        logger=LOGGER,
    )

    with pytest.raises(RuntimeError, match="64x36"):
        output._take(0, (64, 36), 0.05, 0.0)
    output._valve.set_property.assert_called_with("drop", True)
    with pytest.raises(RuntimeError, match="no photos"):
        output.capture_photo()


def _camera_pipeline() -> tuple[Gst.Pipeline, StillOutput, Any, Gst.Element]:
    """Build a live test source with a stream branch and a still branch.

    ``videotestsrc ! capsfilter ! tee``, the stream scaled to 32x18 into an
    appsink, the still branch closed. The capsfilter plays the camera's mode.
    """
    pipeline = Gst.parse_launch(
        "videotestsrc name=camera is-live=true pattern=white "
        '! capsfilter name=mode caps="video/x-raw,format=I420,width=64,height=36,'
        'framerate=30/1,colorimetry=bt601" '
        "! tee name=split "
        "split. ! queue ! videoscale ! video/x-raw,width=32,height=18 "
        "! appsink name=stream sync=false max-buffers=1 drop=true"
    )
    queue, valve, sink = build_still_branch(pipeline, "still")
    assert pipeline.get_by_name("split").link(queue)
    mode = pipeline.get_by_name("mode")
    still_caps = mode.get_property("caps")
    photo_caps = Gst.Caps.from_string(
        "video/x-raw,format=I420,width=128,height=72,framerate=30/1,colorimetry=bt601"
    )
    output = StillOutput(
        pipeline=pipeline,
        source=pipeline.get_by_name("camera"),
        valve=valve,
        sink=sink,
        still=CameraMode(size=(64, 36), caps=((mode, still_caps),)),
        photo=CameraMode(size=(128, 72), caps=((mode, photo_caps),)),
        photo_settle_s=0.0,
        logger=LOGGER,
    )
    assert pipeline.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE
    stream = pipeline.get_by_name("stream")
    assert stream.try_pull_sample(5 * Gst.SECOND) is not None
    return pipeline, output, stream, mode


def test_still_is_a_full_range_jpeg_of_the_still_size() -> None:
    """A limited-range white frame comes out as a 64x36 JPEG of full white."""
    cv2 = pytest.importorskip("cv2")
    pipeline, output, _, _ = _camera_pipeline()
    try:
        jpeg = output.capture_still()
    finally:
        output.close()
        pipeline.set_state(Gst.State.NULL)

    assert _jpeg_size(jpeg) == (64, 36)
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert int(image.min()) >= 250
    assert pipeline.get_by_name("still_valve").get_property("drop") is True


def test_photo_switches_only_the_source_and_back() -> None:
    """The photo has the photo mode's size; the stream goes on as it was."""
    pipeline, output, stream, mode = _camera_pipeline()
    try:
        jpeg = output.capture_photo()
        assert _jpeg_size(jpeg) == (128, 72)
        assert mode.get_property("caps").get_structure(0).get_value("width") == 64
        deadline = time.monotonic() + 5
        sample = None
        while time.monotonic() < deadline:
            sample = stream.try_pull_sample(Gst.SECOND)
            if sample is not None and sample.get_buffer().pts > 0:
                break
        assert sample is not None
        structure = sample.get_caps().get_structure(0)
        assert (structure.get_value("width"), structure.get_value("height")) == (32, 18)
        assert _jpeg_size(output.capture_still()) == (64, 36)
        assert pipeline.get_state(0)[1] == Gst.State.PLAYING
    finally:
        output.close()
        pipeline.set_state(Gst.State.NULL)


def _make_server(monkeypatch: pytest.MonkeyPatch, specs: Any) -> GstMediaServer:
    monkeypatch.setenv("REACHY_MINI_PROCESSING_SIZE", "480x270")
    monkeypatch.setenv("REACHY_MINI_PROCESSING_FRAMERATE", "12")
    server = object.__new__(GstMediaServer)
    server._logger = LOGGER
    server.camera_specs = specs
    server._resolution = specs.default_resolution
    server._video_ipc_enabled = True
    server._camera_auto_exposure_priority = False
    server._video_consumers = set()
    server._video_consumers_lock = Lock()
    server._video_demand_gate = None
    server._video_demand_selector = None
    server._video_camera_pad = None
    server._video_idle_pad = None
    server._camera_source = None
    server._mjpeg_capsfilters = None
    server._still_tee = None
    server._still_output = None
    server._loop = MagicMock()
    server._bus_sender = MagicMock()
    server._configure_processing_video()
    return server


def test_lite_taps_the_cameras_own_jpeg_for_stills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stills come off the MJPEG stream before the decoder, closed."""
    monkeypatch.setattr(media_server_module.platform, "system", lambda: "Linux")
    server = _make_server(monkeypatch, ReachyMiniLiteCamSpecs())
    server._video_ipc_enabled = False
    pipeline = Gst.Pipeline.new("test-still-tap")
    sink = Gst.ElementFactory.make("fakesink")
    pipeline.add(sink)

    server._configure_video("/dev/video-test", pipeline, sink)

    tee = pipeline.get_by_name("still_tee")
    assert tee is not None
    upstream = tee.get_static_pad("sink").get_peer().get_parent_element()
    assert upstream.get_name() == "source_mjpeg_limited_caps"
    valve = pipeline.get_by_name("still_valve")
    assert valve.get_property("drop") is True
    assert int(valve.get_property("drop-mode")) == 2
    queue = pipeline.get_by_name("still_queue")
    assert int(queue.get_property("leaky")) == 2
    assert queue.get_property("max-size-buffers") == 1
    still_sink = pipeline.get_by_name("still_sink")
    assert still_sink.get_property("drop") is True
    assert still_sink.get_property("max-buffers") == 1
    assert server.still_size == (1920, 1080)
    assert server.photo_size == (3840, 2160)


def test_windows_lite_gives_stills_but_no_photos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only V4L2 switches modes for a photo."""
    monkeypatch.setattr(media_server_module.platform, "system", lambda: "Windows")
    server = _make_server(monkeypatch, ReachyMiniLiteCamSpecs())
    pipeline = Gst.Pipeline.new("test-windows-still")
    elements = server._build_v4l2_source("/dev/video-test")
    for element in elements:
        pipeline.add(element)
    for upstream, downstream in zip(elements, elements[1:]):
        assert upstream.link(downstream)

    output = server._build_still_output(pipeline, is_rpi=False)

    assert output is not None
    assert output.still_size == (1920, 1080)
    assert output.photo_size is None


def test_cameras_without_stills_get_no_tap(monkeypatch: pytest.MonkeyPatch) -> None:
    """A webcam's chain is what it was."""
    server = _make_server(monkeypatch, GenericWebcamSpecs())

    elements = server._build_v4l2_source("/dev/video-test")

    assert "tee" not in [element.get_factory().get_name() for element in elements]
    assert server._build_still_output(Gst.Pipeline.new("none"), is_rpi=False) is None
    assert server.still_size is None


def test_wireless_still_output_caps_share_the_streams_colours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ISP's two outputs need one colour space: BT.601 limited."""
    server = _make_server(monkeypatch, ReachyMiniWirelessCamSpecs())

    stream = server._rpi_stream_caps().to_string()
    still = server._rpi_still_caps(1920, 1080, 12).to_string()
    photo = server._rpi_still_caps(4608, 2592, None).to_string()

    # NV12, not I420: the IPC sink takes 480-wide NV12 without a copy.
    assert "format=(string)NV12" in stream and "colorimetry=(string)bt601" in stream
    assert "format=(string)I420" in still and "colorimetry=(string)bt601" in still
    assert "framerate=(fraction)12/1" in still
    assert "framerate" not in photo and "width=(int)4608" in photo


def test_wireless_specs_say_the_full_field() -> None:
    """Every wireless frame shows the whole sensor."""
    specs = ReachyMiniWirelessCamSpecs()

    assert specs.sensor_size == (4608, 2592)
    assert specs.sensor_field == (0, 0, 4608, 2592)
    assert specs.still_resolution.value[:2] == (1920, 1080)
    assert specs.photo_resolution.value[:2] == (4608, 2592)
    assert ReachyMiniLiteCamSpecs().sensor_field is None


class _FakeDaemon:
    def __init__(self, still: bytes | Exception) -> None:
        self.still = still
        self.status_value = MagicMock(camera_specs_name="wireless")

    def capture_still(self) -> bytes:
        if isinstance(self.still, Exception):
            raise self.still
        return self.still

    def capture_photo(self) -> bytes:
        return self.capture_still()

    def camera_frames(self) -> CameraFrames:
        return CameraFrames(
            stream=(480, 270), stream_fps=12, still=(1920, 1080), photo=None
        )

    def status(self) -> Any:
        return self.status_value


def _client(daemon: _FakeDaemon) -> TestClient:
    app = FastAPI()
    app.include_router(camera_router.router, prefix="/api")
    app.dependency_overrides[get_daemon] = lambda: daemon
    return TestClient(app)


def test_still_route_answers_with_the_jpeg() -> None:
    """GET /api/camera/still is the JPEG itself."""
    client = _client(_FakeDaemon(b"\xff\xd8jpeg\xff\xd9"))

    response = client.get("/api/camera/still")
    photo = client.post("/api/camera/photo")

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == b"\xff\xd8jpeg\xff\xd9"
    assert photo.status_code == 200


def test_still_route_says_why_there_is_none() -> None:
    """A daemon without stills answers 409 with the reason."""
    client = _client(_FakeDaemon(RuntimeError("This camera gives no stills")))

    response = client.get("/api/camera/still")

    assert response.status_code == 409
    assert response.json()["detail"] == "This camera gives no stills"


def test_specs_tell_the_frames_and_the_field() -> None:
    """The specs carry the frame sizes and the sensor's part they show."""
    specs = _client(_FakeDaemon(b"")).get("/api/camera/specs").json()

    assert specs["stream"] == {"width": 480, "height": 270}
    assert specs["still"] == {"width": 1920, "height": 1080}
    assert specs["photo"] is None
    assert specs["sensor_field"] == {
        "x": 0,
        "y": 0,
        "width": 4608,
        "height": 2592,
        "sensor_width": 4608,
        "sensor_height": 2592,
    }


@pytest.mark.skipif(platform.system() != "Linux", reason="unixfd is Linux's")
def test_reader_takes_the_daemons_formats() -> None:
    """The IPC reader's appsink takes the formats the daemons share."""
    from reachy_mini.media.camera_gstreamer import GStreamerCamera

    client = object.__new__(GStreamerCamera)
    client._appsink_video = Gst.ElementFactory.make("appsink")

    client._configure_video_sink_caps()

    caps = client._appsink_video.get_property("caps")
    assert caps.can_intersect(Gst.Caps.from_string("video/x-raw,format=NV12"))
    assert caps.can_intersect(Gst.Caps.from_string("video/x-raw,format=I420"))
    assert caps.can_intersect(Gst.Caps.from_string("video/x-raw,format=BGR"))
    assert not caps.can_intersect(Gst.Caps.from_string("video/x-raw,format=YUY2"))
