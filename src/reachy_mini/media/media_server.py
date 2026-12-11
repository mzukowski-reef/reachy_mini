"""GStreamer media server for the Reachy Mini daemon.

Owns the physical camera and audio hardware and distributes media to
consumers through two channels:

- **WebRTC** — streams video + audio to remote clients (browsers, remote
  Python SDK) via ``webrtcsink`` and a signalling server.
- **IPC** — shares raw BGR frames with on-device applications via
  ``unixfdsink`` (Linux / macOS) or ``win32ipcvideosink`` (Windows),
  avoiding encode / decode overhead.

The server is started by the Reachy Mini daemon on **all** platforms
(Lite and Wireless).  It also provides a ``play_sound()`` method for
playing sound files directly on the robot's speaker.

Example usage::

    >>> from reachy_mini.media.media_server import GstMediaServer
    >>>
    >>> server = GstMediaServer(log_level="INFO")
    >>> server.start()
    >>> # The server is now streaming and ready to accept client connections
"""

import json
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from threading import Lock, RLock, Thread, current_thread, get_native_id
from typing import Any, Callable, Dict, Optional

import gi
import numpy as np

from reachy_mini.daemon.utils import (
    CAMERA_PIPE_NAME,
    CAMERA_SOCKET_PATH,
    SimulationMode,
    is_local_camera_available,
)
from reachy_mini.media.audio_control_utils import init_respeaker_usb
from reachy_mini.media.audio_utils import has_reachymini_asoundrc
from reachy_mini.media.camera_constants import (
    CameraSpecs,
    GenericWebcamSpecs,
    MujocoCameraSpecs,
    ReachyMiniLiteCamSpecs,
)
from reachy_mini.media.camera_controls import open_camera_controls
from reachy_mini.media.camera_stills import (
    CameraMode,
    StillOutput,
    build_still_branch,
)
from reachy_mini.media.camera_utils import intrinsics_for_size
from reachy_mini.media.device_detection import get_audio_device, get_video_device
from reachy_mini.media.gstreamer_utils import handle_default_bus_message
from reachy_mini.motion.head_wobbler import HeadWobbler, SpeechOffsets
from reachy_mini.utils.constants import ASSETS_ROOT_PATH

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")

from gi.repository import GLib, Gst, GstApp  # noqa: E402, F401

# Hard cap on how long a freshly-added consumer is allowed to spend
# before its `webrtcbin.connection-state` reaches "connected". In a
# healthy run the negotiation completes in well under a second
# (offer/answer + a few ICE candidate pairs). Past this deadline,
# we conclude the negotiation is stuck — the typical culprit is
# libnice frozen mid-`CHECKING` (a known crash mode of certain
# libnice versions) or a downstream networking issue we can't see
# from the daemon. We notify the central so the JS client gets a
# clean rejection instead of a spinner-on-blank-page UX.
#
# 12 s is generous for a healthy negotiation and short enough that
# the user sees the failure quickly. Tuned conservatively because
# the daemon has no way to distinguish "slow ICE on a flaky
# network" from "libnice frozen" — at this duration both are bad.
ICE_NEGOTIATION_DEADLINE_S = 12

# `reason` strings sent to central via the existing `endSession`
# message. Picked to be parseable by the JS SDK so a user-facing
# message can map to a precise cause. See
# `central_signaling_relay.notify_peer_session_failed` for the
# wire-level emission.
SESSION_FAILED_REASON_ICE_TIMEOUT = "ice_negotiation_timeout"
SESSION_FAILED_REASON_PC_FAILED = "peer_connection_failed"

# Cap the local IPC feed below the capture rate; it also paces every client, face tracker included.
IPC_FPS = 10

DEFAULT_PROCESSING_SIZE = (1280, 720)
DEFAULT_PROCESSING_FRAMERATE = 15
VALVE_DROP_MODE_TRANSFORM_TO_GAP = 2
VIDEO_TEST_PATTERN_BLACK = 2
# The wireless robot's camera (IMX708 wide) on libcamera picks its sensor mode
# by the largest output asked for: up to 1536x864 it takes the 1536x864 mode,
# the middle 3072x1728 of the sensor binned, which sees 77 degrees across of
# the lens's 100. Pinned, the 2304x1296 mode bins the whole sensor at no cost
# that shows: 3.2% of a CM4 core for a 480x270 stream at 12 fps either way
# (2026-12-10). Photos take the full-resolution mode, with the same field.
RPI_STREAM_SENSOR_CONFIG = "sensor/config,width=2304,height=1296,depth=10"
RPI_PHOTO_SENSOR_CONFIG = "sensor/config,width=4608,height=2592,depth=10"
# The image signal processor's two outputs share one colour space. BT.601
# limited range is what OpenCV's YUV conversions assume and what players
# assume for small video. The smaller output, the stream, must be YUV 4:2:0
# (in YUY2 it took a whole core) and NV12 rather than I420: at 480 px wide the
# processor pads I420's 240-byte chroma rows, libcamerasrc then copies each
# frame into system memory and the local IPC sink refuses it ("Expecting
# buffers with FD memories"). NV12's rows are 480 bytes and go through
# without a copy, at 3.5% of a CM4 core as YUY2 did (2026-12-10).
RPI_COLORIMETRY = "bt601"
RPI_STREAM_FORMAT = "NV12"
# The Lite's first photo frame is a quarter darker; 0.2 s later it is right.
USB_PHOTO_SETTLE_S = 0.25
# What the media server opens a camera by when nothing moves its lens: the
# Raspberry Pi's CSI camera (libcamera focuses only when asked to) and the
# simulated ones.
_CAMERAS_WITH_A_STILL_LENS = ("imx708", "use_sim", "use_mockup_sim")

# The Raspberry Pi's hardware H264 encoder (v4l2h264enc, bcm2835-codec) was
# tuned at 5 Mbit/s for the 1280x720 stream. Fed smaller frames at that rate it
# rejects them ("Failed to process frame"): at 480x270 every run failed, even
# from videotestsrc, while the rate scaled by the frame's area (0.7 Mbit/s)
# never did, random noise included. The encoder's capture buffer stays 512 KB
# at every size, so it is the bits per pixel the firmware refuses, not an
# overflow. The rate therefore follows the processing stream's area.
RPI_H264_BITRATE_AT_720P = 5_000_000
RPI_H264_REFERENCE_PIXELS = 1280 * 720


def rpi_h264_bitrate(width: int, height: int) -> int:
    """Return the Pi H264 encoder's bitrate for a ``width`` x ``height`` stream.

    The 720p rate scaled by the frame's area, never above the 720p rate.
    """
    scaled = RPI_H264_BITRATE_AT_720P * width * height // RPI_H264_REFERENCE_PIXELS
    return min(RPI_H264_BITRATE_AT_720P, scaled)


# Video is expendable under CPU pressure; audio playback and control are not.
# Linux applies scheduling policy and nice values per thread, so demoting
# GStreamer video tasks keeps their catch-up work from starving the speaker
# pipeline.
NONCRITICAL_VIDEO_THREAD_NICE = 10


@dataclass
class _PeerWebRTCState:
    """Live state of a single WebRTC peer's negotiation.

    Used by the watchdog to decide if the session is making progress.
    Updated on every `notify::*-state` callback fired by webrtcbin.
    Held under :attr:`GstMediaServer._peer_states_lock` because
    GStreamer signals can fire on internal threads.
    """

    peer_id: str
    ice_state: str = "new"
    conn_state: str = "new"
    signaling_state: str = "new"
    added_at: float = field(default_factory=time.monotonic)
    # GLib timer source ID (returned by `GLib.timeout_add_seconds`).
    # Kept so the watchdog can be cancelled if the peer reaches a
    # terminal state (connected, removed) before the deadline.
    watchdog_source_id: Optional[int] = None
    # Whether the failure callback has already fired for this peer.
    # Prevents double-notification when both `connection-state ==
    # failed` AND the deadline timer fire close together.
    failure_notified: bool = False
    signal_handlers: list[tuple[Gst.Element, int]] = field(default_factory=list)

    def asdict(self) -> Dict[str, Any]:
        """Build a serialisable snapshot for diagnostics in failure notifications."""
        return {
            "peer_id": self.peer_id,
            "ice_state": self.ice_state,
            "conn_state": self.conn_state,
            "signaling_state": self.signaling_state,
            "elapsed_s": round(time.monotonic() - self.added_at, 2),
        }


class GstMediaServer:
    """Daemon-side GStreamer media server.

    Owns the camera and audio hardware and distributes media to consumers:

    - **IPC branch** — raw BGR frames via ``unixfdsink`` / ``win32ipcvideosink``
      for on-device applications (``GStreamerCamera`` reads from this).
    - **WebRTC branch** — encoded video + audio via ``webrtcsink`` for remote
      clients (``GstWebRTCClient`` connects to this).
    - **Sound playback** — ``playbin`` for playing WAV files on the speaker.

    Attributes:
        camera_specs (CameraSpecs): Specifications of the detected camera.
        resized_K (npt.NDArray[np.float64]): Camera intrinsic matrix for current resolution.

    """

    # Sample rate the wobbler appsink demands; the per-branch audioresample
    # converts whatever the source produces down to this rate before delivery.
    WOBBLER_SAMPLE_RATE = 16_000

    # Receive-side jitter buffer depth (ms) for the consumer `webrtcbin`,
    # i.e. the phone->robot voice leg. Default webrtcbin latency (200ms)
    # underruns on a jittery Wi-Fi link and the speaker stutters. We trade
    # a little latency for a steady buffer, capped at 300ms because
    # end-to-end latency is the metric we watch closest.
    RX_JITTER_LATENCY_MS = 300

    # Send-side Opus loss resilience for the robot mic -> phone leg (the
    # audio that feeds the realtime backend / STT). webrtcsink builds the
    # opusenc with defaults (inband-fec off, packet-loss-percentage 0), so
    # a dropped mic packet on a jittery Wi-Fi link can only be concealed by
    # the browser decoder, never reconstructed. We enable in-band FEC and
    # tell the encoder to budget for this much loss so it ships redundancy.
    TX_OPUS_FEC_LOSS_PERC = 20

    # Bound how long a damaged VP8 reference can contaminate following frames.
    # The vp8enc default is 128 frames, which is more than eight seconds at the
    # 15 FPS processing rate used by local robot clients.
    TX_VP8_KEYFRAME_INTERVAL_SECONDS = 2
    TX_VP8_DEADLINE_US = 1
    TX_VP8_CPU_USED = 8
    TX_VP8_THREADS = 1
    TX_VP8_DROPFRAME_THRESHOLD = 30

    # Name of the appsrc feeding the incoming-audio playback pipeline; used
    # both when building the pipeline and when flushing it (clear_incoming_audio).
    INCOMING_AUDIO_SRC_NAME = "audio_in"
    INCOMING_AUDIO_MAX_BACKLOG_MS = 350
    INCOMING_AUDIO_MAX_RTP_PACKETS = 20
    INCOMING_AUDIO_MAX_LATENESS_MS = 300

    def __init__(
        self,
        log_level: str = "INFO",
        sim_mode: SimulationMode = SimulationMode.NONE,
        video_ipc_enabled: bool = True,
        camera_auto_exposure_priority: bool = True,
    ) -> None:
        """Initialize the GStreamer WebRTC pipeline.

        Args:
            log_level: Logging level for WebRTC daemon operations.
            sim_mode: Simulation mode. MUJOCO receives video via UDP,
                MOCKUP uses autovideosrc, NONE detects a physical camera.
            video_ipc_enabled: Whether to expose raw local camera frames through IPC.
            camera_auto_exposure_priority: On a USB camera, let automatic exposure
                lower the frame rate in dim rooms after every camera start.
                False leaves the control to the system and other applications.

        Raises:
            RuntimeError: If no camera is detected (unless in simulation mode)
                or camera specifications cannot be determined.

        """
        self._logger = logging.getLogger(__name__)
        self._logger.setLevel(log_level)
        self._video_ipc_enabled = video_ipc_enabled
        self._camera_auto_exposure_priority = camera_auto_exposure_priority
        self._log_level = log_level
        self._sim_mode = sim_mode
        self._media_lock = RLock()
        self._bus_lock = RLock()
        self._bus_watches: dict[Gst.Pipeline, int] = {}
        self._pending_pipeline_stops: dict[Gst.Pipeline, int] = {}
        self._latency_source_id: Optional[int] = None
        self._closed = True
        self._error: Optional[str] = None
        self._stopping = False
        self._pipeline_sender: Optional[Gst.Pipeline] = None

        Gst.init([])
        self._loop = GLib.MainLoop()
        self._thread_bus_calls = Thread(target=lambda: self._loop.run(), daemon=True)

        match sim_mode:
            case SimulationMode.MUJOCO:
                cam_path = "use_sim"
                self.camera_specs: CameraSpecs = MujocoCameraSpecs()
            case SimulationMode.MOCKUP:
                cam_path = "use_mockup_sim"
                self.camera_specs = GenericWebcamSpecs()
            case SimulationMode.NONE:
                cam_path, detected_specs = get_video_device()
                if detected_specs is None:
                    self._logger.warning(
                        "No camera found. Video will not be available."
                    )
                    self.camera_specs = ReachyMiniLiteCamSpecs()
                else:
                    self.camera_specs = detected_specs

        self._resolution = self.camera_specs.default_resolution

        if self._resolution is None:
            raise RuntimeError("Failed to get default camera resolution.")

        self._configure_processing_video()

        self._cam_path = cam_path

        self._data_channels: dict[str, Gst.Element] = {}  # peer_id -> channel
        self._on_data_message: Optional[Callable[[str, str], None]] = None
        # Optional callback fired on the GStreamer thread when a peer
        # leaves; used by the backend to free per-peer resources such
        # as the journalctl subprocess for a `subscribe_logs` stream.
        self._on_peer_disconnect: Optional[Callable[[str], None]] = None
        # Optional callback fired by the ICE negotiation watchdog when
        # a peer's `webrtcbin` is stuck mid-negotiation (see
        # `_check_negotiation_deadline`). Wired by the daemon to the
        # central signaling relay so the JS client gets a typed
        # `endSession` instead of a spinner. Signature:
        # `(peer_id, reason, diagnostic_dict) -> None`.
        self._on_session_failed: Optional[
            Callable[[str, str, Dict[str, Any]], None]
        ] = None
        self._peer_states: Dict[str, _PeerWebRTCState] = {}
        # GStreamer signals (`notify::*`) can fire on internal threads
        # owned by webrtcbin / libnice, while consumer-added /
        # consumer-removed run on the GLib main thread. The state
        # dict is touched from both, so we take a lock around every
        # mutation. The critical sections are tiny (a few field
        # writes) so contention is negligible.
        self._peer_states_lock = Lock()
        self._video_consumers: set[str] = set()
        self._video_consumers_lock = Lock()
        self._video_demand_gate: Optional[Gst.Element] = None
        self._video_demand_selector: Optional[Gst.Element] = None
        self._video_camera_pad: Optional[Gst.Pad] = None
        self._video_idle_pad: Optional[Gst.Pad] = None
        # The camera source and what the still output is built from.
        self._camera_source: Optional[Gst.Element] = None
        self._mjpeg_capsfilters: Optional[tuple[Gst.Element, Gst.Element]] = None
        self._still_tee: Optional[Gst.Element] = None
        self._still_output: Optional[StillOutput] = None
        self._incoming_audio: Dict[str, Dict[str, Any]] = {}
        self._playbin: Optional[Gst.Element] = None
        self._head_wobbler: Optional[HeadWobbler] = None
        self._pipeline_playback: Optional[Gst.Pipeline] = None
        # Build lazily in start(). A constructor-only pipeline used to retain
        # a bus watch when start() immediately replaced it.
        self._closed = False
        self._thread_bus_calls.start()

    @property
    def error(self) -> Optional[str]:
        """Return the sender failure until media is explicitly started again."""
        return self._error

    def _build_pipeline(self) -> None:
        """Build (or rebuild) the GStreamer pipeline from scratch."""
        with self._video_consumers_lock:
            self._video_consumers.clear()
        self._video_demand_gate = None
        self._video_demand_selector = None
        self._video_camera_pad = None
        self._video_idle_pad = None
        self._release_still_output()
        self._pipeline_sender = Gst.Pipeline.new("reachymini_webrtc_sender")
        self._bus_sender = self._pipeline_sender.get_bus()
        self._watch_pipeline(self._pipeline_sender)

        webrtcsink = self._configure_webrtc(self._pipeline_sender)

        self._configure_video(self._cam_path, self._pipeline_sender, webrtcsink)
        self._configure_audio(self._pipeline_sender, webrtcsink)

        self._logger.debug("Pipeline built")

    def close(self) -> None:
        """Release GStreamer resources (MainLoop, bus watch)."""
        # Also safe after a constructor failure, before the loop was started.
        if not hasattr(self, "_media_lock"):
            return
        with self._media_lock:
            if self._closed:
                return
            self.stop()
            self._closed = True
            self._loop.quit()
        thread = self._thread_bus_calls
        if thread.is_alive() and thread is not current_thread():
            thread.join(timeout=5)

    def __del__(self) -> None:
        """Destructor to ensure gstreamer resources are released."""
        self.close()

    def _dump_latency(self, pipeline: Gst.Pipeline) -> None:
        if pipeline != self._pipeline_sender:
            return
        self._latency_source_id = None
        query = Gst.Query.new_latency()
        pipeline.query(query)
        self._logger.info(f"Pipeline latency {query.parse_latency()}")

    def _schedule_latency_dump(self) -> None:
        """Keep at most one pending latency diagnostic per sender."""
        if self._stopping or self._pipeline_sender is None:
            return
        if self._latency_source_id is not None:
            GLib.source_remove(self._latency_source_id)
        self._latency_source_id = GLib.timeout_add_seconds(
            5, self._dump_latency, self._pipeline_sender
        )

    def _watch_pipeline(self, pipeline: Gst.Pipeline) -> None:
        """Track every bus source so stop/rebuild can release its references."""
        with self._bus_lock:
            if pipeline in self._bus_watches:
                raise RuntimeError("Media pipeline already has a bus watch")
            watch_id = pipeline.get_bus().add_watch(
                GLib.PRIORITY_DEFAULT, self._on_bus_message, pipeline
            )
            if not watch_id:
                raise RuntimeError("Could not watch media pipeline bus")
            self._bus_watches[pipeline] = watch_id

    def _dispose_pipeline(self, pipeline: Gst.Pipeline) -> None:
        """Stop producers and flush their bus before removing its observer."""
        if pipeline.set_state(Gst.State.NULL) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError(f"Could not stop media pipeline {pipeline.get_name()}")
        with self._bus_lock:
            pending = self._pending_pipeline_stops.pop(pipeline, None)
            watch = self._bus_watches.pop(pipeline, None)
        if pending is not None:
            GLib.source_remove(pending)
        if watch is not None:
            GLib.source_remove(watch)

    def _finish_pipeline(self, pipeline: Gst.Pipeline) -> bool:
        """Handle terminal messages on the control loop, never a streaming task."""
        with self._bus_lock:
            self._pending_pipeline_stops.pop(pipeline, None)
        with self._media_lock:
            with self._bus_lock:
                if pipeline not in self._bus_watches:
                    return False  # A concurrent stop/restart already retired it.
            if pipeline == self._pipeline_sender:
                self.stop()
            elif pipeline == self._playbin:
                self.stop_sound()
            else:
                for peer_id, info in list(self._incoming_audio.items()):
                    if info["playback_pipeline"] == pipeline:
                        self._cleanup_incoming_audio(peer_id)
                        break
                else:
                    self._dispose_pipeline(pipeline)
        return False

    def _configure_webrtc(self, pipeline: Gst.Pipeline) -> Gst.Element:
        self._logger.debug("Configuring WebRTC")
        webrtcsink = Gst.ElementFactory.make("webrtcsink")
        if not webrtcsink:
            raise RuntimeError(
                "Failed to create webrtcsink element. "
                "Is the GStreamer webrtc rust plugin installed?"
            )

        meta_structure = Gst.Structure.new_empty("meta")
        meta_structure.set_value("name", "reachymini")
        webrtcsink.set_property("meta", meta_structure)
        webrtcsink.set_property("run-signalling-server", True)

        webrtcsink.connect("consumer-added", self._consumer_added)
        webrtcsink.connect("consumer-removed", self._consumer_removed)
        # Tune auto-created media encoders for loss recovery. See
        # `_encoder_setup`, `TX_OPUS_FEC_LOSS_PERC`, and
        # `TX_VP8_KEYFRAME_INTERVAL_SECONDS`.
        webrtcsink.connect("encoder-setup", self._encoder_setup)

        pipeline.add(webrtcsink)

        return webrtcsink

    def _encoder_setup(
        self,
        webrtcsink: Gst.Element,
        consumer_id: str,
        pad_name: str,
        encoder: Gst.Element,
    ) -> bool:
        """Configure webrtcsink's auto-created encoder before it runs.

        Fired by ``webrtcsink`` once per consumer encoder. Opus gets in-band
        FEC for the robot mic uplink. VP8 gets bounded keyframe spacing and
        error-resilient coding so one damaged reference frame cannot corrupt
        the preview until vp8enc's long default GOP eventually ends.

        Returning ``False`` keeps webrtcsink's remaining defaults, notably its
        bitrate configuration.
        """
        factory = encoder.get_factory()
        factory_name = factory.get_name() if factory else ""
        if factory_name == "opusenc":
            if encoder.find_property("inband-fec") is not None:
                encoder.set_property("inband-fec", True)
            if encoder.find_property("packet-loss-percentage") is not None:
                encoder.set_property(
                    "packet-loss-percentage", self.TX_OPUS_FEC_LOSS_PERC
                )
            self._logger.info(
                f"opusenc tuned for {consumer_id}: inband-fec=True, "
                f"packet-loss-percentage={self.TX_OPUS_FEC_LOSS_PERC}"
            )
        elif factory_name == "vp8enc":
            keyframe_max_dist = max(
                1,
                round(
                    self.processing_framerate * self.TX_VP8_KEYFRAME_INTERVAL_SECONDS
                ),
            )
            if encoder.find_property("keyframe-max-dist") is not None:
                encoder.set_property("keyframe-max-dist", keyframe_max_dist)
            if encoder.find_property("error-resilient") is not None:
                encoder.set_property("error-resilient", 1)
            if encoder.find_property("deadline") is not None:
                encoder.set_property("deadline", self.TX_VP8_DEADLINE_US)
            if encoder.find_property("cpu-used") is not None:
                encoder.set_property("cpu-used", self.TX_VP8_CPU_USED)
            if encoder.find_property("threads") is not None:
                encoder.set_property("threads", self.TX_VP8_THREADS)
            if encoder.find_property("dropframe-threshold") is not None:
                encoder.set_property(
                    "dropframe-threshold",
                    self.TX_VP8_DROPFRAME_THRESHOLD,
                )
            self._deprioritize_streaming_thread_once(
                encoder, label=f"vp8:{consumer_id}"
            )
            self._logger.info(
                f"vp8enc tuned for {consumer_id}: "
                f"keyframe-max-dist={keyframe_max_dist}, "
                f"deadline={self.TX_VP8_DEADLINE_US}, "
                f"cpu-used={self.TX_VP8_CPU_USED}, "
                f"threads={self.TX_VP8_THREADS}, "
                f"dropframe-threshold={self.TX_VP8_DROPFRAME_THRESHOLD}"
            )
        return False

    def _deprioritize_streaming_thread_once(
        self,
        element: Gst.Element,
        *,
        label: str,
    ) -> None:
        """Make a non-critical Linux streaming thread yield to realtime work."""
        if platform.system() != "Linux":
            return
        src_pad = element.get_static_pad("src")
        if src_pad is None:
            self._logger.warning(
                "Cannot lower %s priority: element has no static src pad", label
            )
            return

        def _lower_priority(
            pad: Gst.Pad,
            info: Gst.PadProbeInfo,
            user_data: None,
        ) -> Gst.PadProbeReturn:
            del pad, info, user_data
            thread_id = get_native_id()
            idle_scheduler_applied = False
            try:
                os.sched_setscheduler(
                    thread_id,
                    os.SCHED_IDLE,
                    os.sched_param(0),
                )
                idle_scheduler_applied = True
            except (AttributeError, OSError) as exc:
                self._logger.warning(
                    "Could not set %s streaming thread to SCHED_IDLE: %s",
                    label,
                    exc,
                )
            try:
                os.setpriority(
                    os.PRIO_PROCESS,
                    thread_id,
                    NONCRITICAL_VIDEO_THREAD_NICE,
                )
                self._logger.info(
                    "Lowered %s streaming thread %d to scheduler=%s nice=%d",
                    label,
                    thread_id,
                    "idle" if idle_scheduler_applied else "default",
                    NONCRITICAL_VIDEO_THREAD_NICE,
                )
            except (AttributeError, OSError) as exc:
                self._logger.warning(
                    "Could not lower %s streaming thread priority: %s", label, exc
                )
            return Gst.PadProbeReturn.REMOVE

        src_pad.add_probe(Gst.PadProbeType.BUFFER, _lower_priority, None)

    def _consumer_added(
        self,
        webrtcsink: Gst.Bin,
        peer_id: str,
        webrtcbin: Gst.Element,
    ) -> None:
        if self._stopping:
            return
        self._logger.info(f"consumer added with peer id: {peer_id}")
        self._set_video_consumer_active(peer_id, active=True)

        # Gst.debug_bin_to_dot_file(
        #     self._pipeline_sender, Gst.DebugGraphDetails.ALL, "pipeline_full"
        # )

        self._schedule_latency_dump()

        self._setup_data_channel(peer_id, webrtcbin)

        # Deepen this consumer's receive jitter buffer before media flows
        # so transient Wi-Fi jitter on the phone->robot voice leg doesn't
        # starve the speaker. Must be set on `webrtcbin` here, while it is
        # still being negotiated, for the internal jitterbuffer to pick it
        # up. See `RX_JITTER_LATENCY_MS`.
        webrtcbin.set_property("latency", self.RX_JITTER_LATENCY_MS)

        # Make audio bidirectional before SDP offer is generated
        self._enable_audio_receive(webrtcbin)

        # Listen for incoming audio pads from the browser (bidirectional audio)
        webrtcbin.connect("pad-added", self._on_consumer_pad_added, peer_id)

        # Watchdog wiring: track ICE / connection / signaling state on
        # this peer's webrtcbin so we can detect a stuck negotiation
        # and report it (instead of letting the JS client spin
        # forever). See `ICE_NEGOTIATION_DEADLINE_S`.
        self._install_negotiation_watchdog(peer_id, webrtcbin)

    # GstWebRTCRTPTransceiverDirection enum values
    _WEBRTC_DIRECTION_SENDRECV = 4

    def _enable_audio_receive(self, webrtcbin: Gst.Element) -> None:
        """Set all transceivers to sendrecv for bidirectional audio.

        Must be called before the SDP offer is generated (in consumer-added).

        All transceivers are set to sendrecv.  For the video transceiver
        this is harmless when the peer is a browser (it answers recvonly).
        When the peer is ``webrtcsrc`` (Python SDK), the video sendrecv
        causes it to create an internal appsrc that emits a non-fatal
        ``not-negotiated`` error — the client's bus-message handler
        ignores this specific error so the pipeline stays alive.
        """
        i = 0
        while True:
            trans = webrtcbin.emit("get-transceiver", i)
            if trans is None:
                break

            current_dir = trans.get_property("direction")
            trans.set_property("direction", self._WEBRTC_DIRECTION_SENDRECV)
            new_dir = trans.get_property("direction")
            self._logger.info(f"Transceiver {i}: {current_dir} -> {new_dir}")
            i += 1

    def _consumer_removed(
        self,
        webrtcsink: Gst.Bin,
        peer_id: str,
        webrtcbin: Gst.Element,
    ) -> None:
        self._logger.info(f"consumer removed: {peer_id}")
        self._set_video_consumer_active(peer_id, active=False)
        self._cleanup_incoming_audio(peer_id)
        # Cancel any outstanding watchdog for this peer; the consumer
        # is gone so there's nothing left to police.
        self._teardown_negotiation_watchdog(peer_id)
        if self._on_peer_disconnect is not None:
            try:
                self._on_peer_disconnect(peer_id)
            except Exception as e:
                self._logger.warning(
                    f"peer-disconnect handler raised for {peer_id}: {e}"
                )

    def _on_consumer_pad_added(
        self,
        webrtcbin: Gst.Element,
        pad: Gst.Pad,
        peer_id: str,
    ) -> None:
        """Handle incoming pads from the browser for bidirectional audio.

        We cannot add elements to _pipeline_sender because webrtcsink manages
        that pipeline internally and dynamic additions crash the connection.
        Instead we use a pad probe to intercept RTP buffers and forward them
        to a completely separate playback pipeline via appsrc.
        """
        if self._stopping or self._pipeline_sender is None:
            return
        if pad.get_direction() != Gst.PadDirection.SRC:
            return

        pad_name = pad.get_name()
        caps = pad.get_current_caps()
        if caps is None:
            caps = pad.query_caps(None)

        self._logger.info(
            f"Consumer pad: {pad_name}, caps: {caps.to_string() if caps else 'none'}"
        )

        if caps is None or caps.get_size() == 0:
            return

        struct = caps.get_structure(0)
        media = struct.get_string("media") if struct.has_field("media") else ""
        if media != "audio":
            return

        self._logger.info(f"Setting up incoming audio playback for peer {peer_id}")

        # Build playback pipeline element-by-element
        self._cleanup_incoming_audio(peer_id)
        playback_pipeline = Gst.Pipeline.new(f"audio_playback_{peer_id}")
        self._watch_pipeline(playback_pipeline)

        sender_clock = self._pipeline_sender.get_pipeline_clock()
        playback_pipeline.use_clock(sender_clock)
        playback_pipeline.set_start_time(Gst.CLOCK_TIME_NONE)

        appsrc = Gst.ElementFactory.make("appsrc", self.INCOMING_AUDIO_SRC_NAME)
        appsrc.set_property("format", Gst.Format.TIME)
        appsrc.set_property("is-live", True)
        appsrc.set_property("caps", caps)
        self._configure_incoming_audio_appsrc(appsrc)

        rtpopusdepay = Gst.ElementFactory.make("rtpopusdepay")
        opusdec = Gst.ElementFactory.make("opusdec")
        # Wi-Fi resilience on the phone->robot voice leg. The browser
        # encoder emits Opus in-band FEC (a redundant copy of the
        # previous frame piggybacked on the next packet) and ramps it
        # with the loss it sees over RTCP; without these two properties
        # the decoder silently ignores that redundancy and we glitch on
        # every dropped packet. `use-inband-fec` reconstructs the lost
        # frame from the next one (one packet of look-ahead, so the
        # latency cost is ~one frame); `plc` conceals whatever FEC can't
        # recover. This is the cheapest robustness win on this path.
        opusdec.set_property("use-inband-fec", True)
        opusdec.set_property("plc", True)

        audiosink = self._build_audiosink_element()
        if audiosink is None:
            self._logger.error("Failed to create audio sink element")
            self._dispose_pipeline(playback_pipeline)
            return
        audiosink.set_property("sync", True)
        self._configure_incoming_audio_sink(audiosink)

        # Per-branch audioconvert+audioresample so the wobbler appsink's
        # F32LE/2/16000 caps don't drag the audiosink branch into a rate
        # the device can't accept (e.g. wireless XMOS PCM falls back to
        # IEC958 at non-native rates).
        tee = Gst.ElementFactory.make("tee")
        queue_speaker = Gst.ElementFactory.make("queue", "playback_speaker")
        ac_speaker = Gst.ElementFactory.make("audioconvert")
        ar_speaker = Gst.ElementFactory.make("audioresample")
        queue_wobbler = Gst.ElementFactory.make("queue", "playback_wobbler")
        ac_wobbler = Gst.ElementFactory.make("audioconvert")
        ar_wobbler = Gst.ElementFactory.make("audioresample")
        self._configure_incoming_audio_queue(queue_speaker)
        self._configure_incoming_audio_queue(queue_wobbler)

        appsink_wobbler = self._make_wobbler_appsink()

        for elem in [
            appsrc,
            rtpopusdepay,
            opusdec,
            tee,
            queue_speaker,
            ac_speaker,
            ar_speaker,
            audiosink,
            queue_wobbler,
            ac_wobbler,
            ar_wobbler,
            appsink_wobbler,
        ]:
            playback_pipeline.add(elem)
        appsrc.link(rtpopusdepay)
        rtpopusdepay.link(opusdec)
        opusdec.link(tee)
        tee.link(queue_speaker)
        queue_speaker.link(ac_speaker)
        ac_speaker.link(ar_speaker)
        ar_speaker.link(audiosink)
        tee.link(queue_wobbler)
        queue_wobbler.link(ac_wobbler)
        ac_wobbler.link(ar_wobbler)
        ar_wobbler.link(appsink_wobbler)

        playback_pipeline.set_state(Gst.State.PAUSED)
        playback_pipeline.set_base_time(self._pipeline_sender.get_base_time())

        # Pad probe: intercept every RTP buffer, forward to the separate
        # playback pipeline, then DROP so webrtcsink's pipeline is unaffected.
        def _buffer_probe(pad: Gst.Pad, info: Gst.PadProbeInfo, _: None) -> int:
            buf = info.get_buffer()
            appsrc.push_buffer(buf)
            return int(Gst.PadProbeReturn.DROP)

        probe_id = pad.add_probe(Gst.PadProbeType.BUFFER, _buffer_probe, None)

        if self._head_wobbler is not None:
            self._head_wobbler.reset()
            self._head_wobbler.start()

        self._incoming_audio[peer_id] = {
            "playback_pipeline": playback_pipeline,
            "probe_id": probe_id,
            "pad": pad,
        }
        self._pipeline_playback = playback_pipeline
        playback_pipeline.set_state(Gst.State.PLAYING)
        self._logger.info(f"Audio playback pipeline started for peer {peer_id}")
        self._notify_incoming_audio_ready(peer_id)

    def _configure_incoming_audio_appsrc(self, appsrc: Gst.Element) -> None:
        """Discard stale RTP packets instead of accumulating playback debt."""
        appsrc.set_property("block", False)
        appsrc.set_property("max-buffers", self.INCOMING_AUDIO_MAX_RTP_PACKETS)
        appsrc.set_property("max-bytes", 0)
        appsrc.set_property(
            "max-time",
            self.INCOMING_AUDIO_MAX_BACKLOG_MS * Gst.MSECOND,
        )
        appsrc.set_property("leaky-type", 2)

    def _configure_incoming_audio_queue(self, queue: Gst.Element) -> None:
        """Keep decoded playback close to the live WebRTC clock."""
        queue.set_property("leaky", 2)
        queue.set_property("max-size-buffers", self.INCOMING_AUDIO_MAX_RTP_PACKETS)
        queue.set_property("max-size-bytes", 0)
        queue.set_property(
            "max-size-time",
            self.INCOMING_AUDIO_MAX_BACKLOG_MS * Gst.MSECOND,
        )
        queue.set_property("flush-on-eos", True)

    def _configure_incoming_audio_sink(self, audiosink: Gst.Element) -> None:
        """Drop irrecoverably late audio rather than rendering it in a burst."""
        if audiosink.find_property("max-lateness") is not None:
            audiosink.set_property(
                "max-lateness",
                self.INCOMING_AUDIO_MAX_LATENESS_MS * Gst.MSECOND,
            )
        if audiosink.find_property("qos") is not None:
            audiosink.set_property("qos", True)

    def _notify_incoming_audio_ready(self, peer_id: str) -> bool:
        """Acknowledge that incoming RTP can now reach the audio sink."""
        channel = self._data_channels.get(peer_id)
        if channel is None:
            return False
        try:
            state = channel.get_property("ready-state")
            state_name = str(getattr(state, "value_nick", state)).lower()
            if state_name != "open":
                return False
            channel.emit(
                "send-string",
                json.dumps({"event": "incoming_audio_ready"}),
            )
        except Exception as exc:
            self._logger.warning(
                f"Failed to acknowledge incoming audio readiness for {peer_id}: {exc}"
            )
            return False
        return True

    def _cleanup_incoming_audio(self, peer_id: str) -> None:
        """Remove the incoming-audio pad probe and playback pipeline for a peer."""
        info = self._incoming_audio.pop(peer_id, None)
        if info is None:
            return

        pad = info.get("pad")
        probe_id = info.get("probe_id")
        if pad is not None and probe_id is not None:
            pad.remove_probe(probe_id)

        playback_pipe = info.get("playback_pipeline")
        if playback_pipe is not None:
            self._dispose_pipeline(playback_pipe)
            if self._pipeline_playback == playback_pipe:
                self._pipeline_playback = None
        self._logger.info(f"Cleaned up incoming audio for peer {peer_id}")

    def clear_incoming_audio(self) -> None:
        """Flush queued/rendering audio in the incoming-audio playback pipeline.

        Used for barge-in: drops audio already received from a WebRTC client
        and queued for the robot's speaker so the robot stops speaking promptly.

        The playback pipeline shares the sender clock + base-time, so incoming
        buffer PTS live in that shared running-time; we flush with
        ``reset_time=False`` to keep the timeline intact (``reset_time=True``
        would strand future-stamped buffers and stall playback). The pad probe
        keeps pushing new RTP buffers into the appsrc, which resume in sync.
        """
        pipeline = self._pipeline_playback
        if pipeline is None:
            self._logger.info("No incoming-audio pipeline to clear.")
            return
        appsrc = pipeline.get_by_name(self.INCOMING_AUDIO_SRC_NAME)
        if appsrc is None:
            self._logger.warning("Incoming-audio appsrc not found; nothing to flush.")
            return
        appsrc.send_event(Gst.Event.new_flush_start())
        appsrc.send_event(Gst.Event.new_flush_stop(reset_time=False))
        if self._head_wobbler is not None:
            self._head_wobbler.reset()
        self._logger.info("Flushed incoming audio playback")

    @property
    def resolution(self) -> tuple[int, int]:
        """Get the current camera resolution as a tuple (width, height)."""
        return (self._resolution.value[0], self._resolution.value[1])

    @property
    def framerate(self) -> int:
        """Get the current camera framerate."""
        return self._resolution.value[2]

    @property
    def processing_resolution(self) -> tuple[int, int]:
        """Get the shared raw stream resolution after source processing."""
        return self._processing_resolution

    @property
    def processing_framerate(self) -> int:
        """Get the shared raw stream frame rate after source processing."""
        return self._processing_framerate

    def _configure_processing_video(self) -> None:
        """Read and validate the shared video processing configuration."""
        requested_size = os.environ.get(
            "REACHY_MINI_PROCESSING_SIZE",
            f"{DEFAULT_PROCESSING_SIZE[0]}x{DEFAULT_PROCESSING_SIZE[1]}",
        )
        try:
            width_text, height_text = requested_size.lower().split("x", 1)
            requested_resolution = (int(width_text), int(height_text))
            if requested_resolution[0] <= 0 or requested_resolution[1] <= 0:
                raise ValueError
        except ValueError:
            self._logger.warning(
                "Invalid REACHY_MINI_PROCESSING_SIZE=%r; using %dx%d.",
                requested_size,
                *DEFAULT_PROCESSING_SIZE,
            )
            requested_resolution = DEFAULT_PROCESSING_SIZE

        source_width, source_height = self.resolution
        if (
            requested_resolution[0] > source_width
            or requested_resolution[1] > source_height
        ):
            self._logger.warning(
                "Requested processing size %dx%d exceeds capture size %dx%d; "
                "using the capture size.",
                *requested_resolution,
                source_width,
                source_height,
            )
            requested_resolution = self.resolution

        requested_framerate_text = os.environ.get(
            "REACHY_MINI_PROCESSING_FRAMERATE",
            str(DEFAULT_PROCESSING_FRAMERATE),
        )
        try:
            requested_framerate = int(requested_framerate_text)
            if requested_framerate <= 0:
                raise ValueError
        except ValueError:
            self._logger.warning(
                "Invalid REACHY_MINI_PROCESSING_FRAMERATE=%r; using %d.",
                requested_framerate_text,
                DEFAULT_PROCESSING_FRAMERATE,
            )
            requested_framerate = DEFAULT_PROCESSING_FRAMERATE

        self._processing_resolution = requested_resolution
        self._processing_framerate = min(requested_framerate, self.framerate)
        self.resized_K = intrinsics_for_size(
            self.camera_specs.K,
            self._resolution.value[3],
            self._processing_resolution,
        )
        self._logger.info(
            "Camera capture is %dx%d@%dfps; shared processing stream is %dx%d@%dfps.",
            source_width,
            source_height,
            self.framerate,
            *self._processing_resolution,
            self._processing_framerate,
        )

    def _processing_raw_caps(self) -> Gst.Caps:
        """Build the raw I420 caps shared by IPC and WebRTC branches."""
        width, height = self.processing_resolution
        return Gst.Caps.from_string(
            f"video/x-raw,format=I420,width={width},height={height},"
            f"framerate={self.processing_framerate}/1"
        )

    def _build_video_demand_gate(self) -> list[Gst.Element]:
        """Build a source gate when WebRTC is the only video consumer."""
        if self._video_ipc_enabled:
            return []

        gate = Gst.ElementFactory.make("valve", "video_demand_gate")
        if gate is None:
            raise RuntimeError("Failed to create the video demand gate")
        gate.set_property("drop", True)
        # Preserve the stream timeline with GAP events while real buffers are
        # blocked. This keeps the WebRTC producer discoverable without paying
        # the downstream decode/scale/convert cost.
        gate.set_property("drop-mode", VALVE_DROP_MODE_TRANSFORM_TO_GAP)
        self._video_demand_gate = gate
        return [gate]

    def _build_video_demand_selector(
        self, camera_source: Gst.Element, pipeline: Gst.Pipeline
    ) -> Gst.Element:
        """Feed cheap idle frames while the real camera processing is gated."""
        selector = Gst.ElementFactory.make("input-selector", "video_demand_selector")
        idle_source = Gst.ElementFactory.make("videotestsrc", "video_idle_source")
        idle_capsfilter = Gst.ElementFactory.make("capsfilter", "video_idle_caps")
        if not all((selector, idle_source, idle_capsfilter)):
            raise RuntimeError("Failed to create the video demand selector")

        idle_source.set_property("is-live", True)
        idle_source.set_property("do-timestamp", True)
        idle_source.set_property("pattern", VIDEO_TEST_PATTERN_BLACK)
        idle_capsfilter.set_property("caps", self._processing_raw_caps())

        for element in (selector, idle_source, idle_capsfilter):
            pipeline.add(element)
        idle_source.link(idle_capsfilter)

        camera_pad = selector.request_pad_simple("sink_%u")
        idle_pad = selector.request_pad_simple("sink_%u")
        if camera_pad is None or idle_pad is None:
            raise RuntimeError("Failed to request video selector pads")
        if camera_source.get_static_pad("src").link(camera_pad) != Gst.PadLinkReturn.OK:
            raise RuntimeError("Failed to link camera to the video demand selector")
        if idle_capsfilter.get_static_pad("src").link(idle_pad) != Gst.PadLinkReturn.OK:
            raise RuntimeError("Failed to link idle video to the demand selector")

        selector.set_property("active-pad", idle_pad)
        self._video_demand_selector = selector
        self._video_camera_pad = camera_pad
        self._video_idle_pad = idle_pad
        return selector

    def _set_video_consumer_active(self, peer_id: str, *, active: bool) -> None:
        """Open video processing for the first WebRTC peer and close it after the last."""
        if self._video_ipc_enabled:
            return

        with self._video_consumers_lock:
            was_active = bool(self._video_consumers)
            if active:
                self._video_consumers.add(peer_id)
            else:
                self._video_consumers.discard(peer_id)
            is_active = bool(self._video_consumers)
            consumer_count = len(self._video_consumers)

        if was_active == is_active:
            return

        gate = self._video_demand_gate
        if gate is None:
            self._logger.warning("Video demand changed before its gate was available")
            return
        selector = self._video_demand_selector
        if is_active:
            gate.set_property("drop", False)
            if selector is not None and self._video_camera_pad is not None:
                selector.set_property("active-pad", self._video_camera_pad)
        else:
            if selector is not None and self._video_idle_pad is not None:
                selector.set_property("active-pad", self._video_idle_pad)
            gate.set_property("drop", True)
        self._logger.info(
            "WebRTC video processing %s (%d active consumer%s).",
            "enabled" if is_active else "suspended",
            consumer_count,
            "" if consumer_count == 1 else "s",
        )

    def _configure_video(
        self, cam_path: str, pipeline: Gst.Pipeline, webrtcsink: Gst.Element
    ) -> None:
        """Configure the video pipeline based on the detected camera and platform.

        The pipeline is structured as:

            camera_source → [optional decode/convert] → tee
                ├─ IPC branch  (unixfdsink on Linux/macOS, win32ipcvideosink on Windows)
                └─ WebRTC branch:
                     RPi (imx708): v4l2h264enc → capsfilter_h264 → webrtcsink
                     Others:       raw video → webrtcsink (encodes internally)

        Args:
            cam_path: Camera device path or special value ('' for no camera,
                'use_sim' for MuJoCo UDP, 'imx708' for RPi CSI, or a platform
                device path).
            pipeline: The GStreamer pipeline to add elements to.
            webrtcsink: The webrtcsink element for WebRTC output.

        """
        self._logger.debug(f"Configuring video: cam_path={cam_path}")

        # --- No camera ---
        if cam_path == "":
            self._logger.warning("No camera detected. Video pipeline not configured.")
            return

        # --- Build the camera source chain (ends with raw video) ---
        source_elements: list[Gst.Element] = []

        if cam_path == "use_sim":
            # TODO: Optimize later by feeding frames directly via appsrc
            # instead of UDP loopback.
            source_elements = self._build_sim_source()

        elif cam_path == "use_mockup_sim":
            source_elements = self._build_autovideo_source()

        elif cam_path == "imx708":
            # Raspberry Pi CSI camera (libcamerasrc)
            source_elements = self._build_libcamera_source()

        elif platform.system() == "Windows":
            source_elements = self._build_windows_source(cam_path)

        elif platform.system() == "Darwin":
            source_elements = self._build_macos_source(cam_path)

        else:
            # Linux V4L2 USB camera
            source_elements = self._build_v4l2_source(cam_path)

        if not source_elements:
            self._logger.error("Failed to create camera source elements.")
            return

        # --- Add all source elements to the pipeline and link them ---
        for elem in source_elements:
            pipeline.add(elem)
        for i in range(len(source_elements) - 1):
            source_elements[i].link(source_elements[i + 1])

        last_source = source_elements[-1]

        is_rpi = cam_path == "imx708"
        self._still_output = self._build_still_output(pipeline, is_rpi=is_rpi)

        if not self._video_ipc_enabled:
            last_source = self._build_video_demand_selector(last_source, pipeline)

        # Pin the raw video format before the tee so that both branches
        # receive a known format.  On non-RPi paths this must be a format
        # that differs from BGR (the IPC branch output format), otherwise
        # the IPC-branch videoconvert would run in passthrough mode and
        # skip the FD-backed buffer re-allocation that unixfdsink requires.
        if not is_rpi:
            caps_raw = self._processing_raw_caps()
            capsfilter_raw = Gst.ElementFactory.make("capsfilter", "pre_tee_caps")
            capsfilter_raw.set_property("caps", caps_raw)
            pipeline.add(capsfilter_raw)
            last_source.link(capsfilter_raw)
            last_source = capsfilter_raw

            # On macOS the idle videotestsrc and avfvideosrc negotiate the same
            # format with different optional fields (multiview-mode,
            # pixel-aspect-ratio, interlace-mode). webrtcsink treats the
            # demand selector's switch between them as a renegotiation, which
            # it does not support, and the camera fails with not-negotiated.
            # Rewrite the caps to one identical form after the capsfilter.
            if platform.system() == "Darwin":
                caps_setter = Gst.ElementFactory.make(
                    "capssetter", "pre_tee_caps_setter"
                )
                caps_setter.set_property("caps", caps_raw)
                caps_setter.set_property("replace", True)
                caps_setter.set_property("join", False)
                pipeline.add(caps_setter)
                last_source.link(caps_setter)
                last_source = caps_setter

        # --- Tee: split into IPC + WebRTC branches ---
        tee = Gst.ElementFactory.make("tee")
        pipeline.add(tee)
        last_source.link(tee)

        # IPC branch: share camera with local applications when requested.
        if self._video_ipc_enabled:
            self._build_ipc_branch(tee, pipeline, is_rpi=is_rpi)
        else:
            self._logger.info("Local video IPC is disabled.")

        # WebRTC branch
        queue_webrtc = Gst.ElementFactory.make("queue", "queue_webrtc")
        # Live video must never build a stale-frame backlog when encoding or
        # scheduling falls behind. Keep only the newest frame and recover by
        # dropping video rather than starving audio and control processing.
        queue_webrtc.set_property("leaky", 2)
        queue_webrtc.set_property("max-size-buffers", 1)
        queue_webrtc.set_property("max-size-bytes", 0)
        queue_webrtc.set_property("max-size-time", 0)
        pipeline.add(queue_webrtc)
        tee.link(queue_webrtc)

        if is_rpi:
            # RPi: use hardware H264 encoder (webrtcsink doesn't have v4l2h264enc)
            self._build_rpi_encoder_branch(queue_webrtc, pipeline, webrtcsink)
        else:
            # All other platforms: feed raw video, let webrtcsink handle encoding
            queue_webrtc.link(webrtcsink)

    def _build_sim_source(self) -> list[Gst.Element]:
        """Build source chain for MuJoCo simulation (UDP raw video)."""
        udpsrc = Gst.ElementFactory.make("udpsrc")
        udpsrc.set_property("port", 5005)
        caps = Gst.Caps.from_string(
            "application/x-rtp,media=(string)video,clock-rate=(int)90000,"
            "encoding-name=(string)RAW,sampling=(string)RGB,depth=(string)8,"
            f"width=(string){self.resolution[0]},height=(string){self.resolution[1]},"
            "payload=(int)96"
        )
        udpsrc.set_property("caps", caps)

        queue = Gst.ElementFactory.make("queue")
        rtpvrawdepay = Gst.ElementFactory.make("rtpvrawdepay")
        videoconvert = Gst.ElementFactory.make("videoconvert")
        videorate = Gst.ElementFactory.make("videorate")

        elements = [
            udpsrc,
            queue,
            rtpvrawdepay,
            *self._build_video_demand_gate(),
            videoconvert,
            videorate,
        ]
        if not all(elements):
            raise RuntimeError("Failed to create simulation video source elements")
        return elements

    def _build_autovideo_source(self) -> list[Gst.Element]:
        """Build source chain using autovideosrc (auto-detect system camera).

        Used by mockup simulation to grab video from whatever camera is
        available on the host system.
        """
        camsrc = Gst.ElementFactory.make("autovideosrc")
        videoconvert = Gst.ElementFactory.make("videoconvert")
        videorate = Gst.ElementFactory.make("videorate")

        caps_raw = Gst.Caps.from_string(
            f"video/x-raw,width={self.resolution[0]},"
            f"height={self.resolution[1]},"
            f"framerate={self.framerate}/1"
        )
        capsfilter = Gst.ElementFactory.make("capsfilter")
        capsfilter.set_property("caps", caps_raw)

        elements = [
            camsrc,
            *self._build_video_demand_gate(),
            videoconvert,
            videorate,
            capsfilter,
        ]
        if not all(elements):
            raise RuntimeError("Failed to create autovideo source elements")
        return elements

    def _build_libcamera_source(self) -> list[Gst.Element]:
        """Build source chain for RPi CSI camera (libcamerasrc).

        The stream comes from the image signal processor's smaller output, on
        the source's ``src`` pad; `_build_still_output` takes stills and
        photos from its larger one. The sensor mode is pinned to the whole
        sensor, so both show the lens's full field.
        """
        camerasrc = Gst.ElementFactory.make("libcamerasrc", "camera_source")
        capsfilter = Gst.ElementFactory.make("capsfilter")
        capsfilter.set_property("caps", self._rpi_stream_caps())

        elements = [camerasrc, capsfilter, *self._build_video_demand_gate()]
        if not all(elements):
            raise RuntimeError("Failed to create libcamerasrc elements")
        camerasrc.set_property(
            "sensor-config", Gst.Structure.new_from_string(RPI_STREAM_SENSOR_CONFIG)
        )
        Gst.util_set_object_arg(
            camerasrc.get_static_pad("src"), "stream-role", "view-finder"
        )
        self._camera_source = camerasrc
        return elements

    def _rpi_stream_caps(self) -> Gst.Caps:
        """Caps of the RPi camera's smaller output: the shared NV12 stream."""
        width, height = self.processing_resolution
        return Gst.Caps.from_string(
            f"video/x-raw,width={width},height={height},"
            f"framerate={self.processing_framerate}/1,format={RPI_STREAM_FORMAT},"
            f"colorimetry={RPI_COLORIMETRY},interlace-mode=progressive"
        )

    def _rpi_still_caps(
        self, width: int, height: int, framerate: Optional[int]
    ) -> Gst.Caps:
        """Caps of the RPi camera's larger output: I420 in the stream's colours."""
        rate = "" if framerate is None else f"framerate={framerate}/1,"
        return Gst.Caps.from_string(
            f"video/x-raw,width={width},height={height},{rate}format=I420,"
            f"colorimetry={RPI_COLORIMETRY},interlace-mode=progressive"
        )

    def _still_tee_for(
        self,
        camsrc: Gst.Element,
        capsfilter: Gst.Element,
        limited_capsfilter: Gst.Element,
    ) -> list[Gst.Element]:
        """Return the tee that taps an MJPEG camera's frames for stills.

        It sits before the stream's decoder and demand gate, so a still is the
        camera's own JPEG, given whether or not the stream is being decoded.
        Cameras whose specs name no still get no tee.
        """
        if self.camera_specs.still_resolution is None:
            return []
        tee = Gst.ElementFactory.make("tee", "still_tee")
        if tee is None:
            raise RuntimeError("Failed to create the still tee")
        self._camera_source = camsrc
        self._mjpeg_capsfilters = (capsfilter, limited_capsfilter)
        self._still_tee = tee
        return [tee]

    def _build_still_output(
        self, pipeline: Gst.Pipeline, *, is_rpi: bool
    ) -> Optional[StillOutput]:
        """Add the closed output that gives stills and photos, if any.

        Raspberry Pi: the camera's second output (a ``src_%u`` request pad).
        MJPEG cameras: the still tee their source chain made. Others give
        none.
        """
        still = self.camera_specs.still_resolution
        source = self._camera_source
        if still is None or source is None:
            return None
        photo = self.camera_specs.photo_resolution
        still_size = (still.value[0], still.value[1])
        if is_rpi:
            pad = source.request_pad_simple("src_%u")
            capsfilter = Gst.ElementFactory.make("capsfilter", "still_caps")
            if pad is None or capsfilter is None:
                raise RuntimeError("Failed to create the camera's still output")
            pipeline.add(capsfilter)
            if pad.link(capsfilter.get_static_pad("sink")) != Gst.PadLinkReturn.OK:
                raise RuntimeError("Failed to link the camera's still output")
            still_caps = self._rpi_still_caps(*still_size, self.processing_framerate)
            capsfilter.set_property("caps", still_caps)
            queue, valve, sink = build_still_branch(pipeline, "still")
            if not capsfilter.link(queue):
                raise RuntimeError("Failed to link the still branch")
            photo_mode = None
            if photo is not None:
                photo_size = (photo.value[0], photo.value[1])
                photo_mode = CameraMode(
                    size=photo_size,
                    caps=((capsfilter, self._rpi_still_caps(*photo_size, None)),),
                    sensor_config=RPI_PHOTO_SENSOR_CONFIG,
                )
            return StillOutput(
                pipeline=pipeline,
                source=source,
                valve=valve,
                sink=sink,
                still=CameraMode(
                    size=still_size,
                    caps=((capsfilter, still_caps),),
                    sensor_config=RPI_STREAM_SENSOR_CONFIG,
                ),
                photo=photo_mode,
                photo_settle_s=0.0,
                logger=self._logger,
            )
        tee = self._still_tee
        if tee is None or self._mjpeg_capsfilters is None:
            return None
        source_caps, limited_caps = self._mjpeg_capsfilters
        queue, valve, sink = build_still_branch(pipeline, "still")
        if not tee.link(queue):
            raise RuntimeError("Failed to link the still branch")
        photo_mode = None
        # The switch is tried on Linux's V4L2 only; elsewhere the camera's
        # start applies stored settings again.
        if photo is not None and platform.system() == "Linux":
            width, height, framerate, _ = photo.value
            limited_rate = min(self.processing_framerate, framerate)
            photo_mode = CameraMode(
                size=(width, height),
                caps=(
                    (
                        source_caps,
                        Gst.Caps.from_string(
                            f"image/jpeg,width={width},height={height},"
                            f"framerate={framerate}/1"
                        ),
                    ),
                    (
                        limited_caps,
                        Gst.Caps.from_string(
                            f"image/jpeg,width={width},height={height},"
                            f"framerate={limited_rate}/1"
                        ),
                    ),
                ),
            )
        return StillOutput(
            pipeline=pipeline,
            source=source,
            valve=valve,
            sink=sink,
            still=CameraMode(
                size=self.resolution,
                caps=(
                    (source_caps, source_caps.get_property("caps")),
                    (limited_caps, limited_caps.get_property("caps")),
                ),
            ),
            photo=photo_mode,
            photo_settle_s=USB_PHOTO_SETTLE_S,
            logger=self._logger,
        )

    def _release_still_output(self) -> None:
        """Forget the still output and what it was built from."""
        output = self._still_output
        self._still_output = None
        self._camera_source = None
        self._mjpeg_capsfilters = None
        self._still_tee = None
        if output is not None:
            output.close()

    @property
    def still_size(self) -> Optional[tuple[int, int]]:
        """Width and height of the camera's stills, or None without any."""
        output = self._still_output
        return None if output is None else output.still_size

    @property
    def photo_size(self) -> Optional[tuple[int, int]]:
        """Width and height of the camera's photos, or None without any."""
        output = self._still_output
        return None if output is None else output.photo_size

    def capture_still(self) -> bytes:
        """Return a JPEG of the camera's next frame, at its still size.

        The frame is exposed after the call, so a client that waited for the
        robot to stand still gets a still picture.

        Raises:
            RuntimeError: The camera gives no stills, it is not running, or no
                frame came in time.

        """
        with self._media_lock:
            output = self._still_output
            if output is None:
                raise RuntimeError("This camera gives no stills")
            return output.capture_still()

    def capture_photo(self) -> bytes:
        """Return a JPEG at the sensor's full resolution.

        The camera switches its mode for the photo and back, without closing.
        The stream keeps its caps and field and misses about half a second.

        Raises:
            RuntimeError: The camera takes no photos, it is not running, it
                would not switch, or no frame came in time.

        """
        with self._media_lock:
            output = self._still_output
            if output is None:
                raise RuntimeError("This camera takes no photos")
            return output.capture_photo()

    def _build_v4l2_source(self, device_path: str) -> list[Gst.Element]:
        """Build source chain for Linux V4L2 USB camera.

        A capsfilter is placed after v4l2src to explicitly negotiate the
        MJPEG format, resolution and framerate.  Without it, v4l2src may
        auto-negotiate an undesirable format (e.g. YUYV at low fps).
        """
        camsrc = Gst.ElementFactory.make("v4l2src")
        camsrc.set_property("device", device_path)
        camsrc.set_property("do-timestamp", True)
        self._apply_camera_profile_once_streaming(camsrc, device_path)

        caps_mjpeg = Gst.Caps.from_string(
            f"image/jpeg,width={self.resolution[0]},"
            f"height={self.resolution[1]},"
            f"framerate={self.framerate}/1"
        )
        capsfilter = Gst.ElementFactory.make("capsfilter")
        capsfilter.set_property("caps", caps_mjpeg)

        queue = Gst.ElementFactory.make("queue", "source_mjpeg_queue")
        queue.set_property("leaky", 2)
        queue.set_property("max-size-buffers", 1)
        queue.set_property("max-size-bytes", 0)
        queue.set_property("max-size-time", 0)
        queue.set_property("flush-on-eos", True)
        self._deprioritize_streaming_thread_once(queue, label="camera-source")

        videorate = Gst.ElementFactory.make("videorate", "source_mjpeg_videorate")
        videorate.set_property("drop-only", True)
        videorate.set_property("max-rate", self.processing_framerate)
        videorate.set_property("qos", True)

        limited_caps = Gst.Caps.from_string(
            f"image/jpeg,width={self.resolution[0]},"
            f"height={self.resolution[1]},"
            f"framerate={self.processing_framerate}/1"
        )
        limited_capsfilter = Gst.ElementFactory.make(
            "capsfilter", "source_mjpeg_limited_caps"
        )
        limited_capsfilter.set_property("caps", limited_caps)

        # Discard compressed frames before paying the JPEG decode cost.
        jpegdec = Gst.ElementFactory.make("jpegdec")
        jpegdec.set_property("qos", True)
        videoscale = Gst.ElementFactory.make("videoscale")
        videoconvert = Gst.ElementFactory.make("videoconvert")

        elements = [
            camsrc,
            capsfilter,
            queue,
            videorate,
            limited_capsfilter,
            *self._still_tee_for(camsrc, capsfilter, limited_capsfilter),
            *self._build_video_demand_gate(),
            jpegdec,
            videoscale,
            videoconvert,
        ]
        if not all(elements):
            raise RuntimeError("Failed to create V4L2 video source elements")
        return elements

    def _build_windows_source(self, device_name: str) -> list[Gst.Element]:
        """Build source chain for Windows Media Foundation camera.

        A capsfilter is placed after mfvideosrc to explicitly negotiate the
        MJPEG format, resolution and framerate.  Without it, mfvideosrc may
        auto-negotiate a format (e.g. NV12 at a low fps) that cannot satisfy
        the downstream I420 capsfilter, causing the source to error out with
        "streaming stopped, reason error (-5)".
        """
        camsrc = Gst.ElementFactory.make("mfvideosrc")
        camsrc.set_property("device-name", device_name)
        self._apply_camera_profile_once_streaming(camsrc, device_name)

        caps_mjpeg = Gst.Caps.from_string(
            f"image/jpeg,width={self.resolution[0]},"
            f"height={self.resolution[1]},"
            f"framerate={self.framerate}/1"
        )
        capsfilter = Gst.ElementFactory.make("capsfilter")
        capsfilter.set_property("caps", caps_mjpeg)

        queue = Gst.ElementFactory.make("queue")
        queue.set_property("leaky", 2)
        queue.set_property("max-size-buffers", 2)

        videorate = Gst.ElementFactory.make("videorate", "source_mjpeg_videorate")
        videorate.set_property("drop-only", True)
        videorate.set_property("max-rate", self.processing_framerate)
        limited_caps = Gst.Caps.from_string(
            f"image/jpeg,width={self.resolution[0]},"
            f"height={self.resolution[1]},"
            f"framerate={self.processing_framerate}/1"
        )
        limited_capsfilter = Gst.ElementFactory.make(
            "capsfilter", "source_mjpeg_limited_caps"
        )
        limited_capsfilter.set_property("caps", limited_caps)
        jpegdec = Gst.ElementFactory.make("jpegdec")
        videoscale = Gst.ElementFactory.make("videoscale")
        videoconvert = Gst.ElementFactory.make("videoconvert")

        elements = [
            camsrc,
            capsfilter,
            queue,
            videorate,
            limited_capsfilter,
            *self._still_tee_for(camsrc, capsfilter, limited_capsfilter),
            *self._build_video_demand_gate(),
            jpegdec,
            videoscale,
            videoconvert,
        ]
        if not all(elements):
            raise RuntimeError("Failed to create Windows video source elements")
        return elements

    def _apply_camera_profile_once_streaming(
        self, camsrc: Gst.Element, camera: str
    ) -> None:
        """Have the camera profile applied at the camera's first buffer."""
        if self._camera_auto_exposure_priority:
            camsrc.get_static_pad("src").add_probe(
                Gst.PadProbeType.BUFFER,
                self._on_first_camera_buffer,
                camera,
            )

    def _on_first_camera_buffer(
        self,
        pad: Gst.Pad,
        info: Gst.PadProbeInfo,
        camera: str,
    ) -> Gst.PadProbeReturn:
        """Apply the camera profile once the camera streams, off the streaming thread."""
        del pad, info
        Thread(
            target=self._apply_camera_profile,
            args=(camera,),
            name="camera-profile",
            daemon=True,
        ).start()
        return Gst.PadProbeReturn.REMOVE

    def _apply_camera_profile(self, camera: str) -> None:
        """Enable auto-exposure priority once the camera streams.

        Without it automatic exposure keeps the frame rate and a dim room
        comes out dark. Windows applies its stored per-user camera defaults
        whenever an application starts the camera, and nothing sets the
        control on macOS, so the first frame marks the earliest point the
        setting sticks until the next camera start.
        """
        try:
            controls = open_camera_controls(camera, self.camera_specs)
            try:
                reported = controls.set_auto_exposure_priority(True)
            finally:
                controls.close()
        except Exception as exc:
            self._logger.warning(
                "Could not enable auto-exposure priority on camera %r: %s",
                camera,
                exc,
            )
            return
        if reported != 1:
            self._logger.warning(
                "Camera %r reports auto-exposure priority %d after enabling it",
                camera,
                reported,
            )
            return
        self._logger.info("Enabled auto-exposure priority on camera %r", camera)

    def hold_camera_focus(self) -> None:
        """Stop the camera's lens until `release_camera_focus`.

        The Reachy USB camera focuses by itself all the time, and its picture's
        magnification follows the lens by about a percent: what is measured
        between two frames needs the lens still. The lens goes to the camera
        model's `focus_hold_position`, or stays where it stands when the model
        names none. A camera nothing moves the lens of (the Raspberry Pi's CSI
        camera, a simulated one) is left alone.

        Raises:
            RuntimeError: There is no camera, or its focus cannot be reached.

        """
        if not self._cam_path:
            raise RuntimeError("No camera whose focus to hold")
        if self._cam_path in _CAMERAS_WITH_A_STILL_LENS:
            return
        controls = open_camera_controls(self._cam_path, self.camera_specs)
        try:
            controls.hold_focus(self.camera_specs.focus_hold_position)
        finally:
            controls.close()
        self._logger.info("Camera focus held")

    def release_camera_focus(self) -> None:
        """Let the camera focus by itself again after `hold_camera_focus`.

        Raises:
            RuntimeError: There is no camera, or its focus cannot be reached.

        """
        if not self._cam_path:
            raise RuntimeError("No camera whose focus to release")
        if self._cam_path in _CAMERAS_WITH_A_STILL_LENS:
            return
        controls = open_camera_controls(self._cam_path, self.camera_specs)
        try:
            controls.release_focus()
        finally:
            controls.close()
        self._logger.info("Camera focus released")

    def _build_macos_source(self, device_index: str) -> list[Gst.Element]:
        """Build source chain for macOS AVFoundation camera.

        Unlike v4l2src and mfvideosrc which expose raw MJPEG streams,
        avfvideosrc typically decodes MJPEG internally and presents raw
        video to GStreamer.  A capsfilter pins the resolution and
        framerate so that auto-negotiation does not pick an undesirable
        mode (e.g. low-fps NV12 instead of the camera's preferred
        1920x1080@60).
        """
        # Device detection can pick another camera (e.g. the built-in FaceTime
        # camera), so allow pinning the avfvideosrc index explicitly.
        override = os.environ.get("REACHY_MINI_CAMERA_INDEX", "").strip()
        self._logger.info(
            "macOS camera: detected device-index=%s, REACHY_MINI_CAMERA_INDEX=%r, caps=%sx%s@%s",
            device_index,
            override or None,
            self.resolution[0],
            self.resolution[1],
            self.framerate,
        )
        if override:
            device_index = override
        camsrc = Gst.ElementFactory.make("avfvideosrc")
        camsrc.set_property("device-index", int(device_index))
        self._apply_camera_profile_once_streaming(camsrc, device_index)

        caps_raw = Gst.Caps.from_string(
            f"video/x-raw,width={self.resolution[0]},"
            f"height={self.resolution[1]},"
            f"framerate={self.framerate}/1"
        )
        capsfilter = Gst.ElementFactory.make("capsfilter")
        capsfilter.set_property("caps", caps_raw)

        queue = Gst.ElementFactory.make("queue")
        videorate = Gst.ElementFactory.make("videorate")
        videorate.set_property("drop-only", True)
        videorate.set_property("max-rate", self.processing_framerate)
        videoscale = Gst.ElementFactory.make("videoscale")
        videoconvert = Gst.ElementFactory.make("videoconvert")

        elements = [
            camsrc,
            capsfilter,
            queue,
            videorate,
            *self._build_video_demand_gate(),
            videoscale,
            videoconvert,
        ]
        if not all(elements):
            raise RuntimeError("Failed to create macOS video source elements")
        return elements

    def _build_ipc_branch(
        self, tee: Gst.Element, pipeline: Gst.Pipeline, *, is_rpi: bool = False
    ) -> None:
        """Build the IPC branch for sharing camera with local applications.

        Linux/macOS: unixfdsink at CAMERA_SOCKET_PATH
        Windows: win32ipcvideosink with CAMERA_PIPE_NAME

        On RPi (libcamerasrc) the camera produces dmabuf-backed buffers, so
        ``unixfdsink`` works directly behind the ``tee``.

        On all other platforms the camera chain produces regular system-memory
        buffers.  ``unixfdsink`` requires FD-backed (memfd) buffers and
        proposes a ``GstShmAllocator`` via the allocation query.  However,
        when it sits behind a ``tee`` together with ``webrtcsink``, the
        allocation query is won by ``webrtcsink`` and upstream elements
        allocate system-memory buffers instead — causing ``unixfdsink`` to
        reject them with *"Expecting buffers with FD memories"*.

        The fix inserts two elements before ``unixfdsink``:

        1. ``identity drop-allocation=true`` — blocks the conflicting
           allocation query from propagating upstream through the ``tee``,
           so ``unixfdsink`` can negotiate its own allocator independently.
        2. ``videoconvert`` with a forced output format (BGR) — because the
           allocation query is blocked, ``videoconvert`` honours
           ``unixfdsink``'s ``GstShmAllocator`` proposal and allocates new
           output buffers backed by ``memfd``.  A format change (e.g.
           I420 → BGR) is required to prevent ``videoconvert`` from running
           in passthrough mode (which would just forward the original
           system-memory buffer unchanged).

        Using BGR as the IPC format has the added benefit that the client-
        side reader (``camera_gstreamer.py``) can consume frames directly
        without an extra ``videoconvert`` step.
        """
        queue_ipc = Gst.ElementFactory.make("queue", "queue_ipc")
        pipeline.add(queue_ipc)
        tee.link(queue_ipc)

        # max-rate (not a capsfilter) caps the rate without a caps constraint, so unixfdsink's FD path survives.
        videorate_ipc = Gst.ElementFactory.make("videorate", "ipc_videorate")
        videorate_ipc.set_property("drop-only", True)
        videorate_ipc.set_property("max-rate", IPC_FPS)
        pipeline.add(videorate_ipc)
        queue_ipc.link(videorate_ipc)

        if platform.system() == "Windows":
            ipc_sink = Gst.ElementFactory.make("win32ipcvideosink")
            if ipc_sink is None:
                self._logger.warning(
                    "win32ipcvideosink not available. "
                    "Local camera IPC will not work on Windows."
                )
                return
            ipc_sink.set_property("pipe-name", CAMERA_PIPE_NAME)
        else:
            # Linux and macOS both use unixfdsink
            ipc_sink = Gst.ElementFactory.make("unixfdsink")
            if ipc_sink is None:
                self._logger.warning(
                    "unixfdsink not available. Local camera IPC will not work."
                )
                return
            if is_local_camera_available():
                # Prevent crash if socket already exists
                os.remove(CAMERA_SOCKET_PATH)
            ipc_sink.set_property("socket-path", CAMERA_SOCKET_PATH)

        # On RPi, libcamerasrc produces dmabuf FD-backed buffers natively,
        # so unixfdsink works directly.  On other platforms we need the
        # identity + videoconvert workaround described above.
        if is_rpi:
            pipeline.add(ipc_sink)
            videorate_ipc.link(ipc_sink)
        else:
            identity = Gst.ElementFactory.make("identity", "ipc_identity")
            identity.set_property("drop-allocation", True)

            videoconvert_ipc = Gst.ElementFactory.make(
                "videoconvert", "ipc_videoconvert"
            )

            caps_bgr = Gst.Caps.from_string(
                f"video/x-raw,format=BGR,"
                f"width={self.processing_resolution[0]},"
                f"height={self.processing_resolution[1]},"
                f"framerate={IPC_FPS}/1"
            )
            capsfilter_ipc = Gst.ElementFactory.make("capsfilter", "ipc_capsfilter")
            capsfilter_ipc.set_property("caps", caps_bgr)

            for elem in [identity, videoconvert_ipc, capsfilter_ipc, ipc_sink]:
                pipeline.add(elem)

            videorate_ipc.link(identity)
            identity.link(videoconvert_ipc)
            videoconvert_ipc.link(capsfilter_ipc)
            capsfilter_ipc.link(ipc_sink)

    def _build_rpi_encoder_branch(
        self,
        queue_webrtc: Gst.Element,
        pipeline: Gst.Pipeline,
        webrtcsink: Gst.Element,
    ) -> None:
        """Build the RPi hardware H264 encoder branch.

        webrtcsink does not have v4l2h264enc, so we encode explicitly on RPi.
        """
        v4l2h264enc = Gst.ElementFactory.make("v4l2h264enc")
        width, height = self.processing_resolution
        bitrate = rpi_h264_bitrate(width, height)
        self._logger.info(f"RPi H264 encoder: {width}x{height} at {bitrate} bit/s")
        extra_controls_structure = Gst.Structure.new_empty("extra-controls")
        extra_controls_structure.set_value("repeat_sequence_header", 1)
        extra_controls_structure.set_value("video_bitrate", bitrate)
        extra_controls_structure.set_value("h264_i_frame_period", 60)
        extra_controls_structure.set_value("video_gop_size", 256)
        v4l2h264enc.set_property("extra-controls", extra_controls_structure)

        # H264 Level 3.1 + Constrained Baseline for Safari/WebKit compatibility
        caps_h264 = Gst.Caps.from_string(
            "video/x-h264,stream-format=byte-stream,alignment=au,"
            "level=(string)3.1,profile=(string)constrained-baseline"
        )
        capsfilter_h264 = Gst.ElementFactory.make("capsfilter")
        capsfilter_h264.set_property("caps", caps_h264)

        if not all([v4l2h264enc, capsfilter_h264]):
            raise RuntimeError("Failed to create RPi H264 encoder elements")

        pipeline.add(v4l2h264enc)
        pipeline.add(capsfilter_h264)

        queue_webrtc.link(v4l2h264enc)
        v4l2h264enc.link(capsfilter_h264)
        capsfilter_h264.link(webrtcsink)

    def _configure_audio(self, pipeline: Gst.Pipeline, webrtcsink: Gst.Element) -> None:
        """Configure the audio capture pipeline.

        Detects the audio device based on the platform and feeds it into
        webrtcsink for WebRTC streaming.  When no audio source is available
        (e.g. missing Reachy Mini Audio USB card on the wireless CM4), the
        audio branch is skipped entirely so that the failure does not tear
        down the shared webrtcsink pipeline — and with it, the video branch.
        """
        self._logger.debug("Configuring audio")

        audiosrc = self._build_audio_source()
        if audiosrc is None:
            self._logger.warning(
                "No audio source available. "
                "Streaming video only; audio will be unavailable."
            )
            return

        queue = Gst.ElementFactory.make("queue", "queue_audiosrc")
        capture_chain = self._make_audio_capture_caps_chain()
        pipeline.add(audiosrc)
        pipeline.add(queue)
        for element in capture_chain:
            pipeline.add(element)

        audiosrc.link(queue)

        queue.link(capture_chain[0])
        for upstream, downstream in zip(capture_chain, capture_chain[1:]):
            upstream.link(downstream)

        # Link into webrtcsink last, once the full upstream chain exists, so its
        # request pad / stream discovery sees a fully-linked input.
        capture_chain[-1].link(webrtcsink)

    def _make_audio_capture_caps_chain(self) -> list[Gst.Element]:
        """Normalize captured audio before handing it to ``webrtcsink``.

        Platform sources do not necessarily produce the format selected by
        ``webrtcsink``. In particular, the Reachy Mini WASAPI endpoint exposes
        native S16LE audio while ``webrtcsink`` negotiates F32LE. Linking the
        source directly lets those caps propagate all the way to
        ``wasapi2src`` without an element that converts the samples.

        Keep the WebRTC boundary explicit and platform-independent:
        ``audioconvert → audioresample → F32LE/16 kHz/stereo``.
        """
        audioconvert = Gst.ElementFactory.make("audioconvert", "capture_audioconvert")
        audioresample = Gst.ElementFactory.make(
            "audioresample", "capture_audioresample"
        )
        capsfilter = Gst.ElementFactory.make("capsfilter", "capture_audio_caps")
        capsfilter.set_property(
            "caps",
            Gst.Caps.from_string(
                "audio/x-raw,format=F32LE,rate=16000,channels=2,layout=interleaved"
            ),
        )
        return [audioconvert, audioresample, capsfilter]

    def _build_audio_source(self) -> Optional[Gst.Element]:
        """Build a platform-aware audio source element.

        Detection order:
        1. .asoundrc — on the wireless CM4 the ``.asoundrc`` file defines
           ALSA aliases (``reachymini_audio_src``).  When present we use
           ``alsasrc`` directly, matching the behaviour of the original
           daemon and avoiding PipeWire clock issues.  The Reachy Mini
           Audio USB card is checked first: if it is absent, the ALSA
           aliases in ``.asoundrc`` resolve to a missing ``hw:`` card and
           ``alsasrc`` would fail to open at pipeline start, tearing
           down the shared webrtcsink pipeline (video included).
        2. GstDeviceMonitor — finds the Reachy Mini Audio card by name and
           returns a platform-native element (pulsesrc, wasapi2src,
           osxaudiosrc).  Used on Lite and desktop platforms.
        3. autoaudiosrc — last resort when no Reachy Mini card is found.

        Returns:
            A GStreamer audio source element, or None if no audio is available.

        """
        # Wireless CM4: .asoundrc defines reachymini_audio_src alias
        if has_reachymini_asoundrc():
            respeaker = init_respeaker_usb()
            if respeaker is None:
                self._logger.warning(
                    "Reachy Mini Audio USB device not found — "
                    "skipping audio capture to keep the video pipeline alive."
                )
                return None
            respeaker.close()

            audiosrc = Gst.ElementFactory.make("alsasrc")
            audiosrc.set_property("device", "reachymini_audio_src")
            self._logger.info("Using ALSA device reachymini_audio_src for capture.")
            return audiosrc

        id_audio_card = get_audio_device("Source")

        if id_audio_card is not None:
            if platform.system() == "Windows":
                audiosrc = Gst.ElementFactory.make("wasapi2src")
                self._configure_windows_capture_source(audiosrc, id_audio_card)
                self._logger.info(
                    f"Using WASAPI device {id_audio_card} in exclusive mode for capture."
                )
            elif platform.system() == "Darwin":
                audiosrc = Gst.ElementFactory.make("osxaudiosrc")
                audiosrc.set_property("unique-id", id_audio_card)
                self._logger.info(
                    f"Using CoreAudio device {id_audio_card} for capture."
                )
            else:
                if id_audio_card.startswith("hw:"):
                    audiosrc = Gst.ElementFactory.make("alsasrc")
                    audiosrc.set_property("device", id_audio_card)
                    self._logger.info(f"Using ALSA device {id_audio_card} for capture.")
                else:
                    audiosrc = Gst.ElementFactory.make("pulsesrc")
                    audiosrc.set_property("device", f"{id_audio_card}")
                    self._logger.info(
                        f"Using PulseAudio/PipeWire device {id_audio_card} for capture."
                    )
            return audiosrc

        self._logger.warning(
            "No Reachy Mini audio card found, using default audio source."
        )
        return Gst.ElementFactory.make("autoaudiosrc")

    @staticmethod
    def _configure_windows_capture_source(
        audiosrc: Gst.Element,
        device_id: str,
    ) -> None:
        """Select the Reachy endpoint without Windows shared-mode downmixing."""
        audiosrc.set_property("device", device_id)
        audiosrc.set_property("exclusive", True)

    def _on_bus_message(
        self, bus: Gst.Bus, msg: Gst.Message, pipeline: Gst.Pipeline
    ) -> bool:
        with self._bus_lock:
            if pipeline not in self._bus_watches:
                return True
            if msg.type in (Gst.MessageType.ERROR, Gst.MessageType.EOS):
                if pipeline not in self._pending_pipeline_stops:
                    handle_default_bus_message(self._logger, msg, pipeline)
                    if pipeline == self._pipeline_sender:
                        self._error = (
                            str(msg.parse_error()[0])
                            if msg.type == Gst.MessageType.ERROR
                            else "Media stream ended"
                        )
                    self._pending_pipeline_stops[pipeline] = GLib.idle_add(
                        self._finish_pipeline, pipeline, priority=GLib.PRIORITY_DEFAULT
                    )
                return True
        return handle_default_bus_message(self._logger, msg, pipeline)

    def start(self) -> None:
        """Rebuild the pipeline from scratch and start it.

        Rebuilding ensures a clean state after stop() released all hardware.
        """
        with self._media_lock:
            if self._closed:
                raise RuntimeError("Media server is closed")
            self.stop()
            self._stopping = False
            self._error = None
            try:
                self._build_pipeline()
                assert self._pipeline_sender is not None
                result = self._pipeline_sender.set_state(Gst.State.PLAYING)
                if result == Gst.StateChangeReturn.FAILURE:
                    raise RuntimeError("Could not start media pipeline")
                self._schedule_latency_dump()
            except Exception:
                self.stop()
                raise

    def stop(self) -> None:
        """Release all media pipelines and GLib sources; safe to call repeatedly."""
        with self._media_lock:
            self._stopping = True
            if self._latency_source_id is not None:
                GLib.source_remove(self._latency_source_id)
                self._latency_source_id = None
            # Stop the sender first so pad-added cannot create another playback
            # pipeline while we are tearing down the incoming-audio registry.
            if self._pipeline_sender is not None:
                self._dispose_pipeline(self._pipeline_sender)
                self._pipeline_sender = None
                self._bus_sender = None
            for peer_id in list(self._incoming_audio):
                self._cleanup_incoming_audio(peer_id)
            self.stop_sound()
            if self._head_wobbler is not None:
                self._head_wobbler.stop()
            with self._peer_states_lock:
                peers = list(self._peer_states)
            for peer_id in peers:
                self._teardown_negotiation_watchdog(peer_id)
            self._data_channels.clear()
            with self._video_consumers_lock:
                self._video_consumers.clear()
            self._video_demand_gate = None
            self._video_demand_selector = None
            self._video_camera_pad = None
            self._video_idle_pad = None
            self._release_still_output()
            self._webrtcechoprobe = None
            # Include partially constructed playback pipelines after a failed
            # element creation, even if they never reached the peer registry.
            with self._bus_lock:
                remaining = list(self._bus_watches)
            for pipeline in remaining:
                self._dispose_pipeline(pipeline)

    def play_sound(self, sound_file: str) -> None:
        """Play a sound file on the robot's speaker.

        Uses GStreamer's playbin element with a platform-aware audio sink.
        This is used for daemon-side sounds (wake-up, sleep, etc.).

        Args:
            sound_file: Path to the sound file to play. If the file is not
                found at the given path, it is looked up in the assets directory.

        """
        with self._media_lock:
            if self._closed:
                raise RuntimeError("Media server is closed")
            if not os.path.exists(sound_file):
                file_path = f"{ASSETS_ROOT_PATH}/{sound_file}"
                if not os.path.exists(file_path):
                    self._logger.error(
                        f"Sound file {sound_file} not found in assets directory "
                        "or given path."
                    )
                    return
            else:
                file_path = sound_file

            self.stop_sound()

            playbin = Gst.ElementFactory.make("playbin", "player")
            if not playbin:
                self._logger.error("Failed to create playbin element")
                return

            # Build file URI
            if os.name == "nt":
                uri_path = file_path.replace("\\", "/")
                if not uri_path.startswith("/") and ":" in uri_path:
                    uri = f"file:///{uri_path}"
                else:
                    uri = f"file://{uri_path}"
            else:
                uri = f"file://{file_path}"

            playbin.set_property("uri", uri)
            playbin.set_property("audio-sink", self._build_audiosink_tee_bin())

            if self._head_wobbler is not None:
                self._head_wobbler.reset()
                self._head_wobbler.start()

            self._playbin = playbin
            self._watch_pipeline(playbin)
            playbin.set_state(Gst.State.PLAYING)

    def stop_sound(self) -> None:
        """Stop the currently playing sound file.

        If no sound is currently playing this is a no-op.
        """
        with self._media_lock:
            if self._playbin is not None:
                self._dispose_pipeline(self._playbin)
                self._playbin = None

    def _build_audiosink_element(self) -> Optional[Gst.Element]:
        """Build a platform-aware audio sink GStreamer element.

        Same detection order as ``_build_audio_source()``: .asoundrc first
        (wireless CM4), then DeviceMonitor, then autoaudiosink.

        Returns:
            A GStreamer audio sink element, or None to use the default.

        """
        # Wireless CM4: .asoundrc defines reachymini_audio_sink alias
        if has_reachymini_asoundrc():
            audiosink = Gst.ElementFactory.make("alsasink")
            audiosink.set_property("device", "reachymini_audio_sink")
            self._logger.info("Using ALSA device reachymini_audio_sink for playback.")
            return audiosink

        id_audio_card = get_audio_device("Sink")

        if id_audio_card is not None:
            if platform.system() == "Windows":
                audiosink = Gst.ElementFactory.make("wasapi2sink")
                audiosink.set_property("device", id_audio_card)
                self._logger.info(f"Using WASAPI device {id_audio_card} for playback.")
            elif platform.system() == "Darwin":
                audiosink = Gst.ElementFactory.make("osxaudiosink")
                audiosink.set_property("unique-id", id_audio_card)
                self._logger.info(
                    f"Using CoreAudio device {id_audio_card} for playback."
                )
            else:
                if id_audio_card.startswith("hw:"):
                    audiosink = Gst.ElementFactory.make("alsasink")
                    audiosink.set_property("device", id_audio_card)
                    self._logger.info(
                        f"Using ALSA device {id_audio_card} for playback."
                    )
                else:
                    audiosink = Gst.ElementFactory.make("pulsesink")
                    audiosink.set_property("device", f"{id_audio_card}")
                    self._logger.info(
                        f"Using PulseAudio/PipeWire device {id_audio_card} for playback."
                    )
            return audiosink

        return Gst.ElementFactory.make("autoaudiosink")

    def _make_wobbler_appsink(self) -> Gst.Element:
        """Create a sync=True appsink that feeds audio to the head wobbler.

        new-sample fires at the buffer's PTS on the pipeline clock —
        the same instant the audiosink renders that audio.
        """
        appsink = Gst.ElementFactory.make("appsink")
        # Force mono so the speech tapper receives a 1-D float32 array.
        # The per-branch audioconvert handles the downmix.
        caps = Gst.Caps.from_string(
            f"audio/x-raw,format=F32LE,channels=1,rate={self.WOBBLER_SAMPLE_RATE},layout=interleaved"
        )
        appsink.set_property("caps", caps)
        appsink.set_property("drop", True)
        appsink.set_property("max-buffers", 5)
        appsink.set_property("sync", True)
        appsink.set_property("emit-signals", True)
        appsink.connect("new-sample", self._on_wobbler_sample)
        return appsink

    def _on_wobbler_sample(self, appsink: Gst.Element) -> Gst.FlowReturn:
        """GStreamer callback: forward audio buffer to the head wobbler.

        The appsink is sync=True so the callback fires at the buffer's
        PTS on the pipeline clock — audio is playing NOW.
        """
        sample = appsink.pull_sample()
        if sample is None or self._head_wobbler is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        data = buf.extract_dup(0, buf.get_size())
        pcm = np.frombuffer(data, dtype=np.float32)
        self._head_wobbler.feed(pcm, time.monotonic_ns())
        return Gst.FlowReturn.OK

    def _build_audiosink_tee_bin(self) -> Gst.Bin:
        """Build a Gst.Bin splitting audio to speaker and wobbler appsink.

        Per-branch audioconvert+audioresample isolate each leaf's caps
        from the other (the wobbler appsink demands F32LE/2/16000; the
        audiosink wants whatever the device prefers — e.g. on the
        wireless XMOS PCM, anything but its native rate triggers an
        IEC958 fallback that fails to open).

        The bin exposes a single ghost sink pad for use as a playbin audio-sink::

            ghost_sink → tee ─┬→ queue → audioconvert → audioresample → audiosink
                               └→ queue → audioconvert → audioresample → appsink
        """
        audio_bin = Gst.Bin.new("audio_tee_bin")

        tee = Gst.ElementFactory.make("tee")
        queue_speaker = Gst.ElementFactory.make("queue")
        ac_speaker = Gst.ElementFactory.make("audioconvert")
        ar_speaker = Gst.ElementFactory.make("audioresample")
        audiosink = self._build_audiosink_element()
        queue_wobbler = Gst.ElementFactory.make("queue")
        ac_wobbler = Gst.ElementFactory.make("audioconvert")
        ar_wobbler = Gst.ElementFactory.make("audioresample")
        appsink_wobbler = self._make_wobbler_appsink()

        for el in (
            tee,
            queue_speaker,
            ac_speaker,
            ar_speaker,
            audiosink,
            queue_wobbler,
            ac_wobbler,
            ar_wobbler,
            appsink_wobbler,
        ):
            audio_bin.add(el)

        tee.link(queue_speaker)
        queue_speaker.link(ac_speaker)
        ac_speaker.link(ar_speaker)
        ar_speaker.link(audiosink)

        tee.link(queue_wobbler)
        queue_wobbler.link(ac_wobbler)
        ac_wobbler.link(ar_wobbler)
        ar_wobbler.link(appsink_wobbler)

        ghost_pad = Gst.GhostPad.new("sink", tee.get_static_pad("sink"))
        audio_bin.add_pad(ghost_pad)

        return audio_bin

    def enable_wobbling(self, callback: Callable[[SpeechOffsets], None]) -> None:
        """Enable head wobbling driven by audio playback.

        Args:
            callback: Called with ``(x_m, y_m, z_m, roll_rad, pitch_rad,
                yaw_rad)`` for each movement hop.

        """
        if self._head_wobbler is not None:
            self._head_wobbler.stop()
        self._head_wobbler = HeadWobbler(callback, sample_rate=self.WOBBLER_SAMPLE_RATE)
        self._logger.info("Head wobbler enabled (daemon-side)")

    def disable_wobbling(self) -> None:
        """Disable head wobbling."""
        if self._head_wobbler is not None:
            self._head_wobbler.stop()
            self._head_wobbler = None
            self._logger.info("Head wobbler disabled (daemon-side)")

    def set_message_handler(
        self,
        handler: Callable[[str, str], None],  # cb(peer_id, message)
    ) -> None:
        """Set a callback for incoming data channel messages.

        Args:
            handler: Callback function that receives (peer_id, message)

        """
        self._on_data_message = handler

    def set_peer_disconnect_handler(
        self,
        handler: Callable[[str], None],  # cb(peer_id)
    ) -> None:
        """Set a callback fired when a WebRTC peer disconnects.

        The callback runs on the GStreamer/GLib thread (same context as
        ``_consumer_removed``) so consumers must hop back to their own
        loop before touching shared state.
        """
        self._on_peer_disconnect = handler

    def set_session_failed_handler(
        self,
        handler: Callable[[str, str, Dict[str, Any]], None],  # (peer_id, reason, diag)
    ) -> None:
        """Set a callback fired when the negotiation watchdog gives up on a peer.

        The callback runs on the GStreamer/GLib thread (or the
        webrtcbin internal thread for `connection-state == failed`),
        so consumers must hop back to their own loop before doing I/O.
        Typical wiring is to forward to the central signaling relay
        which converts the call into an ``endSession`` message for
        the JS client.

        Args:
            handler: ``(peer_id, reason, diagnostic_dict) -> None``.
                ``reason`` is one of ``SESSION_FAILED_REASON_*``.
                ``diagnostic_dict`` carries the snapshot of the
                webrtcbin state at failure time, suitable for logs.

        """
        self._on_session_failed = handler

    # ------------------------------------------------------------------
    # ICE negotiation watchdog (see `ICE_NEGOTIATION_DEADLINE_S`).
    # ------------------------------------------------------------------

    def _install_negotiation_watchdog(
        self, peer_id: str, webrtcbin: Gst.Element
    ) -> None:
        """Subscribe to webrtcbin's state notifications and start the deadline timer.

        Runs on the GLib main thread (called from `_consumer_added`).
        """
        self._teardown_negotiation_watchdog(peer_id)
        state = _PeerWebRTCState(peer_id=peer_id)
        with self._peer_states_lock:
            # In theory `consumer-added` fires once per peer_id, but
            # webrtcsink has been seen to re-add a peer after a brief
            # disconnect. Drop the previous watchdog if any to avoid
            # leaking timers.
            self._peer_states[peer_id] = state

        # `notify::*-state` fires every time the named property
        # changes, on whatever thread webrtcbin is using internally.
        # We pass `peer_id` as user data so the handlers don't need
        # to reverse-lookup the peer from the GObject.
        for signal, callback in (
            ("notify::ice-connection-state", self._on_ice_connection_state_change),
            ("notify::connection-state", self._on_connection_state_change),
            ("notify::signaling-state", self._on_signaling_state_change),
        ):
            handler_id = webrtcbin.connect(signal, callback, peer_id)
            with self._peer_states_lock:
                if self._peer_states.get(peer_id) is state:
                    state.signal_handlers.append((webrtcbin, handler_id))
                else:
                    webrtcbin.disconnect(handler_id)

        source_id = GLib.timeout_add_seconds(
            ICE_NEGOTIATION_DEADLINE_S,
            self._on_negotiation_deadline,
            peer_id,
        )
        with self._peer_states_lock:
            # The peer might have already been removed in the brief
            # window above (rare but possible on flaky networks).
            current = self._peer_states.get(peer_id)
            if current is state:
                current.watchdog_source_id = source_id
            else:
                # Peer is gone; cancel the timer we just scheduled.
                GLib.source_remove(source_id)

    def _teardown_negotiation_watchdog(self, peer_id: str) -> None:
        """Cancel the watchdog timer for `peer_id` and forget its state.

        Called from `_consumer_removed` (peer left cleanly) and from
        `_check_negotiation_deadline` (we just notified failure).
        Safe to call twice — the second call is a no-op.
        """
        with self._peer_states_lock:
            state = self._peer_states.pop(peer_id, None)
        if state is None:
            return
        for element, handler_id in state.signal_handlers:
            element.disconnect(handler_id)
        state.signal_handlers.clear()
        if state.watchdog_source_id is not None:
            try:
                GLib.source_remove(state.watchdog_source_id)
            except Exception:
                # `source_remove` raises (or returns False, depending
                # on the binding) if the source has already fired.
                # That's fine; we just wanted to make sure it's gone.
                pass

    def _on_ice_connection_state_change(
        self,
        webrtcbin: Gst.Element,
        _pspec: Any,
        peer_id: str,
    ) -> None:
        new_state = self._read_state_nick(webrtcbin, "ice-connection-state")
        with self._peer_states_lock:
            state = self._peer_states.get(peer_id)
            if state is None:
                return
            state.ice_state = new_state
        self._logger.debug(
            f"[watchdog] peer={peer_id} ice-connection-state -> {new_state}"
        )

    def _on_signaling_state_change(
        self,
        webrtcbin: Gst.Element,
        _pspec: Any,
        peer_id: str,
    ) -> None:
        new_state = self._read_state_nick(webrtcbin, "signaling-state")
        with self._peer_states_lock:
            state = self._peer_states.get(peer_id)
            if state is None:
                return
            state.signaling_state = new_state
        self._logger.debug(f"[watchdog] peer={peer_id} signaling-state -> {new_state}")

    def _on_connection_state_change(
        self,
        webrtcbin: Gst.Element,
        _pspec: Any,
        peer_id: str,
    ) -> None:
        new_state = self._read_state_nick(webrtcbin, "connection-state")
        snapshot: Optional[Dict[str, Any]] = None
        should_notify_failure = False
        with self._peer_states_lock:
            state = self._peer_states.get(peer_id)
            if state is None:
                return
            state.conn_state = new_state
            # `failed` is the terminal "we tried and gave up" state
            # webrtcbin reaches when ICE check pairs all fail. We
            # report it eagerly without waiting for the deadline, so
            # the JS client gets a fast rejection on bad networks.
            if new_state == "failed" and not state.failure_notified:
                state.failure_notified = True
                snapshot = state.asdict()
                should_notify_failure = True

        self._logger.info(f"[watchdog] peer={peer_id} connection-state -> {new_state}")

        if should_notify_failure and snapshot is not None:
            self._dispatch_session_failed(
                peer_id,
                SESSION_FAILED_REASON_PC_FAILED,
                snapshot,
            )
            self._teardown_negotiation_watchdog(peer_id)

    def _on_negotiation_deadline(self, peer_id: str) -> bool:
        """Run the watchdog deadline check for ``peer_id``.

        Fired by GLib ``ICE_NEGOTIATION_DEADLINE_S`` seconds after
        ``consumer-added``. Returns False so GLib drops the source
        automatically.
        """
        snapshot: Optional[Dict[str, Any]] = None
        is_stuck = False
        with self._peer_states_lock:
            state = self._peer_states.get(peer_id)
            if state is None:
                # Peer already cleaned up; nothing to do.
                return False
            # Connection is healthy if we're connected or completed.
            # The completed state means ICE has finished checking and
            # promoted a candidate pair.
            if state.conn_state in ("connected",) or state.ice_state in (
                "connected",
                "completed",
            ):
                # All good, but mark the timer as gone so
                # `_teardown_negotiation_watchdog` doesn't try to
                # remove an already-fired source.
                state.watchdog_source_id = None
                return False
            if state.failure_notified:
                # `connection-state == failed` already ran the
                # callback; don't double-fire.
                state.watchdog_source_id = None
                return False
            state.failure_notified = True
            state.watchdog_source_id = None
            snapshot = state.asdict()
            is_stuck = True

        if is_stuck and snapshot is not None:
            self._logger.error(
                f"[watchdog] peer={peer_id} stuck mid-negotiation "
                f"after {ICE_NEGOTIATION_DEADLINE_S}s, snapshot={snapshot}"
            )
            self._dispatch_session_failed(
                peer_id,
                SESSION_FAILED_REASON_ICE_TIMEOUT,
                snapshot,
            )
            self._teardown_negotiation_watchdog(peer_id)
        return False

    def _dispatch_session_failed(
        self,
        peer_id: str,
        reason: str,
        diagnostic: Dict[str, Any],
    ) -> None:
        """Invoke the user-supplied session-failed callback safely.

        Swallows exceptions so a misbehaving handler can't crash the
        GStreamer bus thread.
        """
        handler = self._on_session_failed
        if handler is None:
            self._logger.warning(
                f"[watchdog] peer={peer_id} reason={reason} but no "
                "session-failed handler is wired; the JS client will "
                "have to rely on its own timeout"
            )
            return
        try:
            handler(peer_id, reason, diagnostic)
        except Exception as e:
            self._logger.warning(f"session-failed handler raised for {peer_id}: {e}")

    @staticmethod
    def _read_state_nick(webrtcbin: Gst.Element, prop: str) -> str:
        """Read a webrtcbin enum property as its short string nick.

        Returns ``"connected"`` instead of
        ``GstWebRTCICEConnectionState.connected``. Returns ``"unknown"``
        if introspection fails - we never want a diagnostic helper to raise.
        """
        try:
            value = webrtcbin.get_property(prop)
            nick = getattr(value, "value_nick", None)
            if isinstance(nick, str) and nick:
                return nick
            return str(value)
        except Exception:
            return "unknown"

    def send_data_message(self, peer_id: Optional[str], message: str) -> None:
        """Send a message to connected peers via data channel.

        Args:
            message: The string message to send
            peer_id: If specified, send only to this peer. Otherwise broadcast to all.

        """
        if peer_id:
            if peer_id in self._data_channels:
                self._data_channels[peer_id].emit("send-string", message)
            else:
                self._logger.warning(f"No data channel for peer {peer_id}")
        else:
            # Broadcast to all connected peers
            for channel in self._data_channels.values():
                channel.emit("send-string", message)

    def _setup_data_channel(self, peer_id: str, webrtcbin: Gst.Element) -> None:
        self._logger.debug(f"Setting up data channel for peer {peer_id}")

        # Create data channel options
        options = Gst.Structure.from_string("options,ordered=true")[0]

        # Create the data channel
        channel = webrtcbin.emit("create-data-channel", "data", options)
        if channel:
            self._logger.debug(f"Data channel created for peer {peer_id}")
            self._data_channels[peer_id] = channel

            # Connect to data channel signals
            channel.connect("on-open", self._on_data_channel_open, peer_id)
            channel.connect("on-close", self._on_data_channel_close, peer_id)
            channel.connect("on-message-string", self._on_data_channel_message, peer_id)
            channel.connect("on-error", self._on_data_channel_error, peer_id)
        else:
            self._logger.error(f"Failed to create data channel for peer {peer_id}")

    def _on_data_channel_open(self, channel: Gst.Element, peer_id: str) -> None:
        self._logger.info(f"Data channel opened for peer {peer_id}")
        if peer_id in self._incoming_audio:
            self._notify_incoming_audio_ready(peer_id)

    def _on_data_channel_close(self, channel: Gst.Element, peer_id: str) -> None:
        self._logger.info(f"Data channel closed for peer {peer_id}")
        if self._data_channels.get(peer_id) == channel:
            del self._data_channels[peer_id]

    def _on_data_channel_message(
        self, channel: Gst.Element, message: str, peer_id: str
    ) -> None:
        self._logger.debug(f"Data channel message from peer {peer_id}: {message}")
        if self._on_data_message:
            self._on_data_message(peer_id, message)

    def _on_data_channel_error(
        self, channel: Gst.Element, error: str, peer_id: str
    ) -> None:
        self._logger.error(f"Data channel error for peer {peer_id}: {error}")


if __name__ == "__main__":
    import time

    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    server = GstMediaServer(log_level="DEBUG")
    server.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("User interrupted")
    finally:
        server.stop()
        server.close()
