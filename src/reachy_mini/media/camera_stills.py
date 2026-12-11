"""Stills and photos beside the camera stream.

The daemon streams small frames for perception. Beside the stream it keeps an
output closed until a client asks for one frame at the camera's capture size
(a still) or at the sensor's full resolution (a photo). Both show what the
stream shows.

- The wireless robot's image signal processor gives the stills from its
  second output, 1920x1080 I420. For a photo the sensor switches to its full
  resolution.
- A USB camera's own MJPEG frame is passed on as it is (Lite, Linux and
  Windows). For a photo the camera switches to a larger MJPEG mode. The Lite's
  frames decode on their own, Huffman tables included (OpenCV, 2026-12-10).

A photo cycles only the camera source through READY. The camera stays open,
which keeps its exposure: the first photo frame came 0.35 s after the switch
on the wireless robot and 0.49 s on the Lite. Audio, WebRTC and the local
stream keep running with unchanged caps; the stream misses about 0.35 s of
frames on the way and 0.2 s on the way back.
"""

import logging
import time
from dataclasses import dataclass
from threading import Lock
from typing import Any, Optional

import gi
import numpy as np

from reachy_mini.media.raw_frames import pack_planes

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
gi.require_version("GstVideo", "1.0")

from gi.repository import Gst, GstApp, GstVideo  # noqa: E402, F401

STILL_TIMEOUT_S = 2.0
PHOTO_TIMEOUT_S = 6.0
JPEG_QUALITY = 90
_PULL_SLICE_S = 0.25
_ENCODE_TIMEOUT_S = 10.0

# JPEG (JFIF) holds full-range BT.601; the camera gives limited range.
# (PyGObject names the member "16_235", not an identifier.)
_LIMITED_RANGE = getattr(GstVideo.VideoColorRange, "16_235")
_LUMA_TO_FULL = np.clip(np.round((np.arange(256) - 16) * 255 / 219), 0, 255).astype(
    np.uint8
)
_CHROMA_TO_FULL = np.clip(
    np.round((np.arange(256) - 128) * 255 / 224 + 128), 0, 255
).astype(np.uint8)


@dataclass(frozen=True)
class CameraMode:
    """What the camera source is set to for stills or for a photo.

    Attributes:
        size: Width and height of the frames on the still output.
        caps: Each capsfilter the mode sets, with its caps.
        sensor_config: libcamerasrc's ``sensor-config``; None for other
            sources.

    """

    size: tuple[int, int]
    caps: tuple[tuple[Any, Any], ...]
    sensor_config: Optional[str] = None


def build_still_branch(pipeline: Any, name: str) -> tuple[Any, Any, Any]:
    """Add the closed branch that holds the newest frame for a still.

    ``queue ! valve ! appsink``. The queue keeps one buffer and drops older
    ones, so a branch on a libcamerasrc pad never blocks the source's other
    pads, which share its streaming task. The valve turns buffers into gaps
    while it is closed, so the pipeline still reaches PLAYING. The appsink
    keeps only the newest frame.

    Args:
        pipeline: The ``Gst.Pipeline`` to add the branch to.
        name: Prefix of the branch's element names.

    Returns:
        The branch's queue (to link the branch to), valve and appsink.

    """
    queue = Gst.ElementFactory.make("queue", f"{name}_queue")
    valve = Gst.ElementFactory.make("valve", f"{name}_valve")
    sink = Gst.ElementFactory.make("appsink", f"{name}_sink")
    if queue is None or valve is None or sink is None:
        raise RuntimeError("Failed to create the still branch's elements")
    queue.set_property("leaky", 2)
    queue.set_property("max-size-buffers", 1)
    queue.set_property("max-size-bytes", 0)
    queue.set_property("max-size-time", 0)
    valve.set_property("drop", True)
    valve.set_property("drop-mode", 2)  # transform-to-gap
    sink.set_property("max-buffers", 1)
    sink.set_property("drop", True)
    sink.set_property("sync", False)
    sink.set_property("async", False)
    sink.set_property("enable-last-sample", False)
    for element in (queue, valve, sink):
        pipeline.add(element)
    if not queue.link(valve) or not valve.link(sink):
        raise RuntimeError("Failed to link the still branch")
    return queue, valve, sink


class StillOutput:
    """The closed output that gives the camera's stills and photos."""

    def __init__(
        self,
        *,
        pipeline: Any,
        source: Any,
        valve: Any,
        sink: Any,
        still: CameraMode,
        photo: Optional[CameraMode],
        photo_settle_s: float,
        logger: logging.Logger,
    ) -> None:
        """Wrap a still branch built with `build_still_branch`.

        Args:
            pipeline: The pipeline the branch is in.
            source: The camera source element, cycled through READY for a
                photo.
            valve: The branch's valve.
            sink: The branch's appsink.
            still: The camera's mode while it streams.
            photo: The camera's mode for a photo, or None when it takes none.
            photo_settle_s: How long after the first photo frame to wait for
                one whose exposure has settled.
            logger: Where to log.

        """
        self._pipeline = pipeline
        self._source = source
        self._valve = valve
        self._sink = sink
        self._still = still
        self._photo = photo
        self._photo_settle_s = photo_settle_s
        self._logger = logger
        self._lock = Lock()
        self._encoders: dict[tuple[int, int], _JpegEncoder] = {}

    @property
    def still_size(self) -> tuple[int, int]:
        """Width and height of a still."""
        return self._still.size

    @property
    def photo_size(self) -> Optional[tuple[int, int]]:
        """Width and height of a photo, or None when the camera takes none."""
        return None if self._photo is None else self._photo.size

    def capture_still(self) -> bytes:
        """Return a JPEG of the next frame, exposed after this call.

        Raises:
            RuntimeError: The camera is not running or no frame came in time.

        """
        with self._lock:
            asked = self._running_time()
            sample = self._take(asked, self._still.size, STILL_TIMEOUT_S, 0.0)
            return self._jpeg(sample)

    def capture_photo(self) -> bytes:
        """Switch the camera to its photo mode, take a frame and switch back.

        Raises:
            RuntimeError: The camera takes no photos, it is not running, it
                would not switch, or no frame came in time.

        """
        photo = self._photo
        if photo is None:
            raise RuntimeError("This camera takes no photos")
        with self._lock:
            asked = self._running_time()
            started = time.monotonic()
            self._switch(photo)
            try:
                sample = self._take(
                    asked, photo.size, PHOTO_TIMEOUT_S, self._photo_settle_s
                )
            finally:
                self._switch(self._still)
            self._logger.info(
                "Photo %dx%d taken in %.2f s",
                photo.size[0],
                photo.size[1],
                time.monotonic() - started,
            )
            return self._jpeg(sample)

    def close(self) -> None:
        """Release the JPEG encoders."""
        with self._lock:
            for encoder in self._encoders.values():
                encoder.close()
            self._encoders.clear()

    def _running_time(self) -> int:
        """Return the pipeline's running time now, in nanoseconds."""
        clock = self._pipeline.get_clock()
        if clock is None:
            raise RuntimeError("The camera is not running")
        return int(clock.get_time() - self._pipeline.get_base_time())

    def _take(
        self, asked: int, size: tuple[int, int], timeout_s: float, settle_s: float
    ) -> Any:
        """Open the valve for the first frame of ``size`` exposed after ``asked``.

        A frame from before the request (the queue's or the appsink's last
        one) or of the other mode's size (just after a switch) is skipped. A
        photo waits ``settle_s`` past the first frame of its size.
        """
        self._valve.set_property("drop", False)
        try:
            deadline = time.monotonic() + timeout_s
            first: Optional[int] = None
            while (remaining := deadline - time.monotonic()) > 0:
                sample = self._sink.try_pull_sample(
                    int(min(remaining, _PULL_SLICE_S) * Gst.SECOND)
                )
                if sample is None:
                    continue
                pts = sample.get_buffer().pts
                if pts == Gst.CLOCK_TIME_NONE or pts < asked:
                    continue
                if _sample_size(sample) != size:
                    continue
                if first is None:
                    first = pts
                if pts - first < settle_s * Gst.SECOND:
                    continue
                return sample
        finally:
            self._valve.set_property("drop", True)
        raise RuntimeError(
            f"No {size[0]}x{size[1]} camera frame came within {timeout_s:.1f} s"
        )

    def _switch(self, mode: CameraMode) -> None:
        """Set the camera source to ``mode`` through READY, keeping it open."""
        source = self._source
        if source.set_state(Gst.State.READY) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("The camera would not stop to switch its mode")
        if mode.sensor_config is not None:
            source.set_property(
                "sensor-config", Gst.Structure.new_from_string(mode.sensor_config)
            )
        for capsfilter, caps in mode.caps:
            capsfilter.set_property("caps", caps)
        if not source.sync_state_with_parent():
            raise RuntimeError("The camera would not start again after its switch")

    def _jpeg(self, sample: Any) -> bytes:
        """Return the sample as a JPEG: an MJPEG frame as it is, I420 encoded."""
        caps = sample.get_caps()
        buffer = sample.get_buffer()
        data = bytes(buffer.extract_dup(0, buffer.get_size()))
        if caps.get_structure(0).get_name() == "image/jpeg":
            return data
        info = GstVideo.VideoInfo.new_from_caps(caps)
        pixel_format = caps.get_structure(0).get_value("format")
        if pixel_format != "I420":
            raise RuntimeError(f"Cannot encode {pixel_format} stills")
        width, height = int(info.width), int(info.height)
        meta = GstVideo.buffer_get_video_meta(buffer)
        layout = meta if meta is not None else info
        planes = np.frombuffer(
            pack_planes(
                data,
                "I420",
                width,
                height,
                [int(layout.offset[plane]) for plane in range(3)],
                [int(layout.stride[plane]) for plane in range(3)],
            ),
            dtype=np.uint8,
        )
        if info.colorimetry.range == _LIMITED_RANGE:
            luma = width * height
            planes = np.concatenate(
                (_LUMA_TO_FULL[planes[:luma]], _CHROMA_TO_FULL[planes[luma:]])
            )
        encoder = self._encoders.get((width, height))
        if encoder is None:
            encoder = _JpegEncoder(width, height)
            self._encoders[(width, height)] = encoder
        return encoder.encode(planes.tobytes())


def _sample_size(sample: Any) -> tuple[int, int]:
    """Return the width and height of a sample's caps."""
    structure = sample.get_caps().get_structure(0)
    return int(structure.get_value("width")), int(structure.get_value("height"))


class _JpegEncoder:
    """``appsrc ! jpegenc ! appsink`` for full-range I420 frames of one size."""

    def __init__(self, width: int, height: int) -> None:
        self._pipeline = Gst.parse_launch(
            "appsrc name=frames format=time "
            f'caps="video/x-raw,format=I420,width={width},height={height},'
            'framerate=0/1,colorimetry=1:4:0:0" '
            f"! jpegenc quality={JPEG_QUALITY} "
            "! appsink name=jpegs sync=false max-buffers=1"
        )
        self._source = self._pipeline.get_by_name("frames")
        self._sink = self._pipeline.get_by_name("jpegs")
        if self._pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            raise RuntimeError("Could not start the JPEG encoder")

    def encode(self, planes: bytes) -> bytes:
        """Return the JPEG of one tightly packed full-range I420 frame."""
        self._source.emit("push-buffer", Gst.Buffer.new_wrapped(planes))
        sample = self._sink.try_pull_sample(int(_ENCODE_TIMEOUT_S * Gst.SECOND))
        if sample is None:
            raise RuntimeError("The JPEG encoder gave nothing")
        buffer = sample.get_buffer()
        return bytes(buffer.extract_dup(0, buffer.get_size()))

    def close(self) -> None:
        """Stop the encoder's pipeline."""
        self._pipeline.set_state(Gst.State.NULL)
