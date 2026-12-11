"""Shared GStreamer helpers used by camera and audio backends."""

import logging
from typing import Optional

try:
    import gi
except ImportError as e:
    raise ImportError(
        "The 'gi' module is required but could not be imported. "
        "Please check the gstreamer installation."
    ) from e

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
gi.require_version("GstPbutils", "1.0")
gi.require_version("GstVideo", "1.0")

from gi.repository import Gst, GstApp, GstPbutils, GstVideo  # noqa: E402

from reachy_mini.media.raw_frames import (  # noqa: E402
    RAW_FORMATS,
    RawFrame,
    pack_planes,
)


def handle_default_bus_message(
    logger: logging.Logger,
    msg: Gst.Message,
    pipeline: Gst.Pipeline,
) -> bool:
    """Handle GStreamer bus messages with sensible defaults.

    - ``EOS``: log a warning and keep the watch alive.
    - ``ERROR``: log the parsed error and keep the watch alive.
    - ``WARNING``: log the parsed warning and keep the watch alive.
    - ``LATENCY``: call ``pipeline.recalculate_latency()`` and return
      True.
    - Anything else: return True (keep the watch alive).

    Callers can wrap this in their own handler to inject extra logic
    for a specific message type, then fall through to this helper for
    the common cases. The pipeline owner must stop the pipeline and remove
    its watch explicitly. Removing a watch on ERROR while other branches
    are still running leaves an unbounded queue of unhandled messages.
    """
    if msg.type == Gst.MessageType.EOS:
        logger.warning("End-of-stream")
    elif msg.type == Gst.MessageType.ERROR:
        err, debug = msg.parse_error()
        logger.error(f"Error: {err} {debug}")
    elif msg.type == Gst.MessageType.WARNING:
        err, debug = msg.parse_warning()
        logger.warning(f"Warning: {err} {debug}")
    elif msg.type == Gst.MessageType.LATENCY:
        pipeline.recalculate_latency()
        logger.debug("Recalculate latency")
    return True


def get_sample(appsink: GstApp.AppSink, logger: logging.Logger) -> Optional[bytes]:
    """Pull a sample from a GStreamer AppSink with a 20 ms timeout.

    Args:
        appsink: The GStreamer AppSink element to pull from.
        logger: Logger for warnings.

    Returns:
        Raw bytes of the buffer, or ``None`` if no sample was available.

    """
    sample = appsink.try_pull_sample(20_000_000)
    if sample is None:
        return None
    data = None
    if isinstance(sample, Gst.Sample):
        buf = sample.get_buffer()
        if buf is None:
            logger.warning("Buffer is None")
        data = buf.extract_dup(0, buf.get_size())
    return data


def get_video_sample(
    appsink: GstApp.AppSink, logger: logging.Logger
) -> Optional[tuple[bytes, int, int]]:
    """Pull a BGR video sample together with its negotiated dimensions."""
    sample = appsink.try_pull_sample(20_000_000)
    if sample is None or not isinstance(sample, Gst.Sample):
        return None
    caps = sample.get_caps()
    buffer = sample.get_buffer()
    if caps is None or buffer is None:
        logger.warning("Video sample is missing caps or buffer")
        return None
    structure = caps.get_structure(0)
    width = int(structure.get_value("width"))
    height = int(structure.get_value("height"))
    data = buffer.extract_dup(0, buffer.get_size())
    expected_size = width * height * 3
    if len(data) != expected_size:
        logger.warning(
            "Unexpected BGR sample size: got %d bytes, expected %d for %dx%d",
            len(data),
            expected_size,
            width,
            height,
        )
        return None
    return data, width, height


def get_raw_video_frame(
    appsink: GstApp.AppSink, logger: logging.Logger
) -> Optional[RawFrame]:
    """Pull an I420, NV12 or BGR video sample as a tightly packed `RawFrame`.

    Row padding and plane offsets come from the buffer's video meta when it
    has one (a camera's buffers often do), else from the caps.
    """
    sample = appsink.try_pull_sample(20_000_000)
    if sample is None or not isinstance(sample, Gst.Sample):
        return None
    caps = sample.get_caps()
    buffer = sample.get_buffer()
    if caps is None or buffer is None:
        logger.warning("Video sample is missing caps or buffer")
        return None
    pixel_format = caps.get_structure(0).get_value("format")
    if pixel_format not in RAW_FORMATS:
        logger.warning("Unexpected video format %s", pixel_format)
        return None
    info = GstVideo.VideoInfo.new_from_caps(caps)
    meta = GstVideo.buffer_get_video_meta(buffer)
    layout = meta if meta is not None else info
    planes = {"BGR": 1, "NV12": 2, "I420": 3}[pixel_format]
    offsets = [int(layout.offset[plane]) for plane in range(planes)]
    strides = [int(layout.stride[plane]) for plane in range(planes)]
    width = int(info.width)
    height = int(info.height)
    data = buffer.extract_dup(0, buffer.get_size())
    try:
        return RawFrame(
            format=pixel_format,
            width=width,
            height=height,
            data=pack_planes(data, pixel_format, width, height, offsets, strides),
        )
    except ValueError as error:
        logger.warning("Unexpected video sample: %s", error)
        return None


def is_valid_audio_file(path: str) -> bool:
    """Return whether the file at *path* is a decodable audio file.

    Uses GStreamer's ``pbutils`` discoverer — the same machinery used to play
    sounds — so anything that passes here is guaranteed to be playable. The
    probe inspects the media's structure rather than trusting the extension,
    which rejects mislabelled or non-audio payloads.

    Fails closed: returns ``False`` if the probe errors out for any reason.

    Args:
        path: Filesystem path to the file to validate.

    Returns:
        ``True`` if the file is a decodable media file with at least one audio
        stream, ``False`` otherwise.

    """
    Gst.init([])  # idempotent
    try:
        discoverer = GstPbutils.Discoverer.new(5 * Gst.SECOND)
        info = discoverer.discover_uri(Gst.filename_to_uri(path))
    except Exception as e:
        logging.warning(f"Could not validate audio file {path}: {e}")
        return False

    return (
        info.get_result() == GstPbutils.DiscovererResult.OK
        and len(info.get_audio_streams()) > 0
    )


def audio_duration_seconds(path: str) -> float:
    """Return the media duration in seconds via GStreamer's discoverer.

    Works for any container the daemon can play (WAV, OGG, MP3, FLAC, ...).

    Args:
        path: Filesystem path to the media file.

    Returns:
        The duration in seconds.

    """
    Gst.init([])  # idempotent
    info = GstPbutils.Discoverer.new(5 * Gst.SECOND).discover_uri(
        Gst.filename_to_uri(path)
    )
    return float(info.get_duration()) / 1_000_000_000
