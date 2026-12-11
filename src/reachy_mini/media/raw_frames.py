"""Camera frames as the daemon shares them, and their conversion to BGR.

The daemon's local camera stream carries NV12 on the wireless robot (the
smaller output of its image signal processor can only be YUV 4:2:0, and NV12
is the layout the IPC sink takes without a copy) and BGR on the other
platforms. A client that forwards frames takes them as they come
(`RawFrame`); one that wants BGR converts them here, with OpenCV when it is
installed (0.42 ms for 480x270 on the wireless robot's CM4) or with numpy
(13 ms).

YUV frames are BT.601 limited range, the colour space OpenCV's conversion
assumes.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

try:
    import cv2

    HAS_OPENCV = True
except ImportError:  # OpenCV is an optional extra of the SDK.
    HAS_OPENCV = False

RAW_FORMATS = ("I420", "NV12", "BGR")


@dataclass(frozen=True)
class RawFrame:
    """One camera frame with tightly packed rows and planes.

    Attributes:
        format: ``"I420"`` (a full-size Y plane, then quarter-size U and V
            planes), ``"NV12"`` (a full-size Y plane, then one half-height
            plane of interleaved U and V) or ``"BGR"`` (three bytes a pixel).
        width: Width in pixels.
        height: Height in pixels.
        data: The pixels, ``width * height * 3 // 2`` bytes for I420 and
            NV12, ``width * height * 3`` for BGR.

    """

    format: str
    width: int
    height: int
    data: bytes

    def __post_init__(self) -> None:
        """Check that the pixels fit the format and the size."""
        if self.format not in RAW_FORMATS:
            raise ValueError(f"Unsupported raw frame format: {self.format}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid raw frame size: {self.width}x{self.height}")
        if self.format != "BGR" and (self.width % 2 or self.height % 2):
            raise ValueError(
                f"{self.format} needs an even size, got {self.width}x{self.height}"
            )
        expected = raw_frame_bytes(self.format, self.width, self.height)
        if len(self.data) != expected:
            raise ValueError(
                f"A {self.format} frame of {self.width}x{self.height} has "
                f"{expected} bytes, got {len(self.data)}"
            )

    def to_bgr(self) -> npt.NDArray[np.uint8]:
        """Return the frame as a ``(height, width, 3)`` BGR array."""
        if self.format == "BGR":
            return np.frombuffer(self.data, dtype=np.uint8).reshape(
                (self.height, self.width, 3)
            )
        if self.format == "NV12":
            return nv12_to_bgr(self.data, self.width, self.height)
        return i420_to_bgr(self.data, self.width, self.height)


def raw_frame_bytes(pixel_format: str, width: int, height: int) -> int:
    """Return how many bytes a tightly packed frame of this format has."""
    if pixel_format in ("I420", "NV12"):
        return width * height * 3 // 2
    if pixel_format == "BGR":
        return width * height * 3
    raise ValueError(f"Unsupported raw frame format: {pixel_format}")


def i420_to_bgr(data: bytes, width: int, height: int) -> npt.NDArray[np.uint8]:
    """Convert a tightly packed BT.601 limited-range I420 frame to BGR."""
    planes = np.frombuffer(data, dtype=np.uint8)
    if HAS_OPENCV:
        converted = cv2.cvtColor(
            planes.reshape((height * 3 // 2, width)), cv2.COLOR_YUV2BGR_I420
        )
        return np.asarray(converted, dtype=np.uint8)
    size = width * height
    quarter = size // 4
    half = (height // 2, width // 2)
    return _yuv420_to_bgr_numpy(
        planes[:size].reshape((height, width)),
        planes[size : size + quarter].reshape(half),
        planes[size + quarter : size + 2 * quarter].reshape(half),
    )


def nv12_to_bgr(data: bytes, width: int, height: int) -> npt.NDArray[np.uint8]:
    """Convert a tightly packed BT.601 limited-range NV12 frame to BGR."""
    planes = np.frombuffer(data, dtype=np.uint8)
    if HAS_OPENCV:
        converted = cv2.cvtColor(
            planes.reshape((height * 3 // 2, width)), cv2.COLOR_YUV2BGR_NV12
        )
        return np.asarray(converted, dtype=np.uint8)
    size = width * height
    chroma = planes[size : size * 3 // 2].reshape((height // 2, width // 2, 2))
    return _yuv420_to_bgr_numpy(
        planes[:size].reshape((height, width)), chroma[..., 0], chroma[..., 1]
    )


def _yuv420_to_bgr_numpy(
    luma_plane: npt.NDArray[np.uint8],
    u_half: npt.NDArray[np.uint8],
    v_half: npt.NDArray[np.uint8],
) -> npt.NDArray[np.uint8]:
    """BT.601 limited range in integer arithmetic, as OpenCV converts it.

    Each 2x2 block of pixels shares one chroma sample: the chroma broadcasts
    over the blocks instead of being repeated to full size (15 -> 13 ms for
    480x270 on the CM4).
    """
    height, width = luma_plane.shape
    blocks = (height // 2, 2, width // 2, 2)
    luma = (298 * (luma_plane.astype(np.int32) - 16) + 128).reshape(blocks)
    u = (u_half.astype(np.int32) - 128)[:, None, :, None]
    v = (v_half.astype(np.int32) - 128)[:, None, :, None]
    bgr = np.empty((*blocks, 3), dtype=np.uint8)
    bgr[..., 0] = np.clip((luma + 516 * u) >> 8, 0, 255)
    bgr[..., 1] = np.clip((luma - (100 * u + 208 * v)) >> 8, 0, 255)
    bgr[..., 2] = np.clip((luma + 409 * v) >> 8, 0, 255)
    return bgr.reshape(height, width, 3)


def pack_planes(
    data: bytes,
    pixel_format: str,
    width: int,
    height: int,
    offsets: list[int],
    strides: list[int],
) -> bytes:
    """Return a frame's pixels without row padding, planes back to back.

    ``offsets`` and ``strides`` are those of the buffer's video meta or of the
    caps' video info: where each plane starts and how many bytes its rows
    take.
    """
    buffer = np.frombuffer(data, dtype=np.uint8)
    if pixel_format == "BGR":
        geometry = [(width * 3, height)]
    elif pixel_format == "NV12":
        geometry = [(width, height), (width, height // 2)]
    elif pixel_format == "I420":
        geometry = [
            (width, height),
            (width // 2, height // 2),
            (width // 2, height // 2),
        ]
    else:
        raise ValueError(f"Unsupported raw frame format: {pixel_format}")
    if all(
        stride == row and offset == expected
        for (row, rows), stride, offset, expected in zip(
            geometry, strides, offsets, _packed_offsets(geometry)
        )
    ):
        total = sum(row * rows for row, rows in geometry)
        return bytes(buffer[:total]) if len(buffer) > total else data
    parts = []
    for (row, rows), stride, offset in zip(geometry, strides, offsets):
        plane = buffer[offset : offset + stride * rows].reshape((rows, stride))
        parts.append(plane[:, :row].reshape(-1))
    return np.concatenate(parts).tobytes()


def _packed_offsets(geometry: list[tuple[int, int]]) -> list[int]:
    """Where each plane starts when the planes are tightly packed."""
    offsets = []
    position = 0
    for row, rows in geometry:
        offsets.append(position)
        position += row * rows
    return offsets
