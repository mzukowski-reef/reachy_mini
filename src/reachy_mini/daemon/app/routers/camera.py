"""Camera-related API routes.

Exposes camera specifications detected by the daemon so that clients
(SDK, REST, web UIs) can use the correct intrinsic matrix, distortion
coefficients, and available resolutions without hardcoding them, lets a
client hold the camera's focus still while it measures something, and gives
stills and photos beside the stream.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

from reachy_mini.media.camera_constants import get_camera_specs_by_name

from ...daemon import Daemon
from ..dependencies import get_daemon

router = APIRouter(prefix="/camera")


class ResolutionInfo(BaseModel):
    """A single camera resolution entry."""

    name: str
    width: int
    height: int
    fps: int
    crop_factor: float


class FrameSize(BaseModel):
    """Width and height of a kind of frame the daemon gives."""

    width: int
    height: int


class SensorField(BaseModel):
    """The part of the sensor every frame shows, in the sensor's pixels."""

    x: int
    y: int
    width: int
    height: int
    sensor_width: int
    sensor_height: int


class CameraSpecsResponse(BaseModel):
    """Full camera specifications as detected by the daemon.

    ``stream``, ``still`` and ``photo`` are the frames the running daemon
    gives (null when it gives none or has no camera); they all show the same
    part of the sensor, ``sensor_field`` when the daemon chooses it (null
    when the resolutions' crop factors say it).
    """

    name: str
    available_resolutions: list[ResolutionInfo]
    default_resolution: ResolutionInfo
    K: list[list[float]]
    D: list[float]
    stream: Optional[FrameSize] = None
    still: Optional[FrameSize] = None
    photo: Optional[FrameSize] = None
    sensor_field: Optional[SensorField] = None


def _resolution_info(res) -> ResolutionInfo:  # type: ignore[no-untyped-def]
    """Convert a ``CameraResolution`` enum member to a ``ResolutionInfo``."""
    w, h, fps, crop = res.value
    return ResolutionInfo(
        name=res.name,
        width=w,
        height=h,
        fps=fps,
        crop_factor=crop,
    )


@router.get("/specs")
async def get_camera_specs(
    daemon: Daemon = Depends(get_daemon),
) -> CameraSpecsResponse:
    """Get the detected camera specifications.

    Returns the camera name, available resolutions, default resolution,
    intrinsic matrix (K) and distortion coefficients (D) for the camera
    that the daemon detected at startup.
    """
    specs = get_camera_specs_by_name(daemon.status().camera_specs_name)
    frames = daemon.camera_frames()
    field = None
    if specs.sensor_field is not None and specs.sensor_size is not None:
        x, y, width, height = specs.sensor_field
        field = SensorField(
            x=x,
            y=y,
            width=width,
            height=height,
            sensor_width=specs.sensor_size[0],
            sensor_height=specs.sensor_size[1],
        )
    return CameraSpecsResponse(
        name=specs.name,
        available_resolutions=[
            _resolution_info(r) for r in specs.available_resolutions
        ],
        default_resolution=_resolution_info(specs.default_resolution),
        K=specs.K.tolist(),
        D=specs.D.tolist(),
        stream=None if frames is None else _frame_size(frames.stream),
        still=None if frames is None else _frame_size(frames.still),
        photo=None if frames is None else _frame_size(frames.photo),
        sensor_field=field,
    )


def _frame_size(size: Optional[tuple[int, int]]) -> Optional[FrameSize]:
    """Return a frame size for the response, or None for no frame."""
    return None if size is None else FrameSize(width=size[0], height=size[1])


_JPEG_RESPONSE: dict[int | str, dict[str, object]] = {
    200: {"content": {"image/jpeg": {}}, "description": "The JPEG."},
    409: {"description": "No camera, or it gives no such frame."},
}


@router.get("/still", response_class=Response, responses=_JPEG_RESPONSE)
def get_camera_still(daemon: Daemon = Depends(get_daemon)) -> Response:
    """Get a JPEG of the camera's next frame, at its still size.

    The frame is exposed after the request came, so a client that waited for
    the robot to stand still gets a still picture. It shows what the stream
    shows, in more detail (1920x1080 on the Reachy Mini cameras).
    """
    try:
        jpeg = daemon.capture_still()
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(content=jpeg, media_type="image/jpeg")


@router.post("/photo", response_class=Response, responses=_JPEG_RESPONSE)
def take_camera_photo(daemon: Daemon = Depends(get_daemon)) -> Response:
    """Take a JPEG photo at the sensor's full resolution.

    The camera switches its mode for the photo and back without closing, so
    it keeps its exposure; the stream misses about half a second of frames
    and keeps its size and field.
    """
    try:
        jpeg = daemon.capture_photo()
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(content=jpeg, media_type="image/jpeg")


@router.post("/focus-hold")
def hold_camera_focus(daemon: Daemon = Depends(get_daemon)) -> dict[str, str]:
    """Stop the camera's lens until the hold is deleted.

    The Reachy USB camera focuses by itself all the time, and the picture's
    magnification follows its lens by about a percent: a client that compares
    two frames holds the focus for as long as it takes them. Answers 409 when
    the daemon has no camera or cannot reach its focus.
    """
    try:
        daemon.hold_camera_focus()
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "ok"}


@router.delete("/focus-hold")
def release_camera_focus(daemon: Daemon = Depends(get_daemon)) -> dict[str, str]:
    """Let the camera focus by itself again."""
    try:
        daemon.release_camera_focus()
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "ok"}
