"""The camera controls the daemon sets beside the stream.

GStreamer's camera sources carry none of a USB camera's own controls on Windows
and macOS, and the Reachy camera needs two of them set:

- its auto-exposure priority: automatic exposure may then lower the frame rate
  to expose longer, without which a dim room comes out dark;
- its focus, held still on request: the camera focuses by itself all the time,
  and a lens that moves changes the picture's magnification by about a percent,
  which spoils anything measured between two frames.

Each system reaches the camera its own way, through a second, control-only
handle beside the stream: V4L2 on Linux, DirectShow's ``IKsControl`` on Windows,
USB Video Class requests over USB on macOS. The Raspberry Pi's CSI camera
(``libcamerasrc``) is not a USB camera and is not handled here: libcamera leaves
its lens where it stands unless asked to focus.
"""

from __future__ import annotations

import importlib
import platform
from typing import Protocol

from reachy_mini.media.camera_constants import CameraSpecs


class CameraControls(Protocol):
    """A control-only handle to one camera."""

    def set_auto_exposure_priority(self, enabled: bool) -> int:
        """Allow (or forbid) automatic exposure to lower the frame rate.

        Returns the value the camera reports after the write.
        """
        ...

    def hold_focus(self, position: int | None) -> None:
        """Stop the lens: at `position`, or where it stands."""
        ...

    def release_focus(self) -> None:
        """Let the camera focus by itself again."""
        ...

    def close(self) -> None:
        """Give the handle back."""
        ...


def open_camera_controls(camera: str, specs: CameraSpecs) -> CameraControls:
    """Open the controls of the camera the media server streams from.

    Args:
        camera: What the media server opens the camera by: a V4L2 device path
            on Linux, a device name on Windows (on macOS the camera is found
            by `specs`).
        specs: The camera's model, which names its USB ids.

    Raises:
        RuntimeError: The camera has no such controls here.

    """
    system = platform.system()
    # Each module imports what only its own system has.
    if system == "Linux":
        if not camera.startswith("/dev/"):
            raise RuntimeError(f"Camera {camera!r} is not a USB camera")
        module = importlib.import_module("reachy_mini.media.camera_controls_v4l2")
        controls: CameraControls = module.V4l2CameraControls(camera)
    elif system == "Windows":
        module = importlib.import_module("reachy_mini.media.camera_controls_windows")
        controls = module.WindowsCameraControls(camera)
    elif system == "Darwin":
        module = importlib.import_module("reachy_mini.media.camera_controls_uvc")
        controls = module.UvcCamera(specs.vid, specs.pid)
    else:
        raise RuntimeError(f"No camera controls on {system}")
    return controls
