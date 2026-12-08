"""Set the Reachy camera's exposure priority and focus on Linux.

The ``uvcvideo`` driver offers a USB camera's controls on its V4L2 device, to
any process that opens it, also while another one streams from it.
"""

from __future__ import annotations

import fcntl
import os
import struct

# linux/videodev2.h: struct v4l2_control {__u32 id; __s32 value;}.
_VIDIOC_G_CTRL = 0xC008561B
_VIDIOC_S_CTRL = 0xC008561C
_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903
_CID_FOCUS_ABSOLUTE = 0x009A090A
_CID_FOCUS_AUTO = 0x009A090C


class V4l2CameraControls:
    """The controls of the camera at one V4L2 device path."""

    def __init__(self, device_path: str) -> None:
        """Open a control-only handle to the camera."""
        self._descriptor = os.open(device_path, os.O_RDWR | os.O_NONBLOCK)

    def _control(self, request: int, control_id: int, value: int = 0) -> int:
        control = bytearray(struct.pack("Ii", control_id, value))
        fcntl.ioctl(self._descriptor, request, control)
        return int(struct.unpack("Ii", control)[1])

    def set_auto_exposure_priority(self, enabled: bool) -> int:
        """Allow (or forbid) automatic exposure to lower the frame rate."""
        self._control(_VIDIOC_S_CTRL, _CID_EXPOSURE_AUTO_PRIORITY, int(enabled))
        return self._control(_VIDIOC_G_CTRL, _CID_EXPOSURE_AUTO_PRIORITY)

    def hold_focus(self, position: int | None) -> None:
        """Stop the lens: at `position`, or where it stands.

        Nothing is read back: the camera takes a second to answer after a
        write that changed something.
        """
        self._control(_VIDIOC_S_CTRL, _CID_FOCUS_AUTO, 0)
        if position is not None:
            self._control(_VIDIOC_S_CTRL, _CID_FOCUS_ABSOLUTE, position)

    def release_focus(self) -> None:
        """Let the camera focus by itself again."""
        self._control(_VIDIOC_S_CTRL, _CID_FOCUS_AUTO, 1)

    def close(self) -> None:
        """Close the control handle."""
        os.close(self._descriptor)
