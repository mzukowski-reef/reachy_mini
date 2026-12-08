"""Set the Reachy camera's exposure priority and focus over USB.

macOS gives a streaming application no camera controls: ``avfvideosrc`` has
none, and AVFoundation offers a UVC camera's exposure and focus to nobody. The
camera itself takes them as USB Video Class requests on its control interface,
which the default control pipe carries without the interface being claimed, so
they can be sent while the system's own driver streams.

Linux does not allow this while its ``uvcvideo`` driver holds the interface (it
has V4L2 controls for the purpose) and Windows hands the device to no one but
its own driver (``camera_controls_windows``).
"""

from __future__ import annotations

import array
import struct

import usb.core
import usb.util
from libusb_package import get_libusb1_backend

_CLASS_VIDEO = 0x0E
_SUBCLASS_VIDEO_CONTROL = 0x01
_CS_INTERFACE = 0x24
_VC_INPUT_TERMINAL = 0x02
_ITT_CAMERA = 0x0201
_SET_CUR = 0x01
_GET_CUR = 0x81
# Camera terminal control selectors (UVC 1.5, table A-12) and their lengths.
_CT_AE_PRIORITY = (0x03, "B")
_CT_FOCUS_ABSOLUTE = (0x06, "<H")
_CT_FOCUS_AUTO = (0x08, "B")
# The camera answers nothing while it takes a new value in (a read right after
# a write that changed something took over a second); Linux's uvcvideo driver
# waits as long as this.
_TIMEOUT_MS = 5000


def camera_terminal(descriptors: bytes) -> int:
    """Find the camera terminal's id in a control interface's class descriptors."""
    at = 0
    while at + 2 < len(descriptors):
        length = descriptors[at]
        if length < 3:
            break
        entry = descriptors[at : at + length]
        if (
            len(entry) >= 6
            and entry[1] == _CS_INTERFACE
            and entry[2] == _VC_INPUT_TERMINAL
            and struct.unpack_from("<H", entry, 4)[0] == _ITT_CAMERA
        ):
            return int(entry[3])
        at += length
    raise RuntimeError("The camera's control interface describes no camera terminal")


class UvcCamera:
    """The camera terminal of one USB camera."""

    def __init__(self, vid: int, pid: int) -> None:
        """Find the camera and the terminal its controls belong to."""
        device = usb.core.find(
            idVendor=vid, idProduct=pid, backend=get_libusb1_backend()
        )
        if device is None:
            raise RuntimeError(f"No USB camera {vid:04x}:{pid:04x} is connected")
        self._device = device
        for interface in device.get_active_configuration():
            if (
                interface.bInterfaceClass == _CLASS_VIDEO
                and interface.bInterfaceSubClass == _SUBCLASS_VIDEO_CONTROL
            ):
                self._interface = int(interface.bInterfaceNumber)
                self._terminal = camera_terminal(bytes(interface.extra_descriptors))
                return
        raise RuntimeError(f"USB device {vid:04x}:{pid:04x} has no video control")

    def _transfer(
        self, direction: int, request: int, selector: int, data: bytes | int
    ) -> bytes:
        """Send one class request to the camera terminal.

        Through the USB backend itself: pyusb's own ``ctrl_transfer`` claims
        the interface a request names first, and the system's camera driver
        holds this one.
        """
        context = self._device._ctx
        context.managed_open()
        buffer = (
            array.array("B", bytes(data))
            if isinstance(data, bytes)
            else usb.util.create_buffer(data)
        )
        count = context.backend.ctrl_transfer(
            context.handle,
            direction | usb.util.CTRL_TYPE_CLASS | usb.util.CTRL_RECIPIENT_INTERFACE,
            request,
            selector << 8,
            (self._terminal << 8) | self._interface,
            buffer,
            _TIMEOUT_MS,
        )
        return bytes(buffer[:count])

    def _get(self, control: tuple[int, str]) -> int:
        selector, layout = control
        data = self._transfer(
            usb.util.CTRL_IN, _GET_CUR, selector, struct.calcsize(layout)
        )
        return int(struct.unpack(layout, data)[0])

    def _set(self, control: tuple[int, str], value: int) -> None:
        selector, layout = control
        self._transfer(
            usb.util.CTRL_OUT, _SET_CUR, selector, struct.pack(layout, value)
        )

    def set_auto_exposure_priority(self, enabled: bool) -> int:
        """Allow (or forbid) automatic exposure to lower the frame rate."""
        self._set(_CT_AE_PRIORITY, int(enabled))
        return self._get(_CT_AE_PRIORITY)

    def hold_focus(self, position: int | None) -> None:
        """Stop the lens: at `position`, or where it stands."""
        self._set(_CT_FOCUS_AUTO, 0)
        if position is not None:
            self._set(_CT_FOCUS_ABSOLUTE, position)

    def release_focus(self) -> None:
        """Let the camera focus by itself again."""
        self._set(_CT_FOCUS_AUTO, 1)

    def close(self) -> None:
        """Give the USB device back."""
        usb.util.dispose_resources(self._device)
