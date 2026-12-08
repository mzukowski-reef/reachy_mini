"""Tests for the camera controls the daemon sets beside the stream.

Each system's module talks to the camera its own way; these tests replace the
system underneath so they run on any platform.
"""

from __future__ import annotations

import ctypes
import importlib
import logging
import struct
import sys
import types
from typing import Any, cast
from unittest import mock

import pytest
from fastapi import HTTPException

from reachy_mini.daemon.app.routers import camera as camera_router
from reachy_mini.media import camera_controls, camera_controls_uvc
from reachy_mini.media.camera_constants import (
    ReachyMiniLiteCamSpecs,
    ReachyMiniWirelessCamSpecs,
)
from reachy_mini.media.media_server import GstMediaServer

# The control interface's class descriptors of a Reachy Mini Lite camera.
LITE_CONTROL_DESCRIPTORS = bytes.fromhex(
    "0d240100016d00006cdc0201011224020101020000000000000000"
    "03ae0a020b240502010040027f17001d240603c385b80fc268474590f78f47579d95fc"
    "050102041f000000001d240604820661637050ab49b8ccb3855e8d221d19010304ffff"
    "770700092403050101000400"
)


def test_the_camera_terminal_is_found_in_the_lites_descriptors() -> None:
    """Its controls are addressed to the terminal, not to the interface."""
    assert camera_controls_uvc.camera_terminal(LITE_CONTROL_DESCRIPTORS) == 1
    with pytest.raises(RuntimeError, match="no camera terminal"):
        # The same without the input terminal (18 bytes after the header).
        camera_controls_uvc.camera_terminal(
            LITE_CONTROL_DESCRIPTORS[:13] + LITE_CONTROL_DESCRIPTORS[31:]
        )


def _usb_camera(answers: dict[int, bytes]) -> tuple[Any, list[tuple[Any, ...]]]:
    """Make a USB device that records its control transfers.

    `answers` gives what it reads back, by control selector.
    """
    sent: list[tuple[Any, ...]] = []

    def transfer(
        _handle: object,
        request_type: int,
        request: int,
        value: int,
        index: int,
        buffer: Any,
        timeout: int,
    ) -> int:
        del timeout
        if request_type & 0x80:
            answer = answers[value >> 8]
            buffer[: len(answer)] = type(buffer)("B", answer)
            sent.append((request_type, request, value, index, len(buffer)))
            return len(answer)
        sent.append((request_type, request, value, index, bytes(buffer)))
        return len(buffer)

    control = types.SimpleNamespace(
        bInterfaceClass=0x0E,
        bInterfaceSubClass=0x01,
        bInterfaceNumber=0,
        extra_descriptors=list(LITE_CONTROL_DESCRIPTORS),
    )
    streaming = types.SimpleNamespace(bInterfaceClass=0x0E, bInterfaceSubClass=0x02)
    device = mock.Mock()
    device.get_active_configuration.return_value = [streaming, control]
    device._ctx.backend.ctrl_transfer.side_effect = transfer
    return device, sent


def test_usb_requests_go_to_the_camera_terminal_without_claiming_it() -> None:
    """Only the control pipe is used: macOS's own driver holds the interface."""
    device, sent = _usb_camera({0x03: b"\x01"})
    with (
        mock.patch.object(camera_controls_uvc.usb.core, "find", return_value=device),
        mock.patch.object(camera_controls_uvc, "get_libusb1_backend"),
    ):
        camera = camera_controls_uvc.UvcCamera(0x38FB, 0x1002)
        assert camera.set_auto_exposure_priority(True) == 1
        camera.hold_focus(470)
        camera.hold_focus(None)
        camera.release_focus()

    terminal_1_interface_0 = 0x0100
    assert sent == [
        (0x21, 0x01, 0x0300, terminal_1_interface_0, b"\x01"),  # priority on
        (0xA1, 0x81, 0x0300, terminal_1_interface_0, 1),  # ... read back
        (0x21, 0x01, 0x0800, terminal_1_interface_0, b"\x00"),  # autofocus off
        (0x21, 0x01, 0x0600, terminal_1_interface_0, struct.pack("<H", 470)),
        (0x21, 0x01, 0x0800, terminal_1_interface_0, b"\x00"),  # where it stands
        (0x21, 0x01, 0x0800, terminal_1_interface_0, b"\x01"),  # autofocus on
    ]
    device.ctrl_transfer.assert_not_called()  # pyusb's own would claim it
    device._ctx.managed_open.assert_called()


def test_a_missing_usb_camera_is_said() -> None:
    """The camera is found by the ids of its model."""
    with (
        mock.patch.object(camera_controls_uvc.usb.core, "find", return_value=None),
        mock.patch.object(camera_controls_uvc, "get_libusb1_backend"),
        pytest.raises(RuntimeError, match="38fb:1002"),
    ):
        camera_controls_uvc.UvcCamera(0x38FB, 0x1002)


def test_v4l2_writes_the_cameras_controls() -> None:
    """Autofocus goes off before the position: it refuses one while it focuses."""
    from reachy_mini.media import camera_controls_v4l2

    written: list[tuple[int, int]] = []

    def ioctl(_descriptor: int, request: int, control: bytearray) -> int:
        control_id, value = struct.unpack("Ii", control)
        if request == camera_controls_v4l2._VIDIOC_S_CTRL:
            written.append((control_id, value))
        return 0

    with (
        mock.patch.object(camera_controls_v4l2.os, "open", return_value=7) as opened,
        mock.patch.object(camera_controls_v4l2.os, "close") as closed,
        mock.patch.object(camera_controls_v4l2.fcntl, "ioctl", side_effect=ioctl),
    ):
        controls = camera_controls_v4l2.V4l2CameraControls("/dev/video4")
        controls.set_auto_exposure_priority(True)
        controls.hold_focus(470)
        controls.hold_focus(None)
        controls.release_focus()
        controls.close()

    assert opened.call_args.args[0] == "/dev/video4"
    closed.assert_called_once_with(7)
    assert written == [
        (0x009A0903, 1),  # exposure_dynamic_framerate
        (0x009A090C, 0),  # focus_automatic_continuous
        (0x009A090A, 470),  # focus_absolute
        (0x009A090C, 0),
        (0x009A090C, 1),
    ]


def _windows_controls() -> Any:
    windll = mock.MagicMock()
    windll.ole32.CLSIDFromString.return_value = 0
    name = "reachy_mini.media.camera_controls_windows"
    with (
        mock.patch.object(sys, "platform", "win32"),
        mock.patch.object(ctypes, "windll", windll, create=True),
        mock.patch.object(ctypes, "c_long", ctypes.c_int32),
        mock.patch.object(ctypes, "c_ulong", ctypes.c_uint32),
        mock.patch.dict(sys.modules),
    ):
        sys.modules.pop(name, None)
        return importlib.import_module(name)


def test_windows_holds_the_focus_with_a_position_and_releases_it_to_automatic() -> None:
    """Windows turns automatic focus off only together with a position."""
    controls = _windows_controls()
    requests: list[tuple[int, int, int, int]] = []

    def control(
        _ks: object, property_id: int, flags: int, value: int = 0, mode: int = 0x2
    ) -> int:
        requests.append((property_id, flags, value, mode))
        return 455  # what the camera reports

    focus, get, set_, manual, automatic = 6, 0x1, 0x2, 0x2, 0x1
    with (
        mock.patch.object(
            controls, "_with_camera", side_effect=lambda _name, action: action("ks")
        ),
        mock.patch.object(controls, "_camera_control", side_effect=control),
    ):
        camera = controls.WindowsCameraControls("Reachy Mini Camera")
        camera.hold_focus(470)
        assert requests == [(focus, set_, 470, manual)]
        requests.clear()
        camera.hold_focus(None)
        assert requests == [(focus, get, 0, manual), (focus, set_, 455, manual)]
        requests.clear()
        camera.release_focus()
        assert requests == [(focus, get, 0, manual), (focus, set_, 455, automatic)]


@pytest.mark.parametrize(
    ("system", "camera", "module", "opened_with"),
    [
        ("Linux", "/dev/video4", "camera_controls_v4l2", ("/dev/video4",)),
        ("Windows", "Reachy Mini Camera", "camera_controls_windows", None),
        ("Darwin", "0", "camera_controls_uvc", (0x38FB, 0x1002)),
    ],
)
def test_each_system_reaches_the_camera_its_own_way(
    system: str, camera: str, module: str, opened_with: tuple[Any, ...] | None
) -> None:
    """V4L2 by the device, DirectShow by the name, USB by the model's ids."""
    fake = mock.Mock()
    with (
        mock.patch.object(camera_controls.platform, "system", return_value=system),
        mock.patch.object(
            camera_controls.importlib, "import_module", return_value=fake
        ) as imported,
    ):
        camera_controls.open_camera_controls(camera, ReachyMiniLiteCamSpecs())

    imported.assert_called_once_with(f"reachy_mini.media.{module}")
    [opened] = [name for name, _args, _kwargs in fake.mock_calls]
    assert opened in ("V4l2CameraControls", "WindowsCameraControls", "UvcCamera")
    assert fake.mock_calls[0].args == (opened_with or (camera,))


def test_a_camera_that_is_no_usb_camera_has_no_controls_on_linux() -> None:
    """The Raspberry Pi's CSI camera is opened by its sensor's name."""
    with (
        mock.patch.object(camera_controls.platform, "system", return_value="Linux"),
        pytest.raises(RuntimeError, match="not a USB camera"),
    ):
        camera_controls.open_camera_controls("imx708", ReachyMiniWirelessCamSpecs())


def _server(cam_path: str, specs: Any) -> GstMediaServer:
    server = cast(GstMediaServer, object.__new__(GstMediaServer))
    server._logger = logging.getLogger("test_camera_controls")
    server._cam_path = cam_path
    server.camera_specs = specs
    return server


def test_the_lites_lens_is_held_where_a_room_is_sharp_and_released() -> None:
    """The model names the position; the handle is closed either way."""
    server = _server("/dev/video4", ReachyMiniLiteCamSpecs())
    with mock.patch("reachy_mini.media.media_server.open_camera_controls") as opened:
        server.hold_camera_focus()
        server.release_camera_focus()

    assert opened.call_args_list == [mock.call("/dev/video4", server.camera_specs)] * 2
    controls = opened.return_value
    controls.hold_focus.assert_called_once_with(470)
    controls.release_focus.assert_called_once_with()
    assert controls.close.call_count == 2


@pytest.mark.parametrize("cam_path", ["imx708", "use_sim", "use_mockup_sim"])
def test_a_camera_whose_lens_nothing_moves_is_left_alone(cam_path: str) -> None:
    """A simulated camera has no lens; libcamera focuses only when asked to."""
    server = _server(cam_path, ReachyMiniWirelessCamSpecs())
    with mock.patch("reachy_mini.media.media_server.open_camera_controls") as opened:
        server.hold_camera_focus()
        server.release_camera_focus()
    opened.assert_not_called()
    assert ReachyMiniWirelessCamSpecs().focus_hold_position is None


def test_a_focus_that_cannot_be_reached_is_an_error_and_the_handle_is_closed() -> None:
    """A client that measures has to know the lens may move."""
    with pytest.raises(RuntimeError, match="No camera"):
        _server("", ReachyMiniLiteCamSpecs()).hold_camera_focus()
    server = _server("/dev/video4", ReachyMiniLiteCamSpecs())
    with mock.patch("reachy_mini.media.media_server.open_camera_controls") as opened:
        opened.return_value.hold_focus.side_effect = OSError("Input/output error")
        with pytest.raises(OSError):
            server.hold_camera_focus()
    opened.return_value.close.assert_called_once_with()


def test_the_api_holds_and_releases_the_focus_through_the_daemon() -> None:
    """What the daemon cannot do is a 409, with its reason."""
    daemon = mock.Mock()
    assert camera_router.hold_camera_focus(daemon) == {"status": "ok"}
    assert camera_router.release_camera_focus(daemon) == {"status": "ok"}
    daemon.hold_camera_focus.assert_called_once_with()
    daemon.release_camera_focus.assert_called_once_with()

    daemon.hold_camera_focus.side_effect = RuntimeError("The daemon has no camera")
    daemon.release_camera_focus.side_effect = OSError("Input/output error")
    for route in (camera_router.hold_camera_focus, camera_router.release_camera_focus):
        with pytest.raises(HTTPException) as refused:
            route(daemon)
        assert refused.value.status_code == 409
