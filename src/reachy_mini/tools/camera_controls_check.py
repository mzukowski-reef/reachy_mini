"""Check that this computer can set the Reachy camera's controls.

Does what the daemon does beside its stream, one step at a time, and says for
each whether the camera took it: enabling auto-exposure priority, holding the
focus, letting the camera focus again. It runs with the daemon stopped or
streaming.

Usage:
    python -m reachy_mini.tools.camera_controls_check
"""

from __future__ import annotations

import platform
import sys
import time
from collections.abc import Callable

import gi

from reachy_mini.media.camera_controls import open_camera_controls
from reachy_mini.media.device_detection import get_video_device

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402


def _step(name: str, action: Callable[[], object]) -> bool:
    started = time.monotonic()
    try:
        result = action()
    except Exception as exc:
        print(f"FAILED  {name}: {type(exc).__name__}: {exc}")
        return False
    took = time.monotonic() - started
    said = "" if result is None else f" -> {result}"
    print(f"ok      {name}{said} ({took:.2f} s)")
    return True


def main() -> int:
    """Run the steps; the exit status is 0 when the camera took all of them."""
    print(f"system: {platform.system()} {platform.release()}, {platform.machine()}")
    # The device monitor lists nothing before GStreamer is started.
    Gst.init([])
    camera, specs = get_video_device()
    if specs is None:
        print("FAILED  no Reachy camera found")
        return 1
    position = specs.focus_hold_position
    print(
        f"camera: {camera!r}, model {specs.name!r} "
        f"({specs.vid:04x}:{specs.pid:04x}), holds its focus at {position}"
    )
    try:
        controls = open_camera_controls(camera, specs)
    except Exception as exc:
        print(f"FAILED  opening the camera's controls: {type(exc).__name__}: {exc}")
        return 1
    try:
        results = [
            _step(
                "auto-exposure priority on (the camera reports)",
                lambda: controls.set_auto_exposure_priority(True),
            ),
            _step("hold the focus", lambda: controls.hold_focus(position)),
        ]
        # Long enough to see the picture stop refocusing in a viewer.
        time.sleep(3.0)
        results.append(_step("release the focus", controls.release_focus))
    finally:
        controls.close()
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
