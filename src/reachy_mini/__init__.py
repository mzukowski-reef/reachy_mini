"""Reachy Mini SDK."""

from importlib.metadata import version

from reachy_mini.apps.app import ReachyMiniApp
from reachy_mini.io.protocol import (
    AntennaMotionProfile,
    AntennaMotorGains,
    AntennaMotorGainsPair,
    HeadMotorGains,
    AntennaProfileType,
    MotionProfile,
    MotionProfileType,
)
from reachy_mini.reachy_mini import ReachyMini

__version__ = version("reachy_mini")

__all__ = [
    "AntennaMotionProfile",
    "AntennaMotorGains",
    "AntennaMotorGainsPair",
    "HeadMotorGains",
    "AntennaProfileType",
    "MotionProfile",
    "MotionProfileType",
    "ReachyMini",
    "ReachyMiniApp",
    "__version__",
]
