"""Motors router.

Provides endpoints to get and set the motor control mode.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from reachy_mini.io.protocol import (
    AntennaMotorGainsPair,
    HeadMotorGains,
    MotionProfile,
    MotorControlMode,
)

from ....daemon.backend.abstract import Backend
from ..dependencies import get_backend

router = APIRouter(
    prefix="/motors",
)


class MotorStatus(BaseModel):
    """Represents the status of the motors.

    Exposes
    - mode: The current motor control mode (enabled, disabled, gravity_compensation).
    """

    mode: MotorControlMode


@router.get("/status")
async def get_motor_status(backend: Backend = Depends(get_backend)) -> MotorStatus:
    """Get the current status of the motors."""
    return MotorStatus(mode=backend.get_motor_control_mode())


@router.post("/set_mode/{mode}")
async def set_motor_mode(
    mode: MotorControlMode,
    backend: Backend = Depends(get_backend),
) -> dict[str, str]:
    """Set the motor control mode."""
    backend.set_motor_control_mode(mode)

    return {"status": f"motors changed to {mode} mode"}


@router.post("/antenna-gains")
async def set_antenna_motor_gains(
    gains: AntennaMotorGainsPair,
    backend: Backend = Depends(get_backend),
) -> AntennaMotorGainsPair:
    """Set independent antenna PID/feedforward gains and verify readback."""
    backend.set_antenna_motor_gains(gains.right, gains.left)
    return gains


HeadGainSeconds = Annotated[float, Query(ge=0.0, le=5.0)]


@router.post("/head-gains")
def set_head_motor_gains(
    gains: HeadMotorGains,
    seconds: HeadGainSeconds = 0.0,
    backend: Backend = Depends(get_backend),
) -> HeadMotorGains:
    """Set the position gains of the six head motors and verify readback.

    Over `seconds` the gains go there in steps of even pull, so that a head standing
    short of its pose glides to it rather than jumps.
    """
    backend.set_head_motor_gains(gains, seconds)
    return gains


@router.delete("/head-gains")
def reset_head_motor_gains(
    seconds: HeadGainSeconds = 0.0,
    backend: Backend = Depends(get_backend),
) -> dict[str, str]:
    """Bring the configured position gains of the six head motors back."""
    try:
        backend.reset_head_motor_gains(seconds)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "head motor gains are the configured ones"}


@router.post("/head-profile")
def set_head_motion_profile(
    profile: MotionProfile,
    backend: Backend = Depends(get_backend),
) -> MotionProfile:
    """Have the six head motors reach each new goal through `profile` and verify it.

    The daemon sends the head a goal each control tick, now and then late; stiff
    motors take each at once, which shows as a stutter. A time profile a little
    longer than the longest gap between goals carries the head through them at
    an even pace.
    """
    try:
        backend.set_head_motion_profile(profile)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return profile


@router.delete("/head-profile")
def reset_head_motion_profile(
    backend: Backend = Depends(get_backend),
) -> dict[str, str]:
    """Have the six head motors take each new goal at once again."""
    backend.reset_head_motion_profile()
    return {"status": "head motors take each goal at once"}
