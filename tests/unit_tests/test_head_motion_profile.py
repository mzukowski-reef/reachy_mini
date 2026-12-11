"""Tests for the time profile the head motors reach their goals with."""

import struct
from unittest.mock import MagicMock, call, patch

import pytest

from reachy_mini import MotionProfile, ReachyMini
from reachy_mini.daemon.backend.robot.backend import RobotBackend

HEAD_IDS = {f"stewart_{index}": 10 + index for index in range(1, 7)}
DRIVE_MODE = 10
TORQUE_ENABLE = 64
PROFILE_ACCELERATION = 108
TIME_BASED = 0b100


def _client_only_mini() -> ReachyMini:
    mini = ReachyMini.__new__(ReachyMini)
    mini._daemon_http_url = "http://robot.test:8010"
    return mini


def _profile_registers(acceleration_ms: int, duration_ms: int) -> list[int]:
    return list(struct.pack("<II", acceleration_ms, duration_ms))


class _Motors:
    """The registers of the head motors that the profiles touch."""

    def __init__(self, drive_mode: int, torque: int) -> None:
        self.registers = {
            motor_id: {
                DRIVE_MODE: [drive_mode],
                TORQUE_ENABLE: [torque],
                PROFILE_ACCELERATION: _profile_registers(30, 60),
            }
            for motor_id in HEAD_IDS.values()
        }

    def read(self, motor_id: int, address: int, length: int) -> bytes:
        # The robot's motor controller gives the registers as bytes.
        value = self.registers[motor_id][address]
        assert len(value) == length
        return bytes(value)

    def write(self, motor_id: int, address: int, data: list[int]) -> None:
        self.registers[motor_id][address] = list(data)


def _backend(motors: _Motors | None = None) -> RobotBackend:
    backend = RobotBackend.__new__(RobotBackend)
    backend.c = MagicMock()
    backend.logger = MagicMock()
    backend.name2id = {"body_rotation": 10, **HEAD_IDS, "right_antenna": 17}
    backend._head_time_profiles = True
    if motors is not None:
        backend.c.async_read_raw_bytes.side_effect = motors.read
        backend.c.async_write_raw_bytes.side_effect = motors.write
    return backend


def test_backend_writes_both_registers_of_the_six_head_motors_and_reads_them_back() -> (
    None
):
    """One write per motor holds acceleration and duration, each read back."""
    motors = _Motors(drive_mode=TIME_BASED, torque=1)
    backend = _backend(motors)

    backend.set_head_motion_profile(
        MotionProfile.trapezoidal(duration=0.06, acceleration_duration=0.02)
    )

    assert backend.c.async_write_raw_bytes.call_args_list == [
        call(motor_id, PROFILE_ACCELERATION, _profile_registers(20, 60))
        for motor_id in HEAD_IDS.values()
    ]
    assert all(
        motors.registers[motor_id][PROFILE_ACCELERATION] == _profile_registers(20, 60)
        for motor_id in HEAD_IDS.values()
    )


def test_backend_rejects_a_readback_mismatch() -> None:
    """A motor that does not hold the profile fails the request."""
    backend = _backend()
    backend.c.async_read_raw_bytes.return_value = bytes(_profile_registers(0, 0))

    with pytest.raises(RuntimeError, match="readback mismatch"):
        backend.set_head_motion_profile(MotionProfile.rectangular(duration=0.04))


def test_backend_refuses_profiles_the_motors_would_count_in_speed() -> None:
    """Without the time-based Drive Mode bit, 40 would be a speed, not 40 ms."""
    backend = _backend(_Motors(drive_mode=0, torque=1))
    backend._head_time_profiles = False

    with pytest.raises(RuntimeError, match="count their profiles in speed"):
        backend.set_head_motion_profile(MotionProfile.rectangular(duration=0.04))
    backend.c.async_write_raw_bytes.assert_not_called()


def test_reset_brings_the_step_back() -> None:
    """A step (both registers zero) takes each goal at once."""
    motors = _Motors(drive_mode=TIME_BASED, torque=1)

    _backend(motors).reset_head_motion_profile()

    assert all(
        motors.registers[motor_id][PROFILE_ACCELERATION] == _profile_registers(0, 0)
        for motor_id in HEAD_IDS.values()
    )


def test_a_start_with_the_motors_off_counts_their_profiles_in_time() -> None:
    """The Drive Mode bit is set beside the motor's other bits, at a step."""
    motors = _Motors(drive_mode=0b1001, torque=0)

    assert _backend(motors)._configure_head_time_profiles()

    for motor_id in HEAD_IDS.values():
        assert motors.registers[motor_id][DRIVE_MODE] == [0b1101]
        assert motors.registers[motor_id][PROFILE_ACCELERATION] == _profile_registers(
            0, 0
        )


def test_a_start_with_the_head_standing_leaves_its_drive_mode_alone() -> None:
    """Writing the Drive Mode needs the torque off: the head would drop."""
    motors = _Motors(drive_mode=0, torque=1)
    backend = _backend(motors)

    assert not backend._configure_head_time_profiles()

    for motor_id in HEAD_IDS.values():
        assert motors.registers[motor_id][DRIVE_MODE] == [0]
        assert motors.registers[motor_id][PROFILE_ACCELERATION] == _profile_registers(
            0, 0
        )
    backend.logger.warning.assert_called_once()


def test_a_start_on_motors_already_counting_in_time_only_resets_the_profile() -> None:
    """The bit outlives the daemon; a previous daemon's profile does not."""
    motors = _Motors(drive_mode=TIME_BASED, torque=1)
    backend = _backend(motors)

    assert backend._configure_head_time_profiles()

    written = {c.args[1] for c in backend.c.async_write_raw_bytes.call_args_list}
    assert written == {PROFILE_ACCELERATION}


def test_a_failed_configuration_leaves_the_daemon_running() -> None:
    """The head's profile is optional: a motor that refuses it is only logged."""
    motors = _Motors(drive_mode=0, torque=0)
    backend = _backend(motors)
    stuck = HEAD_IDS["stewart_3"]

    def refuse_drive_mode(motor_id: int, address: int, data: list[int]) -> None:
        if not (motor_id == stuck and address == DRIVE_MODE):
            motors.write(motor_id, address, data)

    backend.c.async_write_raw_bytes.side_effect = refuse_drive_mode

    assert not backend._configure_head_time_profiles()
    backend.logger.error.assert_called_once()


def test_public_api_posts_the_validated_profile() -> None:
    """The client posts the profile and returns the daemon's verified copy."""
    mini = _client_only_mini()
    expected = MotionProfile.rectangular(duration=0.04)
    response = MagicMock()
    response.json.return_value = expected.model_dump(mode="json")

    with patch("reachy_mini.reachy_mini.requests.post", return_value=response) as post:
        observed = mini.set_head_motion_profile(
            {"profile_type": "rectangular", "duration": 0.04}
        )

    assert observed == expected
    post.assert_called_once_with(
        "http://robot.test:8010/api/motors/head-profile",
        json={
            "profile_type": "rectangular",
            "duration": 0.04,
            "acceleration_duration": None,
        },
        timeout=5.0,
    )
    response.raise_for_status.assert_called_once_with()


def test_public_api_resets_with_a_delete() -> None:
    """The reset is a DELETE of the same resource."""
    mini = _client_only_mini()
    response = MagicMock()

    with patch(
        "reachy_mini.reachy_mini.requests.delete", return_value=response
    ) as delete:
        mini.reset_head_motion_profile()

    delete.assert_called_once_with(
        "http://robot.test:8010/api/motors/head-profile", timeout=5.0
    )
    response.raise_for_status.assert_called_once_with()
