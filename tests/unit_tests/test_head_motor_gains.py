"""Tests for the public head motor-gain API."""

import struct
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

from reachy_mini import HeadMotorGains, ReachyMini
from reachy_mini.daemon.backend.robot.backend import RobotBackend

HEAD_IDS = {f"stewart_{index}": 10 + index for index in range(1, 7)}


def _client_only_mini() -> ReachyMini:
    mini = ReachyMini.__new__(ReachyMini)
    mini._daemon_http_url = "http://robot.test:8010"
    return mini


def _gain_registers(gains: HeadMotorGains) -> list[int]:
    return list(struct.pack("<HHH", gains.d, gains.i, gains.p))


def _backend() -> RobotBackend:
    backend = RobotBackend.__new__(RobotBackend)
    backend.c = MagicMock()
    backend.logger = MagicMock()
    backend.name2id = {"body_rotation": 10, **HEAD_IDS, "right_antenna": 17}
    backend._hardware_config_filepath = None
    return backend


def test_public_api_posts_validated_gains() -> None:
    """The public API posts the gains and returns the validated readback."""
    mini = _client_only_mini()
    expected = HeadMotorGains(p=300, i=400)
    response = MagicMock()
    response.json.return_value = expected.model_dump()

    with patch("reachy_mini.reachy_mini.requests.post", return_value=response) as post:
        observed = mini.set_head_motor_gains({"p": 300, "i": 400, "d": 0})

    assert observed == expected
    post.assert_called_once_with(
        "http://robot.test:8010/api/motors/head-gains",
        params={"seconds": 0.0},
        json=expected.model_dump(),
        timeout=5.0,
    )
    response.raise_for_status.assert_called_once_with()


def test_real_backend_writes_and_verifies_the_six_head_motors() -> None:
    """The robot backend writes the head motors only and reads each back."""
    backend = _backend()
    gains = HeadMotorGains(p=300, i=400, d=20)
    backend.c.async_read_raw_bytes.return_value = _gain_registers(gains)

    backend.set_head_motor_gains(gains)

    ids = list(HEAD_IDS.values())
    assert backend.c.async_write_pid_gains.call_args_list == [
        call(motor_id, 300, 400, 20) for motor_id in ids
    ]
    assert backend.c.async_read_raw_bytes.call_args_list == [
        call(motor_id, 80, 6) for motor_id in ids
    ]


def test_real_backend_rejects_readback_mismatch() -> None:
    """A hardware readback mismatch fails the operation."""
    backend = _backend()
    backend.c.async_read_raw_bytes.return_value = _gain_registers(HeadMotorGains(p=300))

    with pytest.raises(RuntimeError, match="readback mismatch"):
        backend.set_head_motor_gains(HeadMotorGains(p=300, i=400))


def test_public_api_asks_for_the_configured_gains() -> None:
    """The reset is a DELETE of the same resource."""
    mini = _client_only_mini()
    response = MagicMock()

    with patch(
        "reachy_mini.reachy_mini.requests.delete", return_value=response
    ) as delete:
        mini.reset_head_motor_gains(seconds=0.5)

    delete.assert_called_once_with(
        "http://robot.test:8010/api/motors/head-gains",
        params={"seconds": 0.5},
        timeout=5.5,
    )
    response.raise_for_status.assert_called_once_with()


def test_real_backend_resets_to_the_gains_of_the_hardware_yaml() -> None:
    """The reset writes each head motor's configured gains and reads them back."""
    import reachy_mini

    backend = _backend()
    backend._hardware_config_filepath = str(
        Path(reachy_mini.__file__).parent / "assets/config/hardware_config.yaml"
    )
    backend.c.async_read_raw_bytes.return_value = _gain_registers(HeadMotorGains(p=300))

    backend.reset_head_motor_gains()

    assert backend.c.async_write_pid_gains.call_args_list == [
        call(motor_id, 300, 0, 0) for motor_id in HEAD_IDS.values()
    ]


def test_real_backend_cannot_reset_without_a_hardware_yaml() -> None:
    """Without a hardware configuration there are no gains to go back to."""
    with pytest.raises(RuntimeError, match="No hardware configuration"):
        _backend().reset_head_motor_gains()


def test_real_backend_takes_the_gains_there_in_steps_of_even_pull() -> None:
    """Given time, the gains go from what the motors hold to what was asked,
    the proportional one in even steps of its inverse."""
    backend = _backend()
    backend.name2id = {"stewart_1": 11}
    backend.c.async_read_raw_bytes.side_effect = [
        _gain_registers(HeadMotorGains(p=300)),
        _gain_registers(HeadMotorGains(p=1500)),
    ]

    with patch("reachy_mini.daemon.backend.robot.backend.time.sleep") as sleep:
        backend._write_head_motor_gains({"stewart_1": HeadMotorGains(p=1500)}, 0.2)

    assert backend.c.async_write_pid_gains.call_args_list == [
        call(11, 375, 0, 0),
        call(11, 500, 0, 0),
        call(11, 750, 0, 0),
        call(11, 1500, 0, 0),
    ]
    assert sleep.call_count == 3
