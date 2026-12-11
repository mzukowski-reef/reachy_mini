"""Robot Backend for Reachy Mini.

This module provides the `RobotBackend` class, which interfaces with the Reachy Mini motor controller to control the robot's movements and manage its status.
It handles the control loop, joint positions, torque enabling/disabling, and provides a status report of the robot's backend.
It uses the `ReachyMiniMotorController` to communicate with the robot's motors.
"""

import logging
import os
import struct
import time
from collections.abc import Iterable
from datetime import timedelta
from multiprocessing import Event  # It seems to be more accurate than threading.Event
from typing import Annotated, Any

import log_throttling
import numpy as np
import numpy.typing as npt
from reachy_mini_motor_controller import ReachyMiniPyControlLoop

from reachy_mini.io.protocol import (
    AntennaMotionProfile,
    AntennaMotorGains,
    AntennaProfileType,
    HeadMotorGains,
    ImuDataMsg,
    MotionProfile,
    MotorControlMode,
    RobotBackendStatus,
)
from reachy_mini.utils.hardware_config.parser import (
    ReachyMiniConfig,
    parse_yaml_config,
)

from ..abstract import Backend

_DRIVE_MODE_ADDRESS = 10
_TORQUE_ENABLE_ADDRESS = 64
_POSITION_D_GAIN_ADDRESS = 80
_FEEDFORWARD_2_ADDRESS = 88
# The head motors' gains change in steps this far apart when given time.
_HEAD_GAIN_STEP_S = 0.05

_PROFILE_ACCELERATION_ADDRESS = 108
_PROFILE_DURATION_ADDRESS = 112
_GOAL_POSITION_ADDRESS = 116
_TIME_BASED_PROFILE_BIT = 1 << 2


def _proportional_between(was: int, wanted: int, share: float) -> int:
    """Give the proportional gain `share` of the way from `was` to `wanted`.

    Even in the gain's inverse (even in the gain when one of them is zero).
    """
    if was <= 0 or wanted <= 0:
        return round(was + share * (wanted - was))
    return round(1.0 / (1.0 / was + share * (1.0 / wanted - 1.0 / was)))


class RobotBackend(Backend):
    """Real robot backend for Reachy Mini."""

    def __init__(
        self,
        serialport: str,
        log_level: str = "INFO",
        check_collision: bool = False,
        kinematics_engine: str = "AnalyticalKinematics",
        hardware_error_check_frequency: float = 1.0,
        use_audio: bool = True,
        wireless_version: bool = False,
        hardware_config_filepath: str | None = None,
    ):
        """Initialize the RobotBackend.

        Args:
            serialport (str): The serial port to which the Reachy Mini is connected.
            log_level (str): The logging level for the backend. Default is "INFO".
            check_collision (bool): If True, enable collision checking. Default is False.
            kinematics_engine (str): Kinematics engine to use. Defaults to "AnalyticalKinematics".
            hardware_error_check_frequency (float): Frequency in seconds to check for hardware errors. Default is 1.0.
            use_audio (bool): If True, use audio. Default is True.
            wireless_version (bool): If True, indicates that the wireless version of Reachy Mini is used. Default is False.
            hardware_config_filepath (str | None): Path to the hardware configuration YAML file. Default is None.

        Tries to connect to the Reachy Mini motor controller and initializes the control loop.

        """
        super().__init__(
            check_collision=check_collision,
            kinematics_engine=kinematics_engine,
            use_audio=use_audio,
            wireless_version=wireless_version,
        )

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(log_level)

        self.control_loop_frequency = 50.0  # Hz
        self.c: ReachyMiniPyControlLoop | None = ReachyMiniPyControlLoop(
            serialport,
            read_position_loop_period=timedelta(
                seconds=1.0 / self.control_loop_frequency
            ),
            allowed_retries=5,
            stats_pub_period=timedelta(seconds=1.0),
        )

        self.name2id = self.c.get_motor_name_id()
        self._hardware_config_filepath = hardware_config_filepath
        if hardware_config_filepath is not None:
            config = parse_yaml_config(hardware_config_filepath)
            self._apply_configured_motor_gains(config)

        self.motor_control_mode = self._infer_control_mode()
        self._torque_enabled = self.motor_control_mode != MotorControlMode.Disabled
        self.logger.info(f"Motor control mode: {self.motor_control_mode}")
        self.last_alive: float | None = None

        self._status = RobotBackendStatus(
            motor_control_mode=self.motor_control_mode,
            ready=False,
            last_alive=None,
            control_loop_stats={},
        )
        self._stats_record_period = 1.0  # seconds
        self._stats: dict[str, Any] = {
            "timestamps": [],
            "nb_error": 0,
            "record_period": self._stats_record_period,
        }

        self._current_head_operation_mode = -1  # Default to torque control mode
        self._current_antennas_operation_mode = -1  # Default to torque control mode
        self.target_antenna_joint_current = None  # Placeholder for antenna joint torque
        self.target_head_joint_current = None  # Placeholder for head joint torque
        self._applied_antenna_target_revision = -1
        self._applied_antenna_profiles: (
            tuple[
                AntennaMotionProfile,
                AntennaMotionProfile,
            ]
            | None
        ) = None
        self._configure_antenna_time_profiles()
        self._head_time_profiles = self._configure_head_time_profiles()

        if hardware_error_check_frequency <= 0:
            raise ValueError(
                "hardware_error_check_frequency must be positive and non-zero (Hz)."
            )

        self.hardware_error_check_period = (
            1.0 / hardware_error_check_frequency
        )  # seconds

        # Initialize IMU for wireless version. The control loop reads it over
        # I2C on every cycle, which took a fifth of a core of the wireless
        # robot's computer; REACHY_MINI_IMU=off leaves it unread for an
        # application that does not use it.
        imu_wanted = os.environ.get("REACHY_MINI_IMU", "on").strip().lower() != "off"
        if wireless_version and not imu_wanted:
            self.logger.info("BMI088 IMU left unread (REACHY_MINI_IMU=off)")
            self.bmi088 = None
        elif wireless_version:
            try:
                from bmi088 import BMI088

                self.bmi088 = BMI088(i2c_bus=4)
                self.logger.info("BMI088 IMU initialized successfully")
            except Exception as e:
                self.logger.warning(f"Failed to initialize IMU: {e}")
                self.bmi088 = None
        else:
            self.bmi088 = None

    def run(self) -> None:
        """Run the control loop for the robot backend.

        This method continuously updates the motor controller at a specified frequency.
        It reads the joint positions, updates the motor controller, and publishes the joint positions.
        It also handles errors and retries if the motor controller is not responding.
        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        period = 1.0 / self.control_loop_frequency  # Control loop period in seconds

        self.retries = 5
        self.stats_record_t0 = time.time()

        self.last_hardware_error_check_time = time.time()

        next_call_event = Event()

        # Compute the forward kinematics to get the initial head pose
        # IMPORTANT for wake_up
        head_positions, _ = self.get_all_joint_positions()
        # make sure to converge fully (a lot of iterations)
        self.current_head_pose = self.head_kinematics.fk(
            np.array(head_positions),
            no_iterations=20,
        )
        assert self.current_head_pose is not None

        self.head_kinematics.ik(self.current_head_pose, no_iterations=20)

        while not self.should_stop.is_set():
            start_t = time.time()
            self._stats["timestamps"].append(time.time())
            self._update()
            took = time.time() - start_t

            sleep_time = period - took
            if sleep_time < 0:
                self.logger.debug(
                    f"Control loop took too long: {took * 1000:.3f} ms, expected {period * 1000:.3f} ms"
                )
                sleep_time = 0.001

            next_call_event.clear()
            next_call_event.wait(sleep_time)

    def _update(self) -> None:
        assert self.c is not None, "Motor controller not initialized or already closed."

        if self._torque_enabled:
            if self._current_head_operation_mode != 0:  # if position control mode
                if self.target_head_joint_positions is not None:
                    self.c.set_stewart_platform_position(
                        self.target_head_joint_positions[1:].tolist()
                    )
                    self.c.set_body_rotation(self.target_head_joint_positions[0])
            else:  # it's in torque control mode
                if self.gravity_compensation_mode:
                    # This function will set the head_joint_current
                    # to the current necessary to compensate for gravity
                    self.compensate_head_gravity()
                if self.target_head_joint_current is not None:
                    self.c.set_stewart_platform_goal_current(
                        np.round(self.target_head_joint_current[1:], 0)
                        .astype(int)
                        .tolist()
                    )
                    # Body rotation torque control is not supported with feetech motors
                    # self.c.set_body_rotation_goal_current(int(self.target_head_joint_current[0]))

            if self._current_antennas_operation_mode != 0:  # if position control mode
                self._write_pending_antenna_command()
            # Antenna torque control is not supported with feetech motors
            # else:
            #     if self.target_antenna_joint_current is not None:
            #         self.c.set_antennas_goal_current(
            #            np.round(self.target_antenna_joint_current, 0).astype(int).tolist()
            #         )

        if (
            self.joint_positions_publisher is not None
            and self.pose_publisher is not None
        ):
            try:
                head_positions, antenna_positions = self.get_all_joint_positions()

                # Update the head kinematics model with the current head positions
                self.update_head_kinematics_model(
                    np.array(head_positions),
                    np.array(antenna_positions),
                )

                self.step_head_tracking()

                # Update the target head joint positions from IK if necessary
                # - does nothing if the targets did not change
                if self.ik_required:
                    try:
                        self.update_target_head_joints_from_ik(
                            self.target_head_pose, self.target_body_yaw
                        )
                    except ValueError as e:
                        log_throttling.by_time(self.logger, interval=0.5).warning(
                            f"IK error: {e}"
                        )

                if not self.is_shutting_down:
                    self.publish_state(
                        head_positions,
                        antenna_positions,
                        self.get_present_head_pose(),
                    )

                    if self.imu_publisher is not None and self.bmi088 is not None:
                        imu_msg = self.get_imu_data()
                        if imu_msg is not None:
                            self.imu_publisher.put(imu_msg)

                self.last_alive = time.time()

                self.ready.set()  # Mark the backend as ready
            except RuntimeError as e:
                self._stats["nb_error"] += 1

                assert self.last_alive is not None

                if self.last_alive + 1 < time.time():
                    self.error = (
                        "No response from the robot's motor for the last second."
                    )

                    self.logger.error(
                        "No response from the robot for the last second, stopping."
                    )
                    raise e

            if time.time() - self.stats_record_t0 > self._stats_record_period:
                dt = np.diff(self._stats["timestamps"])
                if len(dt) > 1:
                    self._status.control_loop_stats["mean_control_loop_frequency"] = (
                        float(np.mean(1.0 / dt))
                    )
                    self._status.control_loop_stats["max_control_loop_interval"] = (
                        float(np.max(dt))
                    )
                    self._status.control_loop_stats["nb_error"] = self._stats[
                        "nb_error"
                    ]
                    self._status.control_loop_stats["motor_controller"] = str(
                        self.c.get_stats()
                    )

                self._stats["timestamps"].clear()
                self._stats["nb_error"] = 0
                self.stats_record_t0 = time.time()

            if (
                time.time() - self.last_hardware_error_check_time
                > self.hardware_error_check_period
            ):
                hardware_errors = self.read_hardware_errors()
                if hardware_errors:
                    for motor_name, errors in hardware_errors.items():
                        self.logger.error(
                            f"Motor '{motor_name}' hardware errors: {errors}"
                        )
                self.last_hardware_error_check_time = time.time()

    def close(self) -> None:
        """Close the motor controller connection and release resources."""
        if self.c is not None:
            self.c.close()
        self.c = None
        super().close()

    def _read_registers(self, motor_id: int, address: int, length: int) -> list[int]:
        """Read `length` bytes of a motor's registers from `address`, as ints.

        The motor controller gives them as bytes or as a list, by its build.
        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        return list(self.c.async_read_raw_bytes(motor_id, address, length))

    def _antenna_motor_ids(self) -> tuple[int, int]:
        """Return right and left antenna IDs without relying on fixed numbers."""
        return self.name2id["right_antenna"], self.name2id["left_antenna"]

    def _apply_configured_motor_gains(self, config: ReachyMiniConfig) -> None:
        """Apply optional PID and feedforward gains from hardware YAML."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        for motor_name, motor_conf in config.motors.items():
            motor_id = self.name2id[motor_name]
            if motor_conf.pid is not None:
                p, i, d = motor_conf.pid
                self.logger.info(
                    f"Setting PID gains for motor '{motor_name}' (ID: {motor_id}): P={p}, I={i}, D={d}"
                )
                self.c.async_write_pid_gains(motor_id, p, i, d)

            if motor_conf.ff1 is not None or motor_conf.ff2 is not None:
                ff1 = 0 if motor_conf.ff1 is None else motor_conf.ff1
                ff2 = 0 if motor_conf.ff2 is None else motor_conf.ff2
                self.logger.info(
                    f"Setting feedforward gains for motor '{motor_name}' (ID: {motor_id}): FF1={ff1}, FF2={ff2}"
                )
                # XL330 stores FF2 first at address 88, followed by FF1 at 90.
                self.c.async_write_raw_bytes(
                    motor_id,
                    _FEEDFORWARD_2_ADDRESS,
                    list(struct.pack("<HH", ff2, ff1)),
                )

    def set_antenna_motor_gains(
        self,
        right: AntennaMotorGains,
        left: AntennaMotorGains,
    ) -> None:
        """Write and verify independent antenna PID/feedforward gains."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        requested = (right, left)
        for motor_id, gains in zip(self._antenna_motor_ids(), requested, strict=True):
            self.c.async_write_pid_gains(motor_id, gains.p, gains.i, gains.d)
            # XL330 stores FF2 first at address 88, followed by FF1 at 90.
            self.c.async_write_raw_bytes(
                motor_id,
                _FEEDFORWARD_2_ADDRESS,
                list(struct.pack("<HH", gains.ff2, gains.ff1)),
            )

        observed: list[AntennaMotorGains] = []
        for motor_id in self._antenna_motor_ids():
            # Reading through FF1 is also a queue barrier for the writes above.
            data = bytes(
                self.c.async_read_raw_bytes(
                    motor_id,
                    _POSITION_D_GAIN_ADDRESS,
                    12,
                )
            )
            observed.append(
                AntennaMotorGains(
                    d=struct.unpack_from("<H", data, 0)[0],
                    i=struct.unpack_from("<H", data, 2)[0],
                    p=struct.unpack_from("<H", data, 4)[0],
                    ff2=struct.unpack_from("<H", data, 8)[0],
                    ff1=struct.unpack_from("<H", data, 10)[0],
                )
            )

        if tuple(observed) != requested:
            raise RuntimeError(
                "Antenna gain readback mismatch: "
                f"requested={requested}, observed={tuple(observed)}"
            )
        self._antenna_motor_gains = requested
        self.logger.info(
            "Applied antenna motor gains: "
            f"right={right.model_dump()}, left={left.model_dump()}"
        )

    def set_head_motor_gains(self, gains: HeadMotorGains, seconds: float = 0.0) -> None:
        """Write and verify the position gains of the six head motors."""
        self._write_head_motor_gains(
            dict.fromkeys(self._head_motor_names(), gains), seconds
        )
        self.logger.info(f"Applied head motor gains: {gains.model_dump()}")

    def reset_head_motor_gains(self, seconds: float = 0.0) -> None:
        """Write and verify the head motors' gains of the hardware YAML."""
        if self._hardware_config_filepath is None:
            raise RuntimeError("No hardware configuration to take the gains from.")
        config = parse_yaml_config(self._hardware_config_filepath)
        configured: dict[str, HeadMotorGains] = {}
        for name in self._head_motor_names():
            pid = config.motors[name].pid
            if pid is not None:
                configured[name] = HeadMotorGains(p=pid[0], i=pid[1], d=pid[2])
        self._write_head_motor_gains(configured, seconds)
        self.logger.info("Head motor gains are the configured ones again.")

    @staticmethod
    def _head_motor_names() -> list[str]:
        return [f"stewart_{index}" for index in range(1, 7)]

    def _read_head_motor_gains(self, names: Iterable[str]) -> dict[str, HeadMotorGains]:
        assert self.c is not None, "Motor controller not initialized or already closed."

        observed: dict[str, HeadMotorGains] = {}
        for name in names:
            # A read is also a queue barrier for the writes before it.
            data = bytes(
                self.c.async_read_raw_bytes(
                    self.name2id[name], _POSITION_D_GAIN_ADDRESS, 6
                )
            )
            d, i, p = struct.unpack_from("<HHH", data, 0)
            observed[name] = HeadMotorGains(p=p, i=i, d=d)
        return observed

    def _write_head_motor_gains(
        self, gains: dict[str, HeadMotorGains], seconds: float
    ) -> None:
        """Take the motors to `gains` over `seconds`, in steps of even pull.

        A head held short of its pose by soft motors jumps there when they
        turn stiff at once, and drops back as suddenly: over a fraction of a
        second it glides. How far short a loaded motor stands goes as one
        over its proportional gain, so that gain's steps are even in its
        inverse: even steps of the gain itself would take most of the way in
        the first of them.
        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        steps = max(1, round(seconds / _HEAD_GAIN_STEP_S))
        before = self._read_head_motor_gains(gains) if steps > 1 else {}
        for step in range(1, steps + 1):
            share = step / steps
            for name, wanted in gains.items():
                was = before.get(name, wanted)
                self.c.async_write_pid_gains(
                    self.name2id[name],
                    _proportional_between(was.p, wanted.p, share),
                    round(was.i + share * (wanted.i - was.i)),
                    round(was.d + share * (wanted.d - was.d)),
                )
            if step < steps:
                time.sleep(_HEAD_GAIN_STEP_S)

        observed = self._read_head_motor_gains(gains)
        if observed != gains:
            raise RuntimeError(
                f"Head gain readback mismatch: requested={gains}, observed={observed}"
            )

    def _configure_antenna_time_profiles(self) -> None:
        """Enable XL330 time profiles and leave both antennas safely pinned."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        ids = self._antenna_motor_ids()
        present = list(self.c.get_last_position().antennas)
        drive_modes = {
            motor_id: self.c.async_read_raw_bytes(
                motor_id,
                _DRIVE_MODE_ADDRESS,
                1,
            )[0]
            for motor_id in ids
        }
        changed_ids = [
            motor_id
            for motor_id in ids
            if not drive_modes[motor_id] & _TIME_BASED_PROFILE_BIT
        ]
        torque_states = {
            motor_id: self.c.async_read_raw_bytes(
                motor_id,
                _TORQUE_ENABLE_ADDRESS,
                1,
            )[0]
            for motor_id in changed_ids
        }
        restore_torque_ids = [
            motor_id for motor_id in changed_ids if torque_states[motor_id] != 0
        ]

        step = AntennaMotionProfile.step()
        try:
            if restore_torque_ids:
                self.c.disable_torque_on_ids(restore_torque_ids)
                for motor_id in changed_ids:
                    torque = self._read_registers(motor_id, _TORQUE_ENABLE_ADDRESS, 1)
                    if torque != [0]:
                        raise RuntimeError(
                            f"Could not disable antenna motor {motor_id} before changing Drive Mode"
                        )

            for motor_id in changed_ids:
                updated = drive_modes[motor_id] | _TIME_BASED_PROFILE_BIT
                self.c.async_write_raw_bytes(
                    motor_id,
                    _DRIVE_MODE_ADDRESS,
                    [updated],
                )
                verified = self._read_registers(motor_id, _DRIVE_MODE_ADDRESS, 1)
                if verified != [updated]:
                    raise RuntimeError(
                        f"Could not enable time-based profiles for antenna motor {motor_id}"
                    )

            self._write_antenna_profiles((step, step), force=True)
            self.c.set_antennas_positions(present)
            # A blocking read is a queue barrier for the preceding raw writes
            # and synchronized goal-position write.
            self.c.async_read_raw_bytes(ids[0], _GOAL_POSITION_ADDRESS, 4)
        finally:
            if restore_torque_ids:
                # Pin once more while torque is still off, even when Drive Mode
                # verification failed, before returning ownership to the motors.
                try:
                    self._write_antenna_profiles((step, step), force=True)
                    self.c.set_antennas_positions(present)
                    self.c.async_read_raw_bytes(ids[0], _GOAL_POSITION_ADDRESS, 4)
                finally:
                    self.c.enable_torque_on_ids(restore_torque_ids)
                    self.c.async_read_raw_bytes(
                        restore_torque_ids[0],
                        _TORQUE_ENABLE_ADDRESS,
                        1,
                    )

    def _configure_head_time_profiles(self) -> bool:
        """Have the six head motors count their profiles in time, at a step.

        Whether a motor's profile counts in time or in speed is a Drive Mode
        bit kept in its EEPROM, which takes writes only with the motor's torque
        off: on a head standing on its motors it would drop. A start that finds
        the bit missing there leaves it so, and the head's profiles stay
        unavailable until a start with the motors off (the daemon stops with
        them off after putting the robot to sleep); once written, the bit
        stays. The profile registers are RAM that outlives a daemon: they start
        at a step, which takes each goal at once whatever the profiles count in.

        Returns:
            Whether the head's motion profile can be set.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        try:
            self._write_head_motion_profile(MotionProfile.step())
            ids = [self.name2id[name] for name in self._head_motor_names()]
            drive_modes = {
                motor_id: self._read_registers(motor_id, _DRIVE_MODE_ADDRESS, 1)[0]
                for motor_id in ids
            }
            missing = [
                motor_id
                for motor_id in ids
                if not drive_modes[motor_id] & _TIME_BASED_PROFILE_BIT
            ]
            if not missing:
                return True
            holding = [
                motor_id
                for motor_id in missing
                if self._read_registers(motor_id, _TORQUE_ENABLE_ADDRESS, 1) != [0]
            ]
            if holding:
                self.logger.warning(
                    f"Head motors {holding} hold the head, so their profiles stay "
                    "counted in speed: start the daemon once with the motors off "
                    "to set the head's motion profile."
                )
                return False
            for motor_id in missing:
                updated = drive_modes[motor_id] | _TIME_BASED_PROFILE_BIT
                self.c.async_write_raw_bytes(motor_id, _DRIVE_MODE_ADDRESS, [updated])
                verified = self._read_registers(motor_id, _DRIVE_MODE_ADDRESS, 1)
                if verified != [updated]:
                    raise RuntimeError(
                        f"Could not enable time-based profiles for head motor {motor_id}"
                    )
        except RuntimeError as exc:
            self.logger.error(f"Head motion profiles unavailable: {exc}")
            return False
        self.logger.info(f"Head motors {missing} now count their profiles in time.")
        return True

    def set_head_motion_profile(self, profile: MotionProfile) -> None:
        """Write and verify the motion profile of the six head motors."""
        if not self._head_time_profiles:
            raise RuntimeError(
                "The head motors count their profiles in speed: start the daemon "
                "once with the motors off to set the head's motion profile."
            )
        self._write_head_motion_profile(profile)
        self.logger.info(f"Applied head motion profile: {profile.model_dump()}")

    def reset_head_motion_profile(self) -> None:
        """Have the six head motors take each goal at once again and verify it."""
        self._write_head_motion_profile(MotionProfile.step())
        self.logger.info("Head motors take each goal at once again.")

    def _write_head_motion_profile(self, profile: MotionProfile) -> None:
        assert self.c is not None, "Motor controller not initialized or already closed."

        # Profile Acceleration (108) and Profile Duration (112) are next to
        # each other: one write leaves no moment with one new and one old.
        registers = list(struct.pack("<II", *self._profile_register_values(profile)))
        ids = [self.name2id[name] for name in self._head_motor_names()]
        for motor_id in ids:
            self.c.async_write_raw_bytes(
                motor_id, _PROFILE_ACCELERATION_ADDRESS, registers
            )
        for motor_id in ids:
            # A read is also a queue barrier for the writes before it.
            observed = self._read_registers(
                motor_id, _PROFILE_ACCELERATION_ADDRESS, len(registers)
            )
            if observed != registers:
                raise RuntimeError(
                    f"Head motion profile readback mismatch on motor {motor_id}: "
                    f"requested={registers}, observed={observed}"
                )

    @staticmethod
    def _profile_register_values(profile: AntennaMotionProfile) -> tuple[int, int]:
        """Map a public profile to XL330 time-profile register values."""
        if profile.profile_type is AntennaProfileType.STEP:
            return 0, 0
        if profile.profile_type is AntennaProfileType.RECTANGULAR:
            return 0, profile.duration_ms
        return profile.acceleration_duration_ms, profile.duration_ms

    def _write_antenna_profiles(
        self,
        profiles: tuple[AntennaMotionProfile, AntennaMotionProfile],
        *,
        force: bool = False,
    ) -> None:
        """Write only the right/left profile registers that changed."""
        assert self.c is not None, "Motor controller not initialized or already closed."
        previous = getattr(self, "_applied_antenna_profiles", None)
        for index, (motor_id, profile) in enumerate(
            zip(self._antenna_motor_ids(), profiles, strict=True)
        ):
            if not force and previous is not None and previous[index] == profile:
                continue
            acceleration_ms, duration_ms = self._profile_register_values(profile)
            self.c.async_write_raw_bytes(
                motor_id,
                _PROFILE_ACCELERATION_ADDRESS,
                list(struct.pack("<I", acceleration_ms)),
            )
            self.c.async_write_raw_bytes(
                motor_id,
                _PROFILE_DURATION_ADDRESS,
                list(struct.pack("<I", duration_ms)),
            )
        self._applied_antenna_profiles = profiles

    def _write_pending_antenna_command(self) -> None:
        """Consume a staged antenna command exactly once."""
        assert self.c is not None, "Motor controller not initialized or already closed."
        command = getattr(self, "_pending_antenna_command", None)
        if command is None:
            return
        positions, profiles, revision = command
        if revision == getattr(self, "_applied_antenna_target_revision", -1):
            return
        if hasattr(self, "name2id"):
            self._write_antenna_profiles(profiles)
        self.c.set_antennas_positions(positions.tolist())
        self._applied_antenna_target_revision = revision

    def get_status(self) -> "RobotBackendStatus":
        """Get the current status of the robot backend."""
        self._status.error = self.error
        self._status.motor_control_mode = self.motor_control_mode
        return self._status

    def enable_motors(self) -> None:
        """Enable motor torque; pin all targets to present pose first to avoid a snap."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        motor_pos = self.c.get_last_position()
        present_head_joints = np.array([motor_pos.body_yaw] + motor_pos.stewart)
        present_antennas = np.array(motor_pos.antennas)

        # Setter clears ik_required so the next IK tick can't overwrite the pin.
        self.set_target_head_joint_positions(present_head_joints)
        self.set_target_antenna_joint_positions(present_antennas)
        # Keep Cartesian target consistent (current_head_pose is FK'd each tick)
        # so a later body_yaw-only setTarget can't re-arm IK against a stale pose.
        if self.current_head_pose is not None:
            self.target_head_pose = self.current_head_pose
        self.target_body_yaw = float(motor_pos.body_yaw)

        if self._current_head_operation_mode != 0:
            self.c.set_stewart_platform_position(present_head_joints[1:].tolist())
            self.c.set_body_rotation(present_head_joints[0])
        if self._current_antennas_operation_mode != 0:
            self._write_pending_antenna_command()

        self.c.enable_torque()
        self._torque_enabled = True

    def disable_motors(self) -> None:
        """Disable the motors by turning the torque off."""
        assert self.c is not None, "Motor controller not initialized or already closed."

        self.c.disable_torque()
        self._torque_enabled = False

    def set_head_operation_mode(self, mode: int) -> None:
        """Change the operation mode of the head motors.

        Args:
            mode (int): The operation mode for the head motors.

        The operation modes can be:
            0: torque control
            3: position control
            5: current-based position control.

        Important:
            This method does not work well with the current feetech motors (body rotation), as they do not support torque control.
            So the method disables the antennas when in torque control mode.
            The dynamixel motors used for the head do support torque control, so this method works as expected.

        Args:
            mode (int): The operation mode for the head motors.
                        This could be a specific mode like position control, velocity control, or torque control.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        assert mode in [0, 3, 5], (
            "Invalid operation mode. Must be one of [0 (torque), 3 (position), 5 (current-limiting position)]."
            f" Got {mode} instead"
        )

        # if motors are enabled, disable them before changing the mode
        if self._torque_enabled:
            self.c.enable_stewart_platform(False)
        # set the new operation mode
        self.c.set_stewart_platform_operating_mode(mode)

        if mode != 0:
            # if the mode is not torque control, we need to set the head joint positions
            # to the current positions to avoid sudden movements
            motor_pos = self.c.get_last_position()
            self.target_head_joint_positions = np.array(
                [motor_pos.body_yaw] + motor_pos.stewart
            )

            self.c.set_stewart_platform_position(
                self.target_head_joint_positions[1:].tolist()
            )
            self.c.set_body_rotation(self.target_head_joint_positions[0])
            self.c.enable_body_rotation(True)
            self.c.set_body_rotation_operating_mode(0)
        else:
            self.c.enable_body_rotation(False)

        if self._torque_enabled:
            self.c.enable_stewart_platform(True)

        self._current_head_operation_mode = mode

    def set_antennas_operation_mode(self, mode: int) -> None:
        """Change the operation mode of the antennas motors.

        Args:
            mode (int): The operation mode for the antennas motors (0: torque control, 3: position control, 5: current-based position control).

        Important:
            This method does not work well with the current feetech motors, as they do not support torque control.
            So the method disables the antennas when in torque control mode.

        Args:
            mode (int): The operation mode for the antennas motors.
                        This could be a specific mode like position control, velocity control, or torque control.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        assert mode in [
            0,
            3,
            5,
        ], (
            "Invalid operation mode. Must be one of [0 (torque), 3 (position), 5 (current-limiting position)]."
        )

        if self._current_antennas_operation_mode != mode:
            if mode != 0:
                # if the mode is not torque control, we need to set the head joint positions
                # to the current positions to avoid sudden movements
                self.set_target_antenna_joint_positions(
                    np.array(self.c.get_last_position().antennas)
                )
                self._write_pending_antenna_command()
                self.c.enable_antennas(True)
            else:
                self.c.enable_antennas(False)

            self._current_antennas_operation_mode = mode

    def get_all_joint_positions(self) -> tuple[list[float], list[float]]:
        """Get the current joint positions of the robot.

        Returns:
            tuple: A tuple containing two lists - the first list is for the head joint positions,
                    and the second list is for the antenna joint positions.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."
        positions = self.c.get_last_position()

        yaw = positions.body_yaw
        antennas = positions.antennas
        dofs = positions.stewart

        return [yaw] + list(dofs), list(antennas)

    def get_present_head_joint_positions(
        self,
    ) -> Annotated[npt.NDArray[np.float64], (7,)]:
        """Get the current joint positions of the head.

        Returns:
            list: A list of joint positions for the head, including the body rotation.

        """
        return np.array(self.get_all_joint_positions()[0])

    def get_present_antenna_joint_positions(
        self,
    ) -> Annotated[npt.NDArray[np.float64], (2,)]:
        """Get the current joint positions of the antennas.

        Returns:
            list: A list of joint positions for the antennas.

        """
        return np.array(self.get_all_joint_positions()[1])

    def get_imu_data(self) -> ImuDataMsg | None:
        """Get current IMU data (accelerometer, gyroscope, quaternion, temperature).

        Returns:
            An ImuDataMsg, or None if IMU is not available.

        """
        if self.bmi088 is None:
            return None

        try:
            # Read accelerometer (returns tuple of x, y, z in m/s^2)
            accel_x, accel_y, accel_z = self.bmi088.read_accelerometer(m_per_s2=True)

            # Read gyroscope (returns tuple of x, y, z in rad/s)
            gyro_x, gyro_y, gyro_z = self.bmi088.read_gyroscope(deg_per_s=False)

            # Get quaternion orientation (dt = control loop period)
            dt = 1.0 / self.control_loop_frequency  # 0.02 seconds at 50Hz
            quat = self.bmi088.get_quat(dt)

            # Read temperature in Celsius
            temperature = self.bmi088.read_temperature()

            # Convert all numpy types to native Python floats for JSON serialization
            return ImuDataMsg(
                accelerometer=[float(accel_x), float(accel_y), float(accel_z)],
                gyroscope=[float(gyro_x), float(gyro_y), float(gyro_z)],
                quaternion=[float(q) for q in quat],
                temperature=float(temperature),
            )
        except Exception as e:
            self.logger.error(f"Error reading IMU data: {e}")
            return None

    def compensate_head_gravity(self) -> None:
        """Calculate the currents necessary to compensate for gravity."""
        assert self.kinematics_engine == "Placo", (
            "Gravity compensation is only supported with the Placo kinematics engine."
        )

        # Even though in their docs dynamixes says that 1 count is 1 mA, in practice I've found it to be 3mA.
        # I am not sure why this happens
        # Another explanation is that our model is bad and the current is overestimated 3x (but I have not had these issues with other robots)
        # So I am using a magic number to compensate for this.
        # for currents under 30mA the constant is around 1
        from_Nm_to_mA = 1.47 / 0.52 * 1000
        # Conversion factor from Nm to mA for the Stewart platform motors
        # The torque constant is not linear, so we need to use a correction factor
        # This is a magic number that should be determined experimentally
        # For currents under 30mA, the constant is around 4.0
        # Then it drops to 1.0 for currents above 1.5A
        correction_factor = 4.0
        # Get the current head joint positions
        head_joints = self.get_present_head_joint_positions()
        gravity_torque = self.head_kinematics.compute_gravity_torque(  # type: ignore [union-attr]
            np.array(head_joints)
        )
        # Convert the torque from Nm to mA
        current = gravity_torque * from_Nm_to_mA / correction_factor
        # Set the head joint current
        self.set_target_head_joint_current(current)

    def get_motor_control_mode(self) -> MotorControlMode:
        """Get the motor control mode."""
        return self.motor_control_mode

    def set_motor_control_mode(self, mode: MotorControlMode) -> None:
        """Set the motor control mode."""
        # Check if the mode is already set
        if mode == self.motor_control_mode:
            return

        if mode == MotorControlMode.Enabled:
            if self.motor_control_mode == MotorControlMode.GravityCompensation:
                # First, make sure we switch to position control
                self.disable_motors()
                self.set_head_operation_mode(3)
                self.set_antennas_operation_mode(3)

            self.gravity_compensation_mode = False
            self.enable_motors()

        elif mode == MotorControlMode.Disabled:
            self.gravity_compensation_mode = False
            self.disable_motors()

        elif mode == MotorControlMode.GravityCompensation:
            if self.kinematics_engine != "Placo":
                raise RuntimeError(
                    "Gravity compensation mode is only supported with the Placo kinematics engine."
                )

            self.disable_motors()
            self.set_head_operation_mode(0)
            self.set_antennas_operation_mode(0)
            self.gravity_compensation_mode = True
            self.enable_motors()

        self.motor_control_mode = mode

    def set_motor_torque_ids(self, ids: list[str], on: bool) -> None:
        """Set the torque state for specific motor names.

        Args:
            ids (list[int]): List of motor IDs to set the torque state for.
            on (bool): True to enable torque, False to disable.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        assert ids is not None and len(ids) > 0, "IDs list cannot be empty or None."

        ids_int = [self.name2id[name] for name in ids]

        if on:
            self.c.enable_torque_on_ids(ids_int)
        else:
            self.c.disable_torque_on_ids(ids_int)

    def _infer_control_mode(self) -> MotorControlMode:
        assert self.c is not None, "Motor controller not initialized or already closed."

        torque = self.c.is_torque_enabled()

        if not torque:
            return MotorControlMode.Disabled

        mode = self.c.get_stewart_platform_operating_mode()
        if mode == 3:
            return MotorControlMode.Enabled
        elif mode == 1:
            return MotorControlMode.GravityCompensation
        else:
            raise ValueError(f"Unknown motor control mode: {mode}")

    def read_hardware_errors(self) -> dict[str, list[str]]:
        """Read hardware errors from the motor controller."""
        if self.c is None:
            return {}

        def decode_hardware_error_byte(err_byte: int) -> list[str]:
            # https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#hardware-error-status
            bits_to_error = {
                0: "Input Voltage Error",
                2: "Overheating Error",
                4: "Electrical Shock Error",
                5: "Overload Error",
            }
            err_bits = [i for i in range(8) if (err_byte & (1 << i)) != 0]
            return [bits_to_error[b] for b in err_bits if b in bits_to_error]

        def voltage_ok(
            id: int,
            allowed_max_voltage: float = 7.8,
        ) -> bool:
            assert self.c is not None, (
                "Motor controller not initialized or already closed."
            )
            # https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#present-input-voltage
            resp_bytes = self.c.async_read_raw_bytes(id, 144, 2)
            resp = struct.unpack("h", bytes(resp_bytes))[0]
            voltage: float = resp / 10.0  # in Volts

            return voltage <= allowed_max_voltage

        errors = {}
        for name, id in self.c.get_motor_name_id().items():
            try:
                # https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/#hardware-error-status
                err_byte = self.c.async_read_raw_bytes(id, 70, 1)
                assert len(err_byte) == 1
                err = decode_hardware_error_byte(err_byte[0])
                if err:
                    if "Input Voltage Error" in err:
                        if voltage_ok(id):
                            err.remove("Input Voltage Error")

                    # To avoid logging empty errors like "Motor 1: []"
                    if len(err) > 0:
                        errors[name] = err
            except (RuntimeError, AssertionError) as e:
                self.logger.warning(
                    f"Failed to read hardware errors for motor '{name}' (id={id}): {e}"
                )

        return errors

    def write_raw_packet(self, packet: bytes) -> bytes:
        """Write a raw packet to the motor controller and return the response.

        Args:
            packet (bytes): The raw packet to send to the motor controller.

        Returns:
            bytes: The raw response packet from the motor controller.

        """
        assert self.c is not None, "Motor controller not initialized or already closed."

        result: bytes = bytes(self.c.write_raw_packet(packet))
        return result
