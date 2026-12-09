"""The robot's state of one control cycle, as one binary WebSocket frame.

A control loop publishes its joint positions and its head pose 50 times a
second.  As JSON these are two messages a cycle (``joint_positions`` and
``head_pose``): two models serialized, two wake-ups of the server's event
loop and two frames in the daemon, two frames parsed and validated in the
client.  On the wireless robot's own computer that cost the daemon about a
tenth of a core and its client another twentieth.

A client that connects to ``/ws/sdk?state=binary`` gets one binary frame a
cycle instead::

    1 byte    STATE_FRAME_TAG
    7 x f64   head joint positions (body yaw, then the six stewart joints)
    2 x f64   antenna joint positions
    16 x f64  head pose, a 4x4 matrix row by row

little-endian, 201 bytes.  Every other message stays JSON text for every
client, and a client that does not ask keeps the two JSON messages.
"""

import struct
from typing import Sequence

import numpy as np
import numpy.typing as npt

from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg

STATE_QUERY = "state"
STATE_BINARY = "binary"

STATE_FRAME_TAG = 0x01
HEAD_JOINTS = 7
ANTENNA_JOINTS = 2
HEAD_POSE_VALUES = 16

_JOINTS = struct.Struct(f"<B{HEAD_JOINTS + ANTENNA_JOINTS}d")
_FRAME = struct.Struct(f"<B{HEAD_JOINTS + ANTENNA_JOINTS + HEAD_POSE_VALUES}d")
STATE_FRAME_SIZE = _FRAME.size

_ANTENNAS_AT = HEAD_JOINTS
_POSE_AT = HEAD_JOINTS + ANTENNA_JOINTS


def pack_state_frame(
    head_joint_positions: Sequence[float] | npt.NDArray[np.float64],
    antennas_joint_positions: Sequence[float] | npt.NDArray[np.float64],
    head_pose: npt.NDArray[np.float64],
) -> bytes:
    """Pack one cycle's state into a binary frame."""
    if (
        len(head_joint_positions) != HEAD_JOINTS
        or len(antennas_joint_positions) != ANTENNA_JOINTS
        or head_pose.shape != (4, 4)
    ):
        raise ValueError(
            f"A state frame takes {HEAD_JOINTS} head joints, {ANTENNA_JOINTS} "
            "antenna joints and a 4x4 head pose."
        )
    return (
        _JOINTS.pack(STATE_FRAME_TAG, *head_joint_positions, *antennas_joint_positions)
        + np.ascontiguousarray(head_pose, dtype="<f8").tobytes()
    )


def unpack_state_frame(frame: bytes) -> tuple[float, ...] | None:
    """Return the frame's values in the order they were packed.

    None for a frame that is not a state frame.
    """
    if len(frame) != STATE_FRAME_SIZE or frame[0] != STATE_FRAME_TAG:
        return None
    return _FRAME.unpack(frame)[1:]


def state_joints(state: tuple[float, ...]) -> tuple[list[float], list[float]]:
    """Return the head and the antenna joint positions of an unpacked frame."""
    return list(state[:_ANTENNAS_AT]), list(state[_ANTENNAS_AT:_POSE_AT])


def state_head_pose(state: tuple[float, ...]) -> npt.NDArray[np.float64]:
    """Return the 4x4 head pose of an unpacked frame."""
    return np.array(state[_POSE_AT:]).reshape(4, 4)


def state_messages(
    head_joint_positions: Sequence[float] | npt.NDArray[np.float64],
    antennas_joint_positions: Sequence[float] | npt.NDArray[np.float64],
    head_pose: npt.NDArray[np.float64],
) -> tuple[JointPositionsMsg, HeadPoseMsg]:
    """Return the same state as the two JSON messages."""
    return (
        JointPositionsMsg(
            head_joint_positions=np.asarray(head_joint_positions).tolist(),
            antennas_joint_positions=np.asarray(antennas_joint_positions).tolist(),
        ),
        HeadPoseMsg(head_pose=np.asarray(head_pose).tolist()),
    )
