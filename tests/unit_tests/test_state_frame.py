"""The robot's 50 Hz state as one binary WebSocket frame a cycle.

A client that asks (``/ws/sdk?state=binary``) gets the joint positions and
the head pose of a control cycle in one binary frame; any other client keeps
the ``joint_positions`` and ``head_pose`` JSON messages.
"""

import json
import threading
import time
from typing import Any, Callable, Iterator
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.io import state_frame, ws_client, ws_server
from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg
from reachy_mini.io.publisher import Publisher
from reachy_mini.io.state_frame import (
    STATE_FRAME_SIZE,
    STATE_FRAME_TAG,
    pack_state_frame,
    state_head_pose,
    state_joints,
    state_messages,
    unpack_state_frame,
)
from reachy_mini.io.ws_client import WSClient
from reachy_mini.io.ws_server import WSServer

HEAD = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 1.0 / 3.0]
ANTENNAS = [0.25, -1e-17]


def _pose() -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = [0.01, -0.02, 0.17]
    pose[0, 1], pose[1, 0] = -np.sin(0.3), np.sin(0.3)
    pose[0, 0] = pose[1, 1] = np.cos(0.3)
    return pose


def _wait(done: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not done():
        assert time.monotonic() < deadline, "Timed out."
        time.sleep(0.005)


# ---------------------------------------------------------------------------
# The frame
# ---------------------------------------------------------------------------


def test_a_frame_gives_back_what_was_packed() -> None:
    """Joints and pose come back bit for bit, from lists and from arrays."""
    frame = pack_state_frame(HEAD, ANTENNAS, _pose())
    assert len(frame) == STATE_FRAME_SIZE == 201
    assert frame[0] == STATE_FRAME_TAG

    state = unpack_state_frame(frame)
    assert state is not None
    assert state_joints(state) == (HEAD, ANTENNAS)
    pose = state_head_pose(state)
    assert pose.shape == (4, 4) and pose.dtype == np.float64
    assert np.array_equal(pose, _pose())

    # A backend may hold its joints as arrays, and its pose in another layout.
    same = pack_state_frame(
        np.array(HEAD), np.array(ANTENNAS), np.asfortranarray(_pose())
    )
    assert same == frame


def test_only_a_state_frame_is_unpacked() -> None:
    """Another tag or another size is not a state frame."""
    frame = pack_state_frame(HEAD, ANTENNAS, _pose())
    assert unpack_state_frame(frame[:-1]) is None
    assert unpack_state_frame(bytes([STATE_FRAME_TAG + 1]) + frame[1:]) is None
    assert unpack_state_frame(b"") is None


def test_a_frame_takes_the_robots_joints_and_a_4x4_pose() -> None:
    """A state of another shape is refused, not sent misaligned."""
    with pytest.raises(ValueError):
        pack_state_frame(HEAD[:-1], ANTENNAS, _pose())
    with pytest.raises(ValueError):
        pack_state_frame(HEAD, ANTENNAS + [0.0], _pose())
    with pytest.raises(ValueError):
        pack_state_frame(HEAD, ANTENNAS, _pose()[:3])


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------


@pytest.fixture
def served() -> Iterator[tuple[WSServer, TestClient]]:
    """Serve a WebSocket server whose backend publishes nothing by itself."""
    server = WSServer(MagicMock())
    server.start()
    app = FastAPI()

    @app.websocket("/ws/sdk")
    async def ws_sdk(websocket: WebSocket) -> None:
        await server.handle_client(websocket)

    with TestClient(app) as client:
        yield server, client
    server.stop()


def test_the_server_gives_each_client_the_state_in_the_form_it_asked_for(
    served: tuple[WSServer, TestClient],
) -> None:
    """One binary frame for the client that asked, two JSON messages otherwise."""
    server, client = served
    with (
        client.websocket_connect("/ws/sdk?state=binary") as binary,
        client.websocket_connect("/ws/sdk") as text,
    ):
        _wait(lambda: bool(server._binary_state_clients and server._clients))
        server.publish_state(HEAD, ANTENNAS, _pose())

        state = unpack_state_frame(binary.receive_bytes())
        assert state is not None
        assert state_joints(state) == (HEAD, ANTENNAS)
        assert np.array_equal(state_head_pose(state), _pose())

        joints = json.loads(text.receive_text())
        pose = json.loads(text.receive_text())
        assert joints == {
            "type": "joint_positions",
            "head_joint_positions": HEAD,
            "antennas_joint_positions": ANTENNAS,
        }
        assert pose == {"type": "head_pose", "head_pose": _pose().tolist()}

        # Every other message is text for both.
        server.publish_status('{"type": "daemon_status"}')
        assert binary.receive_text() == '{"type": "daemon_status"}'
        assert text.receive_text() == '{"type": "daemon_status"}'


def test_the_server_serializes_only_the_forms_its_clients_take(
    served: tuple[WSServer, TestClient],
) -> None:
    """No JSON is built for binary clients alone, and no frame for text ones."""
    server, client = served
    with (
        patch.object(ws_server, "state_messages", wraps=state_messages) as as_json,
        patch.object(ws_server, "pack_state_frame", wraps=pack_state_frame) as packed,
    ):
        # Nobody connected yet, or ever: nothing is serialized.
        server.publish_state(HEAD, ANTENNAS, _pose())
        assert not as_json.called and not packed.called

        with client.websocket_connect("/ws/sdk?state=binary") as binary:
            _wait(lambda: bool(server._binary_state_clients))
            server.publish_state(HEAD, ANTENNAS, _pose())
            assert unpack_state_frame(binary.receive_bytes()) is not None
            assert packed.call_count == 1 and not as_json.called
        _wait(lambda: not server._binary_state_clients)

        with client.websocket_connect("/ws/sdk") as text:
            _wait(lambda: bool(server._clients))
            server.publish_state(HEAD, ANTENNAS, _pose())
            assert json.loads(text.receive_text())["type"] == "joint_positions"
            assert json.loads(text.receive_text())["type"] == "head_pose"
            assert packed.call_count == 1 and as_json.call_count == 1


def test_the_server_takes_the_backends_state_once_a_cycle() -> None:
    """Starting the server makes it the backend's state publisher."""
    backend = MockupSimBackend(use_audio=False)
    server = WSServer(backend)
    server.start()
    assert backend.state_publisher == server.publish_state
    # The control loops still find the two publishers they wait for.
    assert backend.joint_positions_publisher is not None
    assert backend.pose_publisher is not None


# ---------------------------------------------------------------------------
# The backend
# ---------------------------------------------------------------------------


def test_a_backend_publishes_its_state_through_the_state_publisher() -> None:
    """With a state publisher the two message publishers are left alone."""
    backend = MockupSimBackend(use_audio=False)
    messages: list[str] = []
    backend.set_joint_positions_publisher(Publisher(messages.append))
    backend.set_pose_publisher(Publisher(messages.append))
    states: list[tuple[Any, ...]] = []
    backend.set_state_publisher(lambda *state: states.append(state))

    pose = _pose()
    backend.publish_state(HEAD, ANTENNAS, pose)

    assert states == [(HEAD, ANTENNAS, pose)] and not messages


def test_a_backend_without_a_state_publisher_publishes_the_two_messages() -> None:
    """Another transport keeps getting the joint positions and the pose."""
    backend = MockupSimBackend(use_audio=False)
    messages: list[str] = []
    # Nothing to publish to: nothing happens.
    backend.publish_state(HEAD, ANTENNAS, _pose())
    backend.set_joint_positions_publisher(Publisher(messages.append))
    backend.set_pose_publisher(Publisher(messages.append))

    backend.publish_state(np.array(HEAD), np.array(ANTENNAS), _pose())

    assert [json.loads(message)["type"] for message in messages] == [
        "joint_positions",
        "head_pose",
    ]
    assert JointPositionsMsg.model_validate_json(messages[0]) == JointPositionsMsg(
        head_joint_positions=HEAD, antennas_joint_positions=ANTENNAS
    )
    assert HeadPoseMsg.model_validate_json(messages[1]).head_pose == _pose().tolist()


# ---------------------------------------------------------------------------
# The client
# ---------------------------------------------------------------------------


class _Connection:
    """A WebSocket connection that delivers the given frames, then stays open."""

    def __init__(self, frames: list[str | bytes]) -> None:
        self.frames = frames
        self.closed = threading.Event()

    def __iter__(self) -> Iterator[str | bytes]:
        yield from self.frames
        self.closed.wait(5.0)

    def close(self) -> None:
        self.closed.set()


def _client(frames: list[str | bytes]) -> tuple[WSClient, MagicMock]:
    with patch.object(
        ws_client.ws_sync, "connect", return_value=_Connection(frames)
    ) as connect:
        client = WSClient("robot.local", 8000)
    assert client.joint_position_received.wait(5.0)
    assert client.head_pose_received.wait(5.0)
    return client, connect


def test_the_client_asks_for_the_binary_state() -> None:
    """The client's address carries the query a daemon answers with frames."""
    client, connect = _client([pack_state_frame(HEAD, ANTENNAS, _pose())])
    try:
        assert connect.call_args.args == ("ws://robot.local:8000/ws/sdk?state=binary",)
    finally:
        client.disconnect()


def test_the_client_reads_the_same_state_from_a_frame_as_from_json() -> None:
    """The getters' values and types do not depend on the state's form."""
    joints, pose = state_messages(HEAD, ANTENNAS, _pose())
    from_frame, _ = _client([pack_state_frame(HEAD, ANTENNAS, _pose())])
    # A daemon that does not know the query sends the two JSON messages.
    from_json, _ = _client([joints.model_dump_json(), pose.model_dump_json()])
    try:
        assert from_frame.get_current_joints() == from_json.get_current_joints()
        assert from_frame.get_current_joints() == (HEAD, ANTENNAS)
        for values in from_frame.get_current_joints():
            assert type(values) is list
            assert all(type(value) is float for value in values)
        # Each call gives the caller lists of its own.
        assert (
            from_frame.get_current_joints()[0] is not from_frame.get_current_joints()[0]
        )

        framed, parsed = (
            from_frame.get_current_head_pose(),
            from_json.get_current_head_pose(),
        )
        assert framed.shape == parsed.shape == (4, 4)
        assert framed.dtype == parsed.dtype == np.float64
        assert np.array_equal(framed, parsed) and np.array_equal(framed, _pose())
        assert framed.flags.writeable

        # A frame is a sign of life as a JSON message is.
        assert from_frame._heartbeat.is_set() and from_json._heartbeat.is_set()
    finally:
        from_frame.disconnect()
        from_json.disconnect()


def test_the_client_skips_a_binary_frame_it_does_not_know() -> None:
    """An unknown binary frame neither ends the receive loop nor sets a state."""
    client, _ = _client([b"\xff\x00\x01", pack_state_frame(HEAD, ANTENNAS, _pose())])
    try:
        assert client.get_current_joints() == (HEAD, ANTENNAS)
    finally:
        client.disconnect()


def test_the_frame_module_is_the_one_both_sides_use() -> None:
    """Server and client share one definition of the frame and the query."""
    assert ws_server.pack_state_frame is state_frame.pack_state_frame
    assert ws_client.unpack_state_frame is state_frame.unpack_state_frame
    assert ws_server.STATE_QUERY == ws_client.STATE_QUERY == "state"
    assert ws_server.STATE_BINARY == ws_client.STATE_BINARY == "binary"
