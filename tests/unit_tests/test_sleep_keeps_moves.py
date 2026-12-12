"""A sleep waits for the move running and keeps the robot's moves until it rests.

A daemon stopping with goto_sleep had its sleep's gotos refused while another
client's move ran in another thread ("another move is running"), then turned
the motors off with the head up, which fell.
"""

import asyncio
import logging
import threading
import time
from typing import Callable

import numpy as np
import pytest

from reachy_mini.daemon.backend.mockup_sim.backend import MockupSimBackend
from reachy_mini.motion.move import Move


class _RecordingMove(Move):
    """Antennas moving for `duration` seconds, the times they were evaluated at kept."""

    def __init__(self, duration: float) -> None:
        self._duration = duration
        self.evaluated_at: list[float] = []

    @property
    def duration(self) -> float:
        return self._duration

    def evaluate(
        self, t: float
    ) -> tuple[np.ndarray | None, np.ndarray | None, float | None]:
        self.evaluated_at.append(t)
        return None, np.array([0.0, 0.0]), None

    @property
    def ended(self) -> bool:
        return bool(self.evaluated_at) and self.evaluated_at[-1] == self._duration


def _play_in_thread(backend: MockupSimBackend, move: Move) -> threading.Thread:
    """Play `move` on its own event loop in another thread, as a client's move is."""
    thread = threading.Thread(
        target=lambda: asyncio.run(backend.play_move(move)), daemon=True
    )
    thread.start()
    return thread


async def _until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        await asyncio.sleep(0.005)


@pytest.mark.asyncio
async def test_a_sleep_waits_for_the_move_running_in_another_thread() -> None:
    backend = MockupSimBackend(use_audio=False)
    running = _RecordingMove(0.3)
    thread = _play_in_thread(backend, running)
    await _until(lambda: backend.is_move_running)

    own = _RecordingMove(0.05)
    async with backend._moves_kept_for_sleep(wait_s=2.0):
        # The move ended on its own, not cut short.
        assert running.ended
        await backend.play_move(own)

    thread.join(1.0)
    # The sleep's own move was not refused.
    assert own.ended
    assert not backend.is_move_running


@pytest.mark.asyncio
async def test_no_other_move_starts_while_the_sleep_keeps_them(
    caplog: pytest.LogCaptureFixture,
) -> None:
    backend = MockupSimBackend(use_audio=False)
    caplog.set_level(logging.WARNING)

    async with backend._moves_kept_for_sleep(wait_s=1.0):
        from_thread = _RecordingMove(0.1)
        _play_in_thread(backend, from_thread).join(2.0)
        # Another task on the sleep's own loop is refused too.
        from_task = _RecordingMove(0.1)
        await asyncio.create_task(backend.play_move(from_task))
        own = _RecordingMove(0.05)
        await backend.play_move(own)

    assert from_thread.evaluated_at == []
    assert from_task.evaluated_at == []
    assert own.ended
    refused = [r for r in caplog.records if "going to sleep" in r.getMessage()]
    assert len(refused) == 2
    # After the sleep moves start again.
    after = _RecordingMove(0.05)
    await backend.play_move(after)
    assert after.ended


@pytest.mark.asyncio
async def test_a_move_longer_than_the_sleep_lets_run_is_cut_short() -> None:
    backend = MockupSimBackend(use_audio=False)
    long = _RecordingMove(5.0)
    thread = _play_in_thread(backend, long)
    await _until(lambda: backend.is_move_running)

    started = time.monotonic()
    async with backend._moves_kept_for_sleep(wait_s=0.2):
        waited = time.monotonic() - started
        assert not backend.is_move_running

    thread.join(1.0)
    assert not thread.is_alive()
    assert 0.15 <= waited < 1.0
    assert long.evaluated_at[-1] < 1.0


@pytest.mark.asyncio
async def test_goto_sleep_lays_the_head_down_once_the_running_move_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = MockupSimBackend(use_audio=False)
    # The head up, as after waking (the mock-up's control loop does not run).
    backend.current_head_pose = backend.INIT_HEAD_POSE.copy()
    running = _RecordingMove(0.3)
    thread = _play_in_thread(backend, running)
    await _until(lambda: backend.is_move_running)
    gotos: list[tuple[bool, bool]] = []

    async def goto_target(*_args: object, **_kwargs: object) -> None:
        # Whether the move had ended, and whether the sleep keeps the moves.
        gotos.append((running.ended, backend._sleep_task is asyncio.current_task()))

    monkeypatch.setattr(backend, "goto_target", goto_target)

    await backend.goto_sleep()

    thread.join(1.0)
    assert gotos
    assert all(ended and kept for ended, kept in gotos)
    assert backend._sleep_task is None
