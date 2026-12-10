from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import threading
import time
from typing import Literal


AnalysisPhase = Literal["waiting_for_capacity", "queued", "running"]


class RunCancelled(Exception):
    """Internal control flow: the active run must publish no more state."""


@dataclass
class CancellationToken:
    _event: threading.Event = field(default_factory=threading.Event)

    _phase_lock: threading.Lock = field(default_factory=threading.Lock)
    _analysis: dict[str, AnalysisPhase | Literal["admitting"]] = field(default_factory=dict)
    _waiting_since: float | None = None
    _waited_seconds: float = 0.0

    def report_analysis(
        self, job_id: str, phase: AnalysisPhase | Literal["admitting"] | None, *, started_at: float | None = None,
    ) -> None:
        """Account for overlapping tool calls once, giving running work precedence."""
        with self._phase_lock:
            if phase is None:
                self._analysis.pop(job_id, None)
            else:
                self._analysis[job_id] = phase
            waiting = bool(self._analysis) and "running" not in self._analysis.values()
            now = time.monotonic()
            if waiting and self._waiting_since is None:
                self._waiting_since = now
            elif not waiting and self._waiting_since is not None:
                # The broker can start and finish a calculation between polls.
                end = now if started_at is None else min(now, started_at)
                self._waited_seconds += max(0.0, end - self._waiting_since)
                self._waiting_since = None

    @property
    def queue_wait_seconds(self) -> float:
        with self._phase_lock:
            ongoing = 0 if self._waiting_since is None else time.monotonic() - self._waiting_since
            return self._waited_seconds + ongoing

    @property
    def analysis_phase(self) -> AnalysisPhase | None:
        with self._phase_lock:
            if not self.cancelled:
                for phase in ("running", "queued", "waiting_for_capacity"):
                    if phase in self._analysis.values():
                        return phase
            return None

    def wait(self, seconds: float) -> None:
        if self._event.wait(seconds):
            self.raise_if_cancelled()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def cancel(self) -> None:
        self._event.set()

    def raise_if_cancelled(self) -> None:
        if self.cancelled:
            raise RunCancelled("The active run was cancelled.")


_ACTIVE_TOKEN: ContextVar[CancellationToken | None] = ContextVar(
    "report_agent_active_cancellation_token",
    default=None,
)


@contextmanager
def bind_cancellation(token: CancellationToken) -> Iterator[None]:
    reset = _ACTIVE_TOKEN.set(token)
    try:
        yield
    finally:
        _ACTIVE_TOKEN.reset(reset)


def cancellation_point() -> None:
    token = _ACTIVE_TOKEN.get()
    if token is not None:
        token.raise_if_cancelled()


def active_cancellation_token() -> CancellationToken | None:
    return _ACTIVE_TOKEN.get()
