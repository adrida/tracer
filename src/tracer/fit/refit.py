"""When a refit is worth running, and which surrogates it trains.

A fit sweeps the whole zoo. On a trace set that hardly grew since the last
one, that sweep returns nearly the same policy at the full price. A
`RefitPolicy` sets how much growth justifies refitting the few surrogates that
led the last sweep, and how much justifies sweeping the whole zoo again, since
the best model family can change with the amount of data.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

STATE_FILE = "refit_state.json"

SKIP = "skip"
FINALISTS = "finalists"
SWEEP = "sweep"


@dataclass(frozen=True)
class RefitPolicy:
    """Growth of the trace set, as a fraction, that justifies each kind of refit."""

    # Growth since the last fit that refits the finalists of the last sweep.
    finalists_growth: float = 0.05
    # Growth since the last sweep that sweeps the whole zoo again.
    sweep_growth: float = 0.50
    # Age of the last fit that refits the finalists whatever the growth. None disables it.
    max_age_days: Optional[float] = 30
    # Number of surrogates kept from the last sweep.
    n_finalists: int = 2

    def __post_init__(self) -> None:
        if self.finalists_growth < 0:
            raise ValueError(f"finalists_growth must be >= 0, got {self.finalists_growth}")
        if self.sweep_growth < self.finalists_growth:
            raise ValueError("sweep_growth must be >= finalists_growth")
        if self.max_age_days is not None and self.max_age_days <= 0:
            raise ValueError(f"max_age_days must be > 0 or None, got {self.max_age_days}")
        if self.n_finalists < 1:
            raise ValueError(f"n_finalists must be >= 1, got {self.n_finalists}")


@dataclass(frozen=True)
class RefitPlan:
    """Decision of `plan_refit()`. Pass it to `fit()` or `update()` unless its mode is "skip"."""

    mode: str
    n_traces: int
    reason: str
    # Surrogates to train. Empty means the whole zoo.
    candidates: Tuple[str, ...] = ()


@dataclass(frozen=True)
class RefitState:
    """What the next `plan_refit()` needs to know about the fits behind an artifact."""

    fit_n_traces: int
    fit_at: str
    sweep_n_traces: int
    sweep_at: str
    # Surrogates of the last sweep, best first.
    ranking: Tuple[str, ...]


def load_state(artifact_dir: Path) -> Optional[RefitState]:
    path = Path(artifact_dir) / STATE_FILE
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return RefitState(**{**payload, "ranking": tuple(payload["ranking"])})


def record_fit(artifact_dir: Path, n_traces: int, ranking: Iterable[str], swept: bool,
               now: Optional[datetime] = None) -> RefitState:
    """Write the state left by a completed fit.

    A fit of the finalists keeps the ranking and the date of the sweep that
    chose them. The outcome of the final check is not recorded, so it cannot
    influence which surrogates the next fit trains.
    """
    at = (now or datetime.now(timezone.utc)).isoformat()
    previous = None if swept else load_state(artifact_dir)
    state = RefitState(
        fit_n_traces=n_traces, fit_at=at,
        sweep_n_traces=previous.sweep_n_traces if previous else n_traces,
        sweep_at=previous.sweep_at if previous else at,
        ranking=previous.ranking if previous else tuple(ranking))
    path = Path(artifact_dir) / STATE_FILE
    path.write_text(json.dumps(asdict(state), indent=2), encoding="utf-8")
    return state


def _grew_by(n_traces: int, since: int, growth: float) -> bool:
    return n_traces > since and n_traces >= since * (1 + growth)


def plan_refit(artifact_dir: Union[str, Path], n_traces: int,
               policy: Optional[RefitPolicy] = None,
               now: Optional[datetime] = None) -> RefitPlan:
    """Decide what a refit on `n_traces` traces should train.

    `n_traces` counts every trace available now. It may exceed the rows given
    to `fit()` when the caller samples them. Reads one small file, so it is
    cheap to call before loading any trace.
    """
    policy = policy or RefitPolicy()
    state = load_state(Path(artifact_dir))
    if state is None or not state.ranking:
        return RefitPlan(SWEEP, n_traces, "no sweep recorded")
    if _grew_by(n_traces, state.sweep_n_traces, policy.sweep_growth):
        return RefitPlan(SWEEP, n_traces, f"{state.sweep_n_traces} traces at the last sweep, {n_traces} now")

    finalists = state.ranking[:policy.n_finalists]
    if _grew_by(n_traces, state.fit_n_traces, policy.finalists_growth):
        return RefitPlan(FINALISTS, n_traces,
                         f"{state.fit_n_traces} traces at the last fit, {n_traces} now", finalists)
    age = (now or datetime.now(timezone.utc)) - datetime.fromisoformat(state.fit_at)
    if policy.max_age_days is not None and age >= timedelta(days=policy.max_age_days):
        return RefitPlan(FINALISTS, n_traces, f"last fit {age.days} days ago", finalists)
    return RefitPlan(SKIP, n_traces, f"{state.fit_n_traces} traces at the last fit, {n_traces} now")
