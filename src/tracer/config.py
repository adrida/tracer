"""Configuration for TRACER fit and routing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class EmbeddingConfig:
    backend: str = "precomputed"
    model: Optional[str] = None
    endpoint_url: Optional[str] = None
    batch_size: int = 128
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {self.batch_size}")


@dataclass
class FitConfig:
    target_teacher_agreement: float = 0.90
    frontier_targets: Tuple[float, ...] = (0.85, 0.90, 0.95)
    min_deploy_coverage: float = 0.05
    max_fit_labels: int = 8_000
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    seed: int = 42
    # This partition is reserved before fitting or candidate selection. The
    # final, fixed serving policy is checked once with a one-sided bound.
    certification_fraction: float = 0.20
    certification_alpha: float = 0.10
    # Emit per-candidate + per-stage progress to stderr during fit. Disable
    # for quiet notebook / CI runs.
    verbose: bool = True
    # Candidate surrogate model names to skip during the sweep (e.g. ("gbt",)
    # on large multi-class datasets where sklearn's GradientBoosting dominates
    # wall-time: we have seen 1000× slowdowns vs the next slowest candidate
    # on ~3k × 22-class embedding inputs). See `tracer.fit.surrogate._candidates`
    # for the full set of names.
    skip_candidates: Tuple[str, ...] = ()
    # Continue the incremental surrogates (sgd_log, mlp_1h, mlp_2h) from the
    # weights saved by the previous fit in the artifact directory. Every trace
    # then keeps one role for good, derived from its id, so that no surrogate is
    # validated, calibrated or certified on a row it has learned.
    warm_start: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.target_teacher_agreement <= 1.0:
            raise ValueError(
                "target_teacher_agreement must be in (0, 1], got "
                f"{self.target_teacher_agreement}")
        if not self.frontier_targets:
            raise ValueError("frontier_targets must not be empty")
        for t in self.frontier_targets:
            if not 0.0 < t <= 1.0:
                raise ValueError(
                    f"frontier_targets values must be in (0, 1], got {t}")
        if not 0.0 <= self.min_deploy_coverage <= 1.0:
            raise ValueError(
                "min_deploy_coverage must be in [0, 1], got "
                f"{self.min_deploy_coverage}")
        if self.max_fit_labels <= 0:
            raise ValueError(f"max_fit_labels must be > 0, got {self.max_fit_labels}")
        if not 0.0 < self.certification_fraction < 1.0:
            raise ValueError("certification_fraction must be in (0, 1)")
        if not 0.0 < self.certification_alpha < 1.0:
            raise ValueError("certification_alpha must be in (0, 1)")
