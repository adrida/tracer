"""Continue training surrogates from the weights of the previous fit.

A surrogate that continues has already learned from earlier rows. Drawing a new
random split at each fit would put some of those rows in the validation,
calibration or certification partition, and the agreement measured there would
be inflated. Warm started fits therefore give every trace one role derived from
its identity: a row keeps its role however much the trace set grows.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import joblib
import numpy as np
from sklearn.metrics import f1_score

CHECKPOINT_FILE = "checkpoint.joblib"

TRAIN, VALIDATION, CALIBRATION, CERTIFICATION = "train", "val", "cal", "cert"
# Shares of the development rows, the same as the random split of a cold fit.
DEVELOPMENT_SHARES = {TRAIN: 0.6, VALIDATION: 0.2, CALIBRATION: 0.2}

MAX_EPOCHS = 40
PATIENCE = 5


@dataclass(frozen=True)
class Checkpoint:
    """Surrogates that can continue training, with what makes continuing them valid."""

    label_space: List[str]
    embedding_dim: int
    seed: int
    certification_fraction: float
    models: Dict[str, Any]

    def continues(self, other: "Checkpoint") -> bool:
        """Whether both fits give rows the same roles, labels the same ids and vectors the same width."""
        return (self.label_space == other.label_space
                and self.embedding_dim == other.embedding_dim
                and self.seed == other.seed
                and self.certification_fraction == other.certification_fraction)


def _position(identity: str, seed: int) -> float:
    """Uniform position in [0, 1) that depends only on the trace and the seed."""
    digest = hashlib.blake2b(f"{seed}:{identity}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2 ** 64


def assign_roles(records: Iterable[Any], certification_fraction: float, seed: int) -> np.ndarray:
    """Give each trace a permanent role from its id, or from its input text when it has no id."""
    at = np.array([_position(r.trace_id if r.trace_id is not None else r.input_text, seed)
                   for r in records], dtype=float)
    development = (at - certification_fraction) / (1 - certification_fraction)
    validation_from = DEVELOPMENT_SHARES[TRAIN]
    calibration_from = validation_from + DEVELOPMENT_SHARES[VALIDATION]
    return np.select(
        [development < 0, development < validation_from, development < calibration_from],
        [CERTIFICATION, TRAIN, VALIDATION], default=CALIBRATION)


def _final_estimator(clf):
    return clf.steps[-1][1] if hasattr(clf, "steps") else clf


def can_continue(clf) -> bool:
    """Whether the estimator supports incremental training."""
    return hasattr(_final_estimator(clf), "partial_fit")


def knows_labels(clf, y_train) -> bool:
    """Whether every training label was among those the surrogate learned. Its output layer is fixed."""
    return bool(np.isin(np.unique(y_train), clf.classes_).all())


def continue_training(clf, X_train, y_train, X_val, y_val):
    """Train a copy of `clf` further and return its best epoch on the validation rows.

    The preprocessing steps keep the statistics they were fitted with, since
    the weights were learned on inputs scaled that way. Epoch 0 is the
    checkpoint itself, so continuing cannot lower the validation score.
    """
    current = copy.deepcopy(clf)
    estimator = _final_estimator(current)
    if getattr(estimator, "early_stopping", False):
        # scikit-learn rejects partial_fit with its own early stopping, which
        # would also hold out rows the checkpoint has already learned.
        estimator.set_params(early_stopping=False)
        # Training with early stopping leaves no best loss to compare with.
        estimator.best_loss_ = np.inf
    X = current[:-1].transform(X_train) if hasattr(current, "steps") else X_train

    def score():
        return f1_score(y_val, current.predict(X_val), average="macro", zero_division=0)

    best, best_score, stale = copy.deepcopy(current), score(), 0
    for _ in range(MAX_EPOCHS):
        estimator.partial_fit(X, y_train)
        epoch_score = score()
        if epoch_score > best_score:
            best, best_score, stale = copy.deepcopy(current), epoch_score, 0
            continue
        stale += 1
        if stale == PATIENCE:
            break
    return best


def load_checkpoint(artifact_dir: Path) -> Optional[Checkpoint]:
    path = Path(artifact_dir) / CHECKPOINT_FILE
    return Checkpoint(**joblib.load(path)) if path.exists() else None


def save_checkpoint(artifact_dir: Path, checkpoint: Checkpoint) -> None:
    joblib.dump(vars(checkpoint), Path(artifact_dir) / CHECKPOINT_FILE)


def role_rows(roles: Sequence[str], role: str) -> np.ndarray:
    return np.flatnonzero(np.asarray(roles) == role)
