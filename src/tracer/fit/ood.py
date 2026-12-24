"""Distance-based out-of-distribution (OOD) gate.

The final policy check estimates teacher agreement on held-out traffic from the
same distribution. It says nothing about inputs that
fall outside that distribution: an off-topic query, gibberish, a prompt-injection
string, or a different-domain item can still get a confident surrogate prediction
and slip through. This gate is the safety net: at fit time it measures how far
in-distribution training points sit from their neighbours, and at inference it
defers any query that lands further out than that, regardless of surrogate
confidence.

Mechanism (deliberately commodity): mean distance to the k nearest training
neighbours, with a 99.5th-percentile threshold taken globally and per predicted
label (global fallback for sparse labels). This is standard kNN-distance OOD
detection. It is intentionally NOT keyed on the partition cells, the cell
construction is out of scope here; this gate only needs the input embeddings and
the surrogate's predicted label.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class NeighbourIndex:
    """Distances from queries to their nearest reference embeddings, by exhaustive search.

    scikit-learn converts a float32 reference to float64 on every brute force
    query. Here the reference stays in float32, centred so that a shared offset
    of the embeddings costs no precision, and one matrix product finds the
    neighbours. Their distances are then computed in float64.
    """

    # Queries compared at once, which bounds the size of the distance matrix.
    BATCH = 256

    def __init__(self, reference: np.ndarray):
        reference = np.asarray(reference, dtype=np.float32)
        self._centre = reference.mean(axis=0, dtype=np.float64).astype(np.float32)
        self._reference = reference - self._centre
        self._squared_norms = np.einsum("ij,ij->i", self._reference, self._reference)

    def __len__(self) -> int:
        return len(self._reference)

    def distances(self, queries: np.ndarray, k: int) -> np.ndarray:
        """Euclidean distances to the `k` nearest references, ascending, one row per query."""
        queries = np.asarray(queries, dtype=np.float32) - self._centre
        batches = [self._batch_distances(queries[i:i + self.BATCH], k)
                   for i in range(0, len(queries), self.BATCH)]
        return np.concatenate(batches) if batches else np.zeros((0, k))

    def _batch_distances(self, queries: np.ndarray, k: int) -> np.ndarray:
        # The squared norm of the query is the same for every reference, so it
        # does not change which ones are nearest.
        closeness = self._squared_norms - 2 * (queries @ self._reference.T)
        nearest = np.argpartition(closeness, k - 1, axis=1)[:, :k]
        gaps = self._reference[nearest].astype(np.float64) - queries[:, None, :]
        return np.sort(np.sqrt(np.einsum("qkd,qkd->qk", gaps, gaps)), axis=1)


def fit_ood_gate(X_train: np.ndarray, pred_labels, k: int = 10,
                 quantile: float = 0.995) -> Optional[dict]:
    """Calibrate the OOD thresholds on the training embeddings.

    Returns a serialisable dict, or None if there is too little data to calibrate.
    pred_labels: the surrogate's predicted label (string) for each training row,
    used to key per-label thresholds (with a global fallback).
    """
    X_train = np.asarray(X_train, dtype=np.float32)
    n = len(X_train)
    if n < 20:
        return None
    k_eff = int(min(k, n - 1))
    d = NeighbourIndex(X_train).distances(X_train, k_eff + 1)
    mean_d = d[:, 1:].mean(axis=1)  # drop self (col 0)
    global_thr = float(np.quantile(mean_d, quantile))
    labels = np.asarray([str(l) for l in pred_labels])
    per_label: dict = {}
    for lab in np.unique(labels):
        m = labels == lab
        if int(m.sum()) >= 10:
            per_label[str(lab)] = float(np.quantile(mean_d[m], quantile))
    return {"k": k_eff, "quantile": float(quantile),
            "global_thr": global_thr, "per_label_thr": per_label}


def ood_mask(X_query: np.ndarray, X_train: np.ndarray, query_labels, gate, *,
             index: Optional[NeighbourIndex] = None) -> np.ndarray:
    """Boolean array, True where a query is out-of-distribution (should defer).

    Uses the same mean-k-NN-distance rule the gate was calibrated with, comparing
    against the per-predicted-label threshold (global fallback). `index` holds
    the training embeddings of a caller that queries repeatedly, and replaces
    `X_train`."""
    X_query = np.asarray(X_query, dtype=np.float32)
    if index is None and X_train is not None and len(X_train):
        index = NeighbourIndex(X_train)
    if gate is None or index is None or len(X_query) == 0:
        return np.zeros(len(X_query), dtype=bool)
    k = int(min(gate.get("k", 10), len(index)))
    if k < 1:
        return np.zeros(len(X_query), dtype=bool)
    mean_d = index.distances(X_query, k).mean(axis=1)
    per = gate.get("per_label_thr", {})
    g = float(gate.get("global_thr", np.inf))
    # Use the looser of the per-label and global thresholds: a safety net should
    # only defer clearly-far inputs, so per-label may loosen the bar for labels
    # with a naturally wide neighbourhood but never tighten it below global
    # (which would over-defer in-distribution traffic that merely phrases things
    # differently from the training sample).
    thr = np.array([max(float(per.get(str(l), g)), g) for l in query_labels], dtype=float)
    return mean_d > thr
