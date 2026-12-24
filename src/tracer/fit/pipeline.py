"""Candidate construction and threshold selection on development data.

Three candidate families: global, l2d, rsb.
Acceptor features: top1-prob, top2-prob, margin, normalized-entropy.
Threshold calibration: sweep all unique scores, pick max coverage >= target TA.
"""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tracer.fit.checkpoint import CALIBRATION, DEVELOPMENT_SHARES, TRAIN, VALIDATION, role_rows
from tracer.fit.surrogate import TrainedSurrogate, best_surrogate, train_candidates


LogFn = Callable[[str], None]


def _noop_log(_msg: str) -> None:
    pass


def _cp_lower(k: int, n: int, alpha: float) -> float:
    """Exact (Clopper-Pearson) lower confidence bound on a binomial rate.

    Used to gate deployment on a held-out lower bound rather than a point estimate, so
    a small or lucky accepted set cannot 'scrape' the target agreement.
    """
    if n == 0 or k == 0:
        return 0.0
    from scipy.stats import beta as _beta  # ships with scikit-learn
    if k == n:
        return float(_beta.ppf(alpha, n, 1))
    return float(_beta.ppf(alpha, k, n - k + 1))


def _holdout_indices(y: np.ndarray, frac: float = 0.5, seed: int = 42):
    """Stratified split of sample indices into (selection, verification) halves."""
    rng = np.random.RandomState(seed)
    sel, ver = [], []
    for cls in np.unique(y):
        ci = rng.permutation(np.where(y == cls)[0])
        cut = max(1, int(round(frac * len(ci)))) if len(ci) > 1 else len(ci)
        sel.extend(ci[:cut].tolist())
        ver.extend(ci[cut:].tolist())
    return np.array(sorted(sel), dtype=int), np.array(sorted(ver), dtype=int)


def _split_buffer(X: np.ndarray, y: np.ndarray, seed: int = 42):
    """Stratified train / val / cal split with fallback for tiny classes."""
    rng = np.random.RandomState(seed)
    train_idx, val_idx, cal_idx = [], [], []

    for cls in np.unique(y):
        ci = np.where(y == cls)[0]
        ci = rng.permutation(ci)
        n = len(ci)
        if n == 1:
            train_idx.extend(ci.tolist()); continue
        if n == 2:
            train_idx.append(int(ci[0])); cal_idx.append(int(ci[1])); continue
        if n == 3:
            train_idx.append(int(ci[0])); val_idx.append(int(ci[1]))
            cal_idx.append(int(ci[2])); continue
        nv = max(1, int(round(0.2 * n)))
        nc = max(1, int(round(0.2 * n)))
        if nv + nc >= n:
            nv, nc = 1, 1
        nt = n - nv - nc
        train_idx.extend(ci[:nt].tolist())
        val_idx.extend(ci[nt:nt + nv].tolist())
        cal_idx.extend(ci[nt + nv:].tolist())

    train_idx = np.array(sorted(train_idx), dtype=int)
    val_idx = np.array(sorted(val_idx), dtype=int)
    cal_idx = np.array(sorted(cal_idx), dtype=int)
    return {
        "X_train": X[train_idx], "y_train": y[train_idx],
        "X_val": X[val_idx], "y_val": y[val_idx],
        "X_cal": X[cal_idx], "y_cal": y[cal_idx],
        "n_fit": len(X),
    }


def _subsample(X, y, max_n, seed=42):
    if len(X) <= max_n:
        return X, y
    rng = np.random.RandomState(seed)
    keep = []
    classes = np.unique(y)
    per_cls = max(1, max_n // len(classes))
    for cls in classes:
        ci = np.where(y == cls)[0]
        keep.extend(rng.choice(ci, size=min(len(ci), per_cls), replace=False).tolist())
    keep = np.array(sorted(keep), dtype=int)
    return X[keep], y[keep]


def _split_by_role(X, y, roles, max_n, seed=42):
    """Split rows whose role is already set, drawing at most `max_n` of them."""
    split, n_fit = {}, 0
    for role in (TRAIN, VALIDATION, CALIBRATION):
        rows = role_rows(roles, role)
        limit = max(1, int(round(DEVELOPMENT_SHARES[role] * max_n)))
        split[f"X_{role}"], split[f"y_{role}"] = _subsample(X[rows], y[rows], limit, seed=seed)
        n_fit += len(split[f"y_{role}"])
    return {**split, "n_fit": n_fit}


class SurrogateSweeps:
    """Runs the surrogate sweeps of one fit and keeps what they learned.

    The first stage of every pipeline family trains on the same split, so its
    sweep runs once and is shared by the families and by the targets.
    """

    def __init__(self, skip: Iterable[str] = (), seed: int = 42, only: Iterable[str] = (),
                 resume: Optional[Mapping[str, Any]] = None):
        self.skip, self.only, self._seed = tuple(skip), tuple(only), seed
        self._resume = resume or {}
        self._first: Optional[tuple] = None
        self.first_stage: List[TrainedSurrogate] = []
        self._winners: List[str] = []

    @property
    def resumes(self) -> bool:
        return bool(self._resume)

    def search_first(self, split: dict, on_candidate=None):
        """Best surrogate on the shared split. Trains only on the first call."""
        if self._first is None:
            self.first_stage = train_candidates(
                split["X_train"], split["y_train"], split["X_val"], split["y_val"],
                on_candidate=on_candidate, skip=self.skip, seed=self._seed,
                only=self.only, resume=self._resume)
            self._first = self._best(self.first_stage)
        return self._first

    def search_residual(self, X_train, y_train, X_val, y_val, on_candidate=None):
        """Best surrogate on the rows an earlier stage deferred.

        Those rows change with the earlier stage, so this sweep starts from scratch.
        """
        return self._best(train_candidates(
            X_train, y_train, X_val, y_val, on_candidate=on_candidate,
            skip=self.skip, seed=self._seed, only=self.only))

    def _best(self, trained: List[TrainedSurrogate]):
        clf, name, metrics = best_surrogate(trained)
        if name is not None:
            self._winners.append(name)
        return clf, name, metrics

    def ranking(self) -> List[str]:
        """Candidate names: the winner of each sweep, then the first stage by validation F1."""
        by_f1 = sorted(self.first_stage, key=lambda t: -t.metrics["teacher_f1"])
        return list(dict.fromkeys([*self._winners, *(t.name for t in by_f1)]))


def _accept_features(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    # Guard against NaN/inf probabilities from degenerate surrogates (the cause
    # of the acceptor-fit crash on pathological datasets).
    probs = np.where(np.isfinite(probs), probs, 0.0)
    sorted_p = -np.sort(-probs, axis=1)
    top1 = sorted_p[:, 0]
    top2 = sorted_p[:, 1] if probs.shape[1] > 1 else np.zeros(len(probs))
    margin = top1 - top2
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1)
    if probs.shape[1] > 1:
        entropy = entropy / np.log(probs.shape[1])
    else:
        entropy = np.zeros(len(probs))
    return np.column_stack([top1, top2, margin, entropy])


def _fit_acceptor(probs, y_pred, y_teacher, seed=42):
    correct = (y_pred == y_teacher).astype(int)
    feats = _accept_features(probs)
    ok = np.isfinite(feats).all(axis=1)
    feats, correct = feats[ok], correct[ok]
    if len(correct) == 0 or len(np.unique(correct)) < 2:
        return None
    clf = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)),
    ])
    clf.fit(feats, correct)
    return clf


def _accept_scores(acceptor, probs):
    if acceptor is None:
        return probs.max(axis=1)
    return acceptor.predict_proba(_accept_features(probs))[:, 1]


def _calibrate_threshold(scores, preds, y_teacher, target_ta, alpha=0.1, min_accept=10,
                         seed=42):
    """Select a threshold using development agreement and bound diagnostics.

    Selection searches thresholds and may reuse the internal verification
    slice. These diagnostics are not a post-selection confidence guarantee.
    Public fit() checks the final policy, including OOD, once on a separate
    untouched partition via certify_policy().
    """
    n = len(scores)
    holdout = False
    if n >= 40:
        s_idx, v_idx = _holdout_indices(y_teacher, 0.7, seed=seed)
        if len(s_idx) >= 20 and len(v_idx) >= 12:
            holdout = True
    if not holdout:
        # Too little data to hold out: single-set CP lower-bound gate over all rows.
        for t in np.unique(np.sort(scores)):
            acc = scores >= t
            n_acc = int(acc.sum())
            if n_acc < min_accept:
                continue
            k_acc = int((preds[acc] == y_teacher[acc]).sum())
            if _cp_lower(k_acc, n_acc, alpha) >= target_ta:
                # Thresholds are ascending: the first eligible set has maximum coverage.
                return {"threshold": float(t), "teacher_agreement": float(k_acc / n_acc),
                        "teacher_agreement_lower": float(_cp_lower(k_acc, n_acc, alpha)),
                        "coverage": float(acc.mean()), "holdout": False}
        return None

    s_sel, p_sel, y_sel = scores[s_idx], preds[s_idx], y_teacher[s_idx]
    s_ver, p_ver, y_ver = scores[v_idx], preds[v_idx], y_teacher[v_idx]

    candidates = []
    for t in np.unique(np.sort(s_sel)):
        acc = s_sel >= t
        n_acc = int(acc.sum())
        if n_acc < min_accept:
            continue
        k_acc = int((p_sel[acc] == y_sel[acc]).sum())
        if _cp_lower(k_acc, n_acc, alpha) < target_ta:
            continue
        candidates.append((float(acc.mean()), float(t)))
    if not candidates:
        return None
    candidates.sort(reverse=True)  # highest coverage (lowest threshold) first

    for _cov, t in candidates:
        acc_v = s_ver >= t
        n_v = int(acc_v.sum())
        if n_v < min_accept:
            continue
        k_v = int((p_ver[acc_v] == y_ver[acc_v]).sum())
        if (k_v / n_v) < target_ta:                  # held-out generalisation check
            continue
        # Report the CP lower bound on the full accepted set (all calibration rows
        # at this threshold) as the deployable lower bound.
        acc_all = scores >= t
        n_all = int(acc_all.sum())
        k_all = int((preds[acc_all] == y_teacher[acc_all]).sum())
        lower_all = _cp_lower(k_all, n_all, alpha)
        if lower_all < target_ta:
            continue
        return {"threshold": float(t),
                "teacher_agreement": float(k_all / n_all),
                "teacher_agreement_lower": float(lower_all),
                "coverage": float(acc_all.mean()),
                "holdout": holdout}
    return None


def _predict(clf, X):
    probs = clf.predict_proba(X)
    # A residual stage may only have seen a subset of the global label ids.
    preds = np.take(clf.classes_, probs.argmax(axis=1)).astype(int)
    return preds, probs


def build_global(split, target_ta, alpha: float = 0.1, log: Optional[LogFn] = None,
                 skip: Iterable[str] = (), seed=42, sweeps: Optional[SurrogateSweeps] = None):
    """Select an accept-all candidate using a development bound diagnostic.

    Final deployment certification is separate from this candidate sweep.
    """
    log = log or _noop_log
    if len(np.unique(split["y_train"])) < 2 or len(split["X_val"]) == 0:
        return {"method": "global", "stages": [], "summary": {"status": "insufficient_data", "coverage_cal_total": 0.0}}

    t0 = time.perf_counter()
    log(f"  build_global: surrogate sweep on {len(split['X_train'])} train / {len(split['X_val'])} val")
    sweeps = sweeps or SurrogateSweeps(skip=skip, seed=seed)
    clf, name, val_m = sweeps.search_first(split, on_candidate=_candidate_log(log))
    if clf is None:
        log("  build_global: all surrogate candidates failed (no model trained)")
        return {"method": "global", "stages": [], "summary": {
            "status": "no_stage", "coverage_cal_total": 0.0}}
    log(f"  build_global: surrogate done in {time.perf_counter()-t0:.1f}s  best={name} f1={val_m['teacher_f1']:.3f}")
    preds_cal = clf.predict(split["X_cal"])
    n_cal = len(preds_cal)
    k_cal = int((preds_cal == split["y_cal"]).sum()) if n_cal else 0
    ta_cal = float(k_cal / n_cal) if n_cal else 0.0
    ta_lower = _cp_lower(k_cal, n_cal, alpha)
    if ta_lower < target_ta:
        return {"method": "global", "stages": [], "summary": {
            "status": "below_target", "model_name": name,
            "val_teacher_f1": val_m["teacher_f1"],
            "teacher_agreement_cal_total": ta_cal,
            "teacher_agreement_lower_cal_total": ta_lower, "coverage_cal_total": 0.0}}

    stage = {"stage_name": "global", "model_name": name, "clf": clf,
             "accept_all": True, "teacher_agreement_cal": ta_cal,
             "teacher_agreement_lower_cal": ta_lower, "coverage_cal": 1.0,
             "val_teacher_f1": val_m["teacher_f1"]}
    return {"method": "global", "stages": [stage], "summary": {
        "status": "ok", "method": "global", "model_name": name, "n_stages": 1,
        "target_teacher_agreement": float(target_ta),
        "teacher_agreement_cal_total": ta_cal,
        "teacher_agreement_lower_cal_total": ta_lower, "coverage_cal_total": 1.0,
        "val_teacher_f1": val_m["teacher_f1"], "n_train_labels": split["n_fit"]}}


def _candidate_log(log: LogFn) -> Callable[..., None]:
    """Adapter: turn a per-candidate callback into a log line."""
    def _cb(name: str, val_f1: float, elapsed: Optional[float] = None) -> None:
        if elapsed is None:
            log(f"    [{name:<12}]  f1={val_f1:.3f}")
        else:
            log(f"    [{elapsed:>5.1f}s]  {name:<12}  f1={val_f1:.3f}")
    return _cb


def _build_accepting_stage(X_tr, y_tr, X_val, y_val, X_cal, y_cal, target_ta, stage_name,
                           search, alpha: float = 0.1, log: Optional[LogFn] = None, seed=42):
    """One surrogate with its acceptor. `search(on_candidate=...)` returns the surrogate to use."""
    log = log or _noop_log
    if len(np.unique(y_tr)) < 2 or len(X_val) == 0 or len(X_cal) == 0:
        return None
    t0 = time.perf_counter()
    log(f"  {stage_name}: surrogate sweep on {len(X_tr)} train / {len(X_val)} val")
    clf, name, val_m = search(on_candidate=_candidate_log(log))
    if clf is None:
        log(f"  {stage_name}: all surrogate candidates failed (no model trained)")
        return None
    log(f"  {stage_name}: surrogate done in {time.perf_counter()-t0:.1f}s  best={name} f1={val_m['teacher_f1']:.3f}")
    preds_val, probs_val = _predict(clf, X_val)
    preds_cal, probs_cal = _predict(clf, X_cal)
    acceptor = _fit_acceptor(probs_val, preds_val, y_val, seed=seed)
    scores_cal = _accept_scores(acceptor, probs_cal)
    ti = _calibrate_threshold(scores_cal, preds_cal, y_cal, target_ta, alpha, seed=seed)
    if ti is None:
        return None
    return {"stage_name": stage_name, "model_name": name, "clf": clf,
            "acceptor": acceptor, "accept_all": False, "threshold": ti["threshold"],
            "score_name": "predicted_teacher_match" if acceptor else "max_prob",
            "teacher_agreement_cal": ti["teacher_agreement"],
            "teacher_agreement_lower_cal": ti["teacher_agreement_lower"],
            "coverage_cal": ti["coverage"],
            "holdout_verified": ti["holdout"],
            "val_teacher_f1": val_m["teacher_f1"],
            "val_teacher_acc": val_m["teacher_acc"]}


def build_l2d(split, target_ta, alpha: float = 0.1, log: Optional[LogFn] = None,
              skip: Iterable[str] = (), seed=42, sweeps: Optional[SurrogateSweeps] = None):
    """L2D: surrogate + acceptor-gated deferral."""
    log = log or _noop_log
    sweeps = sweeps or SurrogateSweeps(skip=skip, seed=seed)
    log(f"build_l2d: target_TA={target_ta:.2f}")
    s1 = _build_accepting_stage(
        split["X_train"], split["y_train"], split["X_val"], split["y_val"],
        split["X_cal"], split["y_cal"], target_ta, "stage_1",
        search=partial(sweeps.search_first, split), alpha=alpha, log=log, seed=seed)
    if s1 is None:
        return {"method": "l2d", "stages": [], "summary": {"status": "no_stage", "coverage_cal_total": 0.0}}
    stages = [s1]
    summary = _pipeline_cal_summary("l2d", stages, split["X_cal"], split["y_cal"])
    summary["target_teacher_agreement"] = float(target_ta)
    summary["stage_1"] = {"model_name": s1["model_name"], "coverage_cal": s1["coverage_cal"],
                          "teacher_agreement_cal": s1["teacher_agreement_cal"],
                          "val_teacher_f1": s1["val_teacher_f1"]}
    summary["n_train_labels"] = split["n_fit"]
    return {"method": "l2d", "stages": stages, "summary": summary}


def build_rsb(split, target_ta, alpha: float = 0.1, log: Optional[LogFn] = None,
              skip: Iterable[str] = (), seed=42, sweeps: Optional[SurrogateSweeps] = None):
    """RSB: residual two-stage cascade."""
    log = log or _noop_log
    sweeps = sweeps or SurrogateSweeps(skip=skip, seed=seed)
    log(f"build_rsb: target_TA={target_ta:.2f}")
    s1 = _build_accepting_stage(
        split["X_train"], split["y_train"], split["X_val"], split["y_val"],
        split["X_cal"], split["y_cal"], target_ta, "stage_1",
        search=partial(sweeps.search_first, split), alpha=alpha, log=log, seed=seed)
    if s1 is None:
        return {"method": "rsb", "stages": [], "summary": {"status": "no_stage", "coverage_cal_total": 0.0}}
    stages = [s1]

    _, accept_tr, _ = apply_stage(s1, split["X_train"])
    _, accept_val, _ = apply_stage(s1, split["X_val"])
    _, accept_cal, _ = apply_stage(s1, split["X_cal"])
    rej_tr, rej_val, rej_cal = ~accept_tr, ~accept_val, ~accept_cal

    if (rej_tr.sum() >= 50 and rej_val.sum() >= 20 and rej_cal.sum() >= 20
            and len(np.unique(split["y_train"][rej_tr])) >= 2):
        residual = (split["X_train"][rej_tr], split["y_train"][rej_tr],
                    split["X_val"][rej_val], split["y_val"][rej_val])
        s2 = _build_accepting_stage(
            *residual, split["X_cal"][rej_cal], split["y_cal"][rej_cal],
            target_ta, "stage_2",
            search=partial(sweeps.search_residual, *residual), alpha=alpha, log=log, seed=seed)
        if s2 is not None:
            stages.append(s2)

    summary = _pipeline_cal_summary("rsb", stages, split["X_cal"], split["y_cal"])
    summary["target_teacher_agreement"] = float(target_ta)
    summary["stage_1"] = {"model_name": s1["model_name"], "coverage_cal": s1["coverage_cal"],
                          "teacher_agreement_cal": s1["teacher_agreement_cal"],
                          "val_teacher_f1": s1["val_teacher_f1"]}
    if len(stages) == 2:
        summary["stage_2"] = {"model_name": stages[1]["model_name"],
                              "coverage_cal": stages[1]["coverage_cal"],
                              "teacher_agreement_cal": stages[1]["teacher_agreement_cal"],
                              "val_teacher_f1": stages[1]["val_teacher_f1"]}
    summary["n_train_labels"] = split["n_fit"]
    return {"method": "rsb", "stages": stages, "summary": summary}


def apply_stage(stage: dict, X: np.ndarray):
    """Apply a single stage: returns (preds, accept_mask, scores)."""
    preds, probs = _predict(stage["clf"], X)
    if stage.get("accept_all"):
        return preds, np.ones(len(X), dtype=bool), np.ones(len(X))
    scores = _accept_scores(stage.get("acceptor"), probs)
    accept = scores >= stage["threshold"]
    return preds, accept, scores


def route_pipeline(stages: list, X: np.ndarray):
    """Route samples through a multi-stage pipeline."""
    n = len(X)
    preds = np.full(n, -1, dtype=int)
    handled = np.zeros(n, dtype=bool)
    stage_id = np.full(n, -1, dtype=int)
    remaining = np.arange(n)

    for idx, stage in enumerate(stages):
        if len(remaining) == 0:
            break
        sp, sa, _ = apply_stage(stage, X[remaining])
        if sa.any():
            sel = remaining[sa]
            preds[sel] = sp[sa]
            handled[sel] = True
            stage_id[sel] = idx
        remaining = remaining[~sa]
    return preds, handled, stage_id


def evaluate_pipeline(pipeline: dict, X, y_true, y_teacher):
    """Evaluate a pipeline on held-out data."""
    preds, handled, stage_id = route_pipeline(pipeline["stages"], X)
    deferred = ~handled
    final = preds.copy()
    final[deferred] = y_teacher[deferred]
    return {
        "coverage": float(handled.mean()),
        "teacher_agreement_handled": float((preds[handled] == y_teacher[handled]).mean()) if handled.any() else 0.0,
        "gt_f1_handled": float(f1_score(y_true[handled], preds[handled], average="macro", zero_division=0)) if handled.any() else 0.0,
        "gt_acc_handled": float(accuracy_score(y_true[handled], preds[handled])) if handled.any() else 0.0,
        "e2e_gt_acc": float(accuracy_score(y_true, final)),
        "e2e_gt_f1": float(f1_score(y_true, final, average="macro", zero_division=0)),
        "e2e_teacher_agreement": float((final == y_teacher).mean()),
        "n_deferred": int(deferred.sum()),
        "preds": preds,
        "handled": handled,
        "stage_id": stage_id,
    }


def _pipeline_cal_summary(method, stages, X_cal, y_cal):
    preds, handled, _ = route_pipeline(stages, X_cal)
    ta = float((preds[handled] == y_cal[handled]).mean()) if handled.any() else 0.0
    return {"method": method, "status": "ok" if handled.any() else "no_accepted",
            "n_stages": len(stages), "coverage_cal_total": float(handled.mean()),
            "teacher_agreement_cal_total": ta}


def fit_frontier(X, y_teacher, targets, max_fit_labels=8000, min_coverage=0.05,
                 alpha: float = 0.1,
                 log: Optional[LogFn] = None, skip: Iterable[str] = (), seed=42,
                 roles=None, sweeps: Optional[SurrogateSweeps] = None):
    """Build and select global/l2d/rsb candidates on development data.

    All returned coverage and agreement values are selection diagnostics.
    They are not certification of the adaptively chosen final serving policy.

    `sweeps` sets which surrogates are trained, and replaces `skip`. `roles`
    holds the permanent role of each row and replaces the random split. It is
    required when the sweeps continue surrogates of an earlier fit.
    """
    sweeps = sweeps or SurrogateSweeps(skip=skip, seed=seed)
    if sweeps.resumes and roles is None:
        raise ValueError("Continuing surrogates needs roles: a random split could validate on rows they learned")
    log = log or _noop_log
    log(f"fit_frontier: X={X.shape} targets={sorted(set(float(t) for t in targets))} "
        f"max_fit_labels={max_fit_labels} alpha={alpha}"
        + (f" skip={sweeps.skip}" if sweeps.skip else "")
        + (f" only={sweeps.only}" if sweeps.only else ""))
    if roles is None:
        X_fit, y_fit = _subsample(X, y_teacher, max_fit_labels, seed=seed)
        split = _split_buffer(X_fit, y_fit, seed=seed)
    else:
        split = _split_by_role(X, y_teacher, roles, max_fit_labels, seed=seed)
    log(f"fit_frontier: split -> {len(split['X_train'])} train / "
        f"{len(split['X_val'])} val / {len(split['X_cal'])} cal")
    builders = {"global": build_global, "l2d": build_l2d, "rsb": build_rsb}
    frontier = []

    for target in sorted(set(float(t) for t in targets)):
        candidates = []
        for method_name, builder in builders.items():
            pipeline = builder(split, target, alpha=alpha, log=log, skip=skip, seed=seed, sweeps=sweeps)
            pipeline["summary"]["method"] = method_name
            if pipeline["summary"].get("coverage_cal_total", 0.0) < min_coverage:
                if pipeline["summary"].get("status") == "ok":
                    pipeline["summary"]["status"] = "below_min_coverage"
                pipeline["stages"] = []
            candidates.append(pipeline)

        deployable = [c for c in candidates
                      if c["summary"].get("status") == "ok"
                      and c["summary"].get("teacher_agreement_cal_total", 0.0) >= target
                      and c["summary"].get("coverage_cal_total", 0.0) >= min_coverage]
        best = None
        if deployable:
            best = max(deployable, key=lambda c: (
                c["summary"]["coverage_cal_total"],
                c["summary"]["teacher_agreement_cal_total"],
                -c["summary"]["n_stages"]))
        frontier.append({"target": target, "candidates": candidates, "best": best})
    return frontier, split
