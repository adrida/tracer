"""Refits by growth, and surrogates that continue from the previous fit."""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from tracer.api import fit, load_router, update
from tracer.config import FitConfig
from tracer.fit.checkpoint import (
    CERTIFICATION, TRAIN, assign_roles, continue_training, load_checkpoint, role_rows,
)
from tracer.fit.pipeline import SurrogateSweeps, _split_buffer, build_global, build_l2d, build_rsb, fit_frontier
from tracer.fit.refit import RefitPlan, RefitPolicy, load_state, plan_refit, record_fit
from tracer.fit.surrogate import _candidates, train_candidates
from tracer.types import TraceRecord

SLOW = ("logreg_c10", "dt", "rf", "et", "gbt", "xgb")
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def blobs(n, n_labels=3, spread=1.0, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % n_labels
    centers = np.random.RandomState(7).normal(size=(n_labels, 8)) * 2
    return (centers[y] + rng.normal(size=(n, 8)) * spread).astype(np.float32), y


def write_traces(path, y, start=0):
    path.write_text("".join(
        json.dumps({"id": f"t{start + i}", "input": f"row {start + i}", "teacher": f"label {v}"}) + "\n"
        for i, v in enumerate(y)))
    return path


@pytest.mark.parametrize("n_traces, days, mode", [
    (1049, 1, "skip"), (900, 1, "skip"), (1050, 1, "finalists"), (1499, 1, "finalists"),
    (1500, 1, "sweep"), (1000, 29, "skip"), (1000, 30, "finalists"),
])
def test_growth_and_age_choose_the_refit(tmp_path, n_traces, days, mode):
    record_fit(tmp_path, 1000, ["mlp_2h", "mlp_1h", "rf"], swept=True, now=NOW)
    plan = plan_refit(tmp_path, n_traces, now=NOW + timedelta(days=days))
    assert plan.mode == mode
    assert plan.candidates == (("mlp_2h", "mlp_1h") if mode == "finalists" else ())


def test_sweep_growth_counts_from_the_last_sweep(tmp_path):
    record_fit(tmp_path, 1000, ["mlp_2h", "rf"], swept=True, now=NOW)
    record_fit(tmp_path, 1400, ["mlp_2h"], swept=False, now=NOW)
    state = load_state(tmp_path)
    assert (state.fit_n_traces, state.sweep_n_traces, state.ranking) == (1400, 1000, ("mlp_2h", "rf"))
    assert plan_refit(tmp_path, 1499, now=NOW).mode == "finalists"
    assert plan_refit(tmp_path, 1500, now=NOW).mode == "sweep"


def test_first_fit_sweeps_and_policy_is_validated(tmp_path):
    assert plan_refit(tmp_path, 10).mode == "sweep"
    with pytest.raises(ValueError):
        RefitPolicy(finalists_growth=.5, sweep_growth=.1)


def test_shared_first_stage_gives_the_same_pipelines(monkeypatch):
    X, y = blobs(900, spread=2.5)
    split = _split_buffer(X, y)
    calls = []

    def counted(*args, **kwargs):
        calls.append(len(args[0]))
        return train_candidates(*args, **kwargs)
    # Other tests import the package again, so the count goes on the module these functions came from.
    monkeypatch.setitem(build_global.__globals__, "train_candidates", counted)
    families = {"global": build_global, "l2d": build_l2d, "rsb": build_rsb}
    alone = [{**build(split, .9, skip=SLOW)["summary"], "method": name} for name, build in families.items()]
    assert calls.count(len(split["X_train"])) == 3
    calls.clear()
    frontier, _ = fit_frontier(X, y, [.8, .9], skip=SLOW, min_coverage=0)
    assert calls.count(len(split["X_train"])) == 1
    shared = [c["summary"] for c in frontier[1]["candidates"]]
    assert shared == alone


def test_roles_survive_growth():
    records = [TraceRecord("same text", "a", trace_id=str(i)) for i in range(5000)]
    before = assign_roles(records[:1000], .2, seed=42)
    after = assign_roles(records[::-1], .2, seed=42)[::-1]
    assert (after[:1000] == before).all()
    assert np.mean(after == CERTIFICATION) == pytest.approx(.2, abs=.02)
    assert np.mean(after == TRAIN) == pytest.approx(.48, abs=.02)
    # Without an id, repeated inputs share one role.
    repeated = [TraceRecord("same text", "a") for _ in range(50)]
    assert len(set(assign_roles(repeated, .2, seed=42))) == 1


@pytest.mark.parametrize("name", ["sgd_log", "mlp_1h", "mlp_2h"])
def test_continuing_learns_without_changing_the_checkpoint(name):
    X, y = blobs(1500, spread=2.5)
    clf = _candidates(60)[name]().fit(X[:60], y[:60])
    before = clf.predict_proba(X)
    continued = continue_training(clf, X[:900], y[:900], X[900:], y[900:])
    assert np.array_equal(clf.predict_proba(X), before)
    assert (continued.predict(X[900:]) == y[900:]).mean() > (clf.predict(X[900:]) == y[900:]).mean()


def test_unknown_label_starts_from_scratch():
    X, y = blobs(600)
    clf = _candidates(600)["mlp_1h"]().fit(X[y < 2], y[y < 2])
    trained = train_candidates(X[:400], y[:400], X[400:], y[400:], only=("mlp_1h",), resume={"mlp_1h": clf})
    assert set(trained[0].clf.classes_) == {0, 1, 2}


def test_continuing_needs_roles():
    X, y = blobs(300)
    with pytest.raises(ValueError, match="roles"):
        fit_frontier(X, y, [.9], sweeps=SurrogateSweeps(resume={"mlp_1h": object()}))


def test_update_continues_the_finalists_on_rows_they_may_learn(tmp_path, monkeypatch):
    X, y = blobs(1500)
    config = FitConfig(frontier_targets=(.9,), skip_candidates=SLOW, warm_start=True, verbose=False)
    out = tmp_path / "model"
    fit(write_traces(tmp_path / "first.jsonl", y[:1000]), out, X[:1000], config)
    assert set(load_checkpoint(out).models) == {"sgd_log", "mlp_1h", "mlp_2h"}

    seen = {}

    def spy(clf, X_train, y_train, X_val, y_val):
        seen["train"], seen["val"] = X_train, X_val
        return continue_training(clf, X_train, y_train, X_val, y_val)
    monkeypatch.setitem(train_candidates.__globals__, "continue_training", spy)
    plan = RefitPlan("finalists", 1500, "test", ("mlp_1h",))
    result = update(write_traces(tmp_path / "new.jsonl", y[1000:], 1000), out, X[1000:], plan=plan)

    first = [TraceRecord("", "", trace_id=f"t{i}") for i in range(1000)]
    learned = {row.tobytes() for row in X[role_rows(assign_roles(first, .2, 42), TRAIN)]}
    assert learned <= {row.tobytes() for row in seen["train"]}
    assert not learned & {row.tobytes() for row in seen["val"]}
    assert result.manifest.certification["status"] == "certified"
    assert load_router(out).predict_batch(X[:5])["handled"].any()
    assert load_state(out).fit_n_traces == 1500 and load_state(out).sweep_n_traces == 1000


def test_skip_plan_is_refused_and_leaves_no_artifacts(tmp_path):
    from tracer.api import fit
    with pytest.raises(ValueError, match="skip"):
        fit(tmp_path / "missing.jsonl", tmp_path / "model", plan=RefitPlan("skip", 10, "no growth"))
    assert not (tmp_path / "model").exists()


def test_package_exports_keep_fit_callable():
    import tracer
    assert callable(tracer.plan_refit) and callable(tracer.fit)
    assert tracer.RefitPolicy().n_finalists == 2
