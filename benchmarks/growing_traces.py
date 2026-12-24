"""Refit strategies on a trace set that grows: Banking77, a full sweep at every step against a refit policy.

The first 60% of the training rows make the first fit. The rest arrives in
steps of 4% of that first set. Three strategies see the same steps:

    sweep     every step sweeps the whole zoo from scratch (behaviour without a plan)
    policy    `plan_refit()` skips, refits the finalists or sweeps
    continue  the same policy with `FitConfig(warm_start=True)`

The serving policy left by each step is measured on the 3,080 rows of the
official test split, which no fit receives. "Exposed" averages every step,
steps without a fit included, since the policy in place then serves the traffic.

    pip install -e '.[embeddings]'
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 \\
      python benchmarks/growing_traces.py --cache .banking77
"""
import argparse
import csv
import json
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from tracer.api import fit, load_router, plan_refit
from tracer.config import FitConfig

SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/{}.csv"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
FIRST_SHARE, STEP_SHARE = .60, .04
TARGET = .90
SEED = 42


def load_split(name, cache):
    """Texts, labels and embeddings of one split, downloaded and encoded once."""
    source, vectors = cache / f"{name}.csv", cache / f"{name}.npy"
    if not source.exists():
        urllib.request.urlretrieve(SOURCE.format(name), source)
    with source.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    texts, labels = [r["text"] for r in rows], np.array([r["category"] for r in rows])
    if not vectors.exists():
        from tracer.embeddings.index import embed_texts
        np.save(vectors, embed_texts(texts, model=ENCODER))
    return texts, labels, np.load(vectors)


def write_traces(path, texts, labels):
    path.write_text("".join(json.dumps({"id": f"t{i}", "input": t, "teacher": label}) + "\n"
                            for i, (t, label) in enumerate(zip(texts, labels))), encoding="utf-8")


def measure(artifact_dir, X, labels):
    """Coverage and agreement of the policy in place, both 0 when none is deployed."""
    try:
        routed = load_router(artifact_dir).predict_batch(X)
    except ValueError:
        return 0., None
    handled = np.asarray(routed["handled"], dtype=bool)
    predicted = np.asarray(routed["labels"], dtype=object)
    agreement = float((predicted[handled] == labels[handled]).mean()) if handled.any() else None
    return float(handled.mean()), agreement


def run(strategy, train, test, skip, root):
    texts, labels, X = train
    config = FitConfig(target_teacher_agreement=TARGET, frontier_targets=(TARGET,), seed=SEED,
                       skip_candidates=skip, warm_start=strategy == "continue", verbose=False)
    out, traces = root / strategy, root / f"{strategy}.jsonl"
    first = int(FIRST_SHARE * len(X))
    steps = list(range(first, len(X) + 1, int(STEP_SHARE * first)))
    report = []
    for n in steps:
        plan = None if strategy == "sweep" else plan_refit(out, n)
        started = time.process_time()
        if plan is None or plan.mode != "skip":
            write_traces(traces, texts[:n], labels[:n])
            fit(traces, out, X[:n], config, plan=plan)
        cpu = time.process_time() - started
        coverage, agreement = measure(out, test[2], test[1])
        report.append({"n_traces": n, "mode": plan.mode if plan else "sweep", "cpu_seconds": round(cpu, 1),
                       "coverage": round(coverage, 4), "agreement": agreement and round(agreement, 4)})
        print(strategy, json.dumps(report[-1]), flush=True)
    return report


def summarise(report):
    refits = report[1:]
    served = [r for r in report if r["agreement"] is not None]
    return {"fits": sum(r["mode"] != "skip" for r in refits),
            "refit_cpu_seconds": round(sum(r["cpu_seconds"] for r in refits), 1),
            "exposed_coverage": round(float(np.mean([r["coverage"] for r in report])), 4),
            "exposed_agreement": round(float(np.average([r["agreement"] for r in served],
                                                        weights=[r["coverage"] for r in served])), 4) if served else None,
            "last_coverage": report[-1]["coverage"], "last_agreement": report[-1]["agreement"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=Path(".banking77"))
    parser.add_argument("--skip", nargs="*", default=["gbt", "xgb"], help="candidates left out of every strategy")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    train, test = load_split("train", args.cache), load_split("test", args.cache)
    order = np.random.RandomState(SEED).permutation(len(train[1]))
    train = [train[0][i] for i in order], train[1][order], train[2][order]
    with tempfile.TemporaryDirectory() as directory:
        results = {s: summarise(run(s, train, test, tuple(args.skip), Path(directory)))
                   for s in ("sweep", "policy", "continue")}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
