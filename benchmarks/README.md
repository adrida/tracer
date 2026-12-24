# Routing reliability ablation

`routing_reliability.py` exercises three deterministic failure cases without
external data, model downloads, or API calls. The inputs and seeds are in the
script. These are targeted regression measurements, not general workload claims.

Run the same script against each checkout with identical dependencies:

```bash
pip install -e '.[faiss]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 \
  python benchmarks/routing_reliability.py
```

Measured with Python 3.12.13, NumPy 2.5.3, scikit-learn 1.9.1, and FAISS 1.15.1.
The baseline is commit `0c918712c09a677feae80eede7069442c4e259a9`.
The **Fixed** column records the historical implementation at
`169edf886620f277555636aeb97be93991b1b849`. These measurements predate the
independent final-policy certification changes described in the
[change log](../CHANGELOG.md). They are preserved as regression evidence, not
measurements of the current final-certification protocol. No new benchmark run
is implied by this documentation update.

| Case | Baseline | Fixed |
|---|---:|---:|
| Small calibration: accepted fraction | 30.56% | 91.67% |
| Small calibration: agreement on accepted rows | 100% | 90.91% |
| Small calibration: Clopper–Pearson lower bound | 81.11% | 80.86% |
| Model trained on a label subset: label agreement | 0% | 100% |
| FAISS fit/reload: held-out coverage | 0% | 99% |
| FAISS fit/reload: agreement on handled held-out rows | Not applicable (none handled) | 100% |
| FAISS fit: caller input unchanged | No | Yes |

The small-calibration case has 36 rows, a target of 80%, and alpha 0.1.
Both selections satisfy the same lower-bound test; the correction chooses the
larger eligible set. The label-subset case compares six predictions against
known labels `{1, 3}`. The FAISS case uses 240 training rows and **600 separate,
newly generated held-out rows**, target agreement 90%, and the same linear model
candidate in both versions. OOD detection remains Euclidean and retains its
existing threshold rule.

The regression suite also covers staged-update rollback, retained recovery
backups, explicit configuration, reproducible seeds, async tracing and
cancellation, report escaping, path validation, and HTTP error/concurrency paths.

# Refits of a growing trace set

`growing_traces.py` compares three ways to refit while traces accumulate, on
[Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (77 intents,
10,003 training rows) encoded with `all-MiniLM-L6-v2`. The first fit takes 60%
of the rows, then 16 steps add 4% of that first set each. Every step measures
the policy in place on the 3,080 rows of the official test split, which no fit
receives. Target agreement 90%, seed 42, `gbt` and `xgb` left out of all three.

```bash
pip install -e '.[embeddings]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 \
  python benchmarks/growing_traces.py --cache .banking77
```

Measured on Apple silicon with Python 3.12.13, NumPy 2.0.2 and scikit-learn 1.8.0.

| After the first fit | Refits | CPU seconds | Mean coverage | Mean agreement | Last coverage | Last agreement |
|---|---:|---:|---:|---:|---:|---:|
| Sweep at every step | 16 | 883.2 | 79.6% | 92.2% | 97.4% | 92.1% |
| `plan_refit()` | 8 | 93.7 | 85.7% | 92.3% | 98.6% | 92.0% |
| `plan_refit()` with `warm_start` | 8 | 97.0 | 79.3% | 91.9% | 97.6% | 92.0% |

Means cover all 17 steps, those where no policy was deployed included. This is
one dataset, one seed and one order of arrival. The difference in mean coverage
comes from the steps where no policy passed the final check (3, 2 and 3 of 17).
Coverage of the deployed policies averages 96.7%, 97.2% and 96.3%. The table
therefore shows what `plan_refit()` saves and gives no evidence of a coverage
gain. Continuing from the previous weights saved no CPU time here.
