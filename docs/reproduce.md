# Run and verify one classification experiment

Start with a disposable copy. This walkthrough takes the [synthetic sensor
example](sensor-example.md) through the Stacking command, including its scheduler,
cache, reports and recovery reader. It selects one individual estimator. No
downloaded dataset, generator, tuned parameters or ensemble is needed.

If you already have saved results, follow the [results-only ablation guide](ablation/README.md)
to compare them without starting another classification experiment.

## Prepare a clean workspace

Run the shell blocks in order in one Bash session from a clean checkout. Use
Python 3.12 on a disposable host or account with no notification credentials,
private configuration or running jobs. Keep the printed workspace path. The
archive excludes untracked files and the example writes under that workspace.

```bash
set -euo pipefail
work="$(mktemp -d)"
echo "$work"
git rev-parse HEAD > "$work/revision.txt"
git archive HEAD | tar -x -C "$work"
cd "$work"
python3.12 -m venv "venv"
py="$work/venv/bin/python"
"$py" -m pip install --no-user -r "requirements.txt"
"$py" -m pip check
"$py" -m pip freeze > "installed.txt"
"$py" -c "import dataset_converter, stacking"
```

This installs core packages without Make's service setup. Direct entry points
can still provision Chromium for table exports and attempt Linux library setup.
Review [setup](../README.md#dependenciesrequirements) before running on a shared
host. On macOS arm64 the requirements omit the incompatible ThunderSVM wheel.
The optional search backend can fall back to scikit-learn SVC. Record the actual
backend when comparing runs.

## Train, replay and check the result

The final column is the target in this single-file path. Keep `--feature-sets full`
explicit. Without it the runner can look for a missing Extra Trees artifact even
with feature selection disabled. The small fixture disables the resource watcher
and automatic restart only for this exercise. Keep safeguards for real workloads.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
"$py" - <<'PY'
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

root = Path("trial")
root.mkdir()
a, b, noise = np.random.default_rng(37).integers(0, 100, size=(3, 200))
labels = np.where(a + 2*b + noise >= 200, "inspect", "normal")
pd.DataFrame({"temperature": a, "vibration": b, "condition": labels}).to_csv(
    root / "readings.csv", index=False, lineterminator="\n"
)
cfg = yaml.safe_load(Path("config.yaml").read_text())
cfg["dataset"]["datasets"] = {"Sensors": [str(root)]}
cfg["stacking"]["enabled_classifiers"] = ["Logistic Regression"]
cfg["execution"]["play_sound"] = False
cfg["telegram"].update(enabled=False, verify_env=False)
cfg["sound"]["enabled"] = False
cfg["stacking"]["plots"]["enabled"] = False
cfg["plotting"]["enabled"] = False
cfg["evaluation"].update(random_state=42, n_jobs=1, experiment_run_workers={})
with open("sensor.yaml", "x") as stream:
    yaml.safe_dump(cfg, stream, sort_keys=False)
PY

run_sensor() {
  "$py" "stacking.py" --config "sensor.yaml" --dataset-path "trial/readings.csv" \
    --dataset-file-format csv --separate-files --experiment-runs 1 --n-jobs 1 \
    --disable-augmentation --no-test-augmentation --disable-feature-selection \
    --disable-hyperparameters --disable-automl --disable-stacking --disable-explainability \
    --boot-recovery disabled --disable-memory-watcher --no-auto-restart-on-oom \
    --feature-sets full "$@"
}
run_sensor
run_sensor
run_sensor --cache-recovery-only --cache-recovery-format json > "recovery.json"
"$py" - <<'PY'
import csv
from hashlib import sha256
from pathlib import Path
import json

assert sha256(Path("trial/readings.csv").read_bytes()).hexdigest() == (
    "6a02c29b02a528f211fc6eae944066d1a4deef2e2766b8f7eca954c704eabddd"
)
cache = Path("trial/Stacking/Cache_Results/Cache_readings-Stacking_Classifiers_Results_Run_1.csv")
with cache.open(newline="") as stream:
    row, = csv.DictReader(stream)
assert len(row) == 40
assert row["model_name"] == "Logistic Regression"
assert (row["n_samples_train"], row["n_samples_test"]) == ("160", "40")
for key, expected in [("accuracy", 0.90), ("weighted_f1_score", 0.8989583333333332),
                      ("macro_f1_score", 0.8958333333333333)]:
    assert float(row[key]) == expected
assert cache.read_bytes() == Path(str(cache) + ".bak").read_bytes()
totals = json.loads(Path("recovery.json").read_text())["totals"]
assert totals["eligible"] == totals["recovered"] == 1
assert totals["pending"] == totals["conflicting"] == totals["corrupt"] == 0
print("One verified result and one recovery match")
PY
```

On Python 3.12.16 with the pinned dependencies, the first run wrote one row
and the second reported `Cached=1 | Pending=0`. The final command inspects
recovery without fitting. The checks use the exact scores from this fixture.
Timing, machine labels and timestamps can vary between fresh runs. Do not
compare entire files across machines or infer identical splits from equal counts.

The example can report absent GA, RFE and PCA artifacts and unavailable
notification credentials. It requires none of them. Check for the expected row,
the recovery totals and a successful completion message. A skipped file can
leave no result despite a zero exit code. Inspect logs and the effective plan
before retrying. Preserve both cache files if they disagree.

## Adapt the run to a new study

1. **Define the prediction task.** Keep immutable inputs and a separate working
   copy. Record rights, file hashes, schema, row identities and the intended
   holdout before processing. Review [conversion and input limits](dataset-compatibility.md).
   For this path put numeric predictors first and one nonmissing class column
   last. Remove identifiers and target proxies. Audit dropped rows, constants
   and class counts. A random stratified split may be inappropriate for grouped
   or time-dependent observations.
2. **Use a fresh result root.** Substitute the working directory in
   `dataset.datasets` and its CSV in `--dataset-path`. Retain the chosen format,
   mode and target position. Replace the synthetic input and expected scores
   with independent checks for your study. For combined files, verify detected
   labels, feature intersections, units and sequence boundaries first.
   The separate [baseline](../main.py) has its own dataset map and named labels.
   WGAN-GP's `--label_col` applies only to that producer.
3. **Prepare optional artifacts independently.** Inspect `--help` for
   [GA](../genetic_algorithm.py), [RFE](../rfe.py), [PCA](../pca.py),
   [Extra Trees](../extratrees.py) and [search](../hyperparameters_optimization.py).
   Match file mode, feature names, seeds and training membership. Supply
   [WGAN-GP](../wgangp.py) only the permitted training partition and verify its
   domain constraints. Keep validation and test data out of all fitting and
   candidate generation. Reject artifacts without adequate provenance.
4. **Expand deliberately.** Review `stacking.enabled_classifiers`, method flags,
   feature sets, search budgets, augmentation ratios and evaluation settings.
   Reconcile the plan with `--cache-recovery-only` before training. Record seeds
   per run, folds, device, thread limits and actual workers. Monitor
   [resource admission](../README.md#check-resource-capacity-before-selecting-runs).
   Restore the same revision, environment, paths, inputs and options to resume.
   Dependency changes may affect [boot recovery identity](../utils/boot_context.py).
   A cache match alone cannot establish input identity.
5. **Read and reproduce.** Inspect `trial/Stacking/Statistics` and the per-run
   primary CSV. To regenerate this example’s reports, run
   `"$py" "stacking.py" --config "sensor.yaml" --dataset-path "trial/readings.csv" --cache-statistics-only`.
   This writes reports without training. From the checkout, use
   `make dashboards DASHBOARD_RESULTS_ROOT="$work" DASHBOARD_HEADLESS=true`
   to explore the copy. Follow the printed local URL and
   [dashboard guide](../DASHBOARDS.md). Check the source, run and coverage
   before comparing rows. A single run cannot establish across-run variability.

Archive the revision, dependency inventory, effective configuration, commands,
ordered split and feature identities, preprocessing and model settings, diagnostics
and unrounded results. Review paths and metadata before sharing. Cite the
[software](../main.bib) with the exact commit or release used and credit each
dataset separately. [Historical results](../RESULTS.md) include primary CSV
hashes. Those hashes identify files and cannot reconstruct their contents.
[Local bundles](zenodo.md) require separate verification and publication.
Use a DOI only after confirming the public record and version.
