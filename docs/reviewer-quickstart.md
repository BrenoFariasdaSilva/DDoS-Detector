# Reviewer quickstart

Use a trusted checkout and record `git rev-parse HEAD`. The final review in
[#329](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/329) identifies the tested commit and its merge.
The [architecture guide](architecture/README.md#trace-the-reviewer-exercise)
shows where setup, optional training and results-only analysis separate.
For the smaller frozen exercise use the [reviewer package](reviewer.md).

## Start with saved results

From the checkout root on Apple silicon macOS or Linux x86-64 with GNU Make,
CPython 3.12 and the [required system libraries](demo-install.md), create a
clean environment. Use [prepared assets](demo-install.md#disconnected-use)
when offline. The normal bootstrap requires network access.

```sh
make demo-bootstrap PYTHON_CMD=python3.12
```

Set `DEMO` to the absolute environment path in the final JSON line. Use a
new shell and a fresh home to keep this exercise separate from existing runs.
Keep that home for the duration of the exercise. Use a trusted clean checkout
with the supplied defaults. Do not use a production configuration.

```sh
DEMO="/path/from/bootstrap"
export PLAYWRIGHT_BROWSERS_PATH="$DEMO/browsers"
HOME="$(mktemp -d)" && export HOME
make demo-analysis PYTHON_CMD="$DEMO/bin/python"
```

Inspect the report under the printed path. Three synthetic rows yield two
distinct observations, one duplicate and one missing weighted F1. The one
grade B accuracy contrast has a signed difference of +0.125. No plan was
supplied, so completion is unknown. The replay verifies checksums and
observed pairs without training, loading models or accessing raw traffic.

## Optional training and verification

```sh
make demo PYTHON_CMD="$DEMO/bin/python"
make demo PYTHON_CMD="$DEMO/bin/python"
make demo-recovery PYTHON_CMD="$DEMO/bin/python"
make demo PYTHON_CMD="$DEMO/bin/python" ARGS="--demo-profile wine"
make demo-dashboard-test PYTHON_CMD="$DEMO/bin/python"
```

Look for a single initial fit, a zero-fit replay, zero pending work and
0.75 accuracy and weighted F1 on the 16-row synthetic holdout. Recovery
exercises a separate job. Check its saved and repeated task counts.
The [Wine example](../examples/wine/README.md) uses a 133/45 split.
The dashboard test starts an isolated loopback server for browser checks
and compares downloaded CSV and LaTeX. A report page and a full download
can contain different row sets. See the [export contract](demo-install.md#verify-dashboard-downloads).

For local timings see [benchmark controls](pipeline-benchmarks.md). Use the
[offline and container guide](demo-install.md#disconnected-use) for a Linux
image with networking denied. Keep local results private. A failed check
requires investigation. Never overwrite a previous trial to obtain a pass.

## Evidence by engineering item

Each PR records the tested revision, commands, measured results and limits.
The linked test is an entry point into the relevant regression suite. CPU
denotes bounded local CPython 3.12 controls on macOS arm64. Hosted Linux
coverage varies by PR. Mac denotes a disconnected macOS arm64 install.
Docker denotes a Linux x86-64 container on a local engine. The Linux-only
duplicate guard is exercised in [the detached launcher tests](../tests/test_detached_launch.py).
For browser rows also inspect [the actual browser exercise](../Scripts/demo_dashboard_check.py).

| Item | Phase | Issue | PR | Check | Regression | Environment | Boundary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | [#313](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/313) | [#330](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/330) | Keep all numeric predictors with text or numeric targets, including a predictor named y | [classification_target](../tests/test_classification_target.py) | CPU | Require an explicit target for conflicts |
| 2 | 3 | [#315](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/315) | [#332](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/332) | Keep selector fitting inside training data and check imported rankings | [selection_folds](../tests/test_selection_folds.py) | CPU | Unknown historical fitting populations remain unknown |
| 3 | 4 | [#316](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/316) | [#333](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/333) | Keep the holdout out of search and verify seeded parallel reuse | [hpo_protocol](../tests/test_hpo_protocol.py) | CPU | Repeated holdouts do not establish nested CV |
| 4 | 5 | [#317](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/317) | [#334](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/334) | Bind generator training rows and reject overlap with held-out data | [synthetic_consumer_lineage](../tests/test_synthetic_consumer_lineage.py) | CPU | No full GPU training |
| 5 | 2 | [#314](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/314) | [#331](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/331) | Record attempts, preserve legacy reuse and check 23 synthetic launch variants | [provenance_legacy](../tests/test_provenance_legacy.py) | CPU | Linux session and viewer checks also use test_detached_launch.py |
| 6 | 6 | [#318](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/318) | [#335](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/335) | Require matched provenance before assigning the strongest grade | [ablation_grade_controls](../tests/test_ablation_grade_controls.py) | CPU | No retrospective upgrade of historical B effects |
| 7 | 7 | [#319](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/319) | [#336](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/336) | Count eligible planned tasks once | [ablation_plan_coverage](../tests/test_ablation_plan_coverage.py) | CPU | No plan means unknown coverage |
| 8 | 7 | [#319](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/319) | [#336](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/336) | Recover scores only from compatible evidence | [ablation_metric_recovery](../tests/test_ablation_metric_recovery.py) | CPU | Absent counts can leave scores missing |
| 9 | 7 | [#319](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/319) | [#336](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/336) | Compare local inventory scopes, identities and hashes | [ablation_inventory_comparison](../tests/test_ablation_inventory_comparison.py) | CPU | Requires supplied publication inventory |
| 10 | 9 | [#321](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/321) | [#338](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/338) | Fit one bounded CPU classifier and replay without another fit | [demo_experiment](../tests/test_demo_experiment.py) | CPU | Synthetic classification only |
| 11 | 10 | [#322](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/322) | [#339](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/339) | Verify CSV and ZIP evidence in a results-only run | [ablation_demo_analysis](../tests/test_ablation_demo_analysis.py) | CPU | One paired example does not support inference |
| 12 | 11 | [#323](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/323) | [#340](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/340) | Resume an interrupted demo without repeating completed work | [demo_recovery](../tests/test_demo_recovery.py) | CPU | Controlled interruption only |
| 13 | 8 | [#320](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/320) | [#337](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/337) | Verify dependency resolution, markers and hashes | [demo_setup](../tests/test_demo_setup.py) | CPU | Use the documented Python and platform pair |
| 14 | 13 | [#325](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/325) | [#342](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/342) | Check the local non-root image and output volume | [demo_offline](../tests/test_demo_offline.py) | Docker | Linux x86-64 image, local Docker engine |
| 15 | 13 | [#325](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/325) | [#342](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/342) | Install from prepared assets with networking denied | [demo_offline](../tests/test_demo_offline.py) | Mac | Requires wheels, Chromium and system libraries |
| 16 | 16 | [#328](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/328) | [#345](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/345) | Verify a frozen reviewer bundle and reject tampering | [reproduction](../tests/test_reproduction.py) | CPU | Uses the fixed public subset in version 1 |
| 17 | 14 | [#326](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/326) | [#343](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/343) | Load the attributed Wine sample and preserve its first-column target | [demo_wine](../tests/test_demo_wine.py) | CPU | Wine is a classification example |
| 18 | 14 | [#326](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/326) | [#343](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/343) | Add GaussianNB through the estimator adapter | [demo_wine](../tests/test_demo_wine.py) | CPU | No change to production defaults |
| 19 | 16 | [#328](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/328) | [#345](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/345) | Inspect nested payloads and block unapproved bytes or metadata | [reproduction](../tests/test_reproduction.py) | CPU | Manual review before distribution |
| 20 | 8 | [#320](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/320) | [#337](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/337) | Bootstrap a clean environment and verify imports and Chromium | [demo_setup](../tests/test_demo_setup.py) | CPU | Native execution also requires browser libraries |
| 21 | 9 | [#321](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/321) | [#338](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/338) | Check CPU cache, metrics and backup consistency | [demo_experiment](../tests/test_demo_experiment.py) | CPU | No production-scale extrapolation |
| 22 | 12 | [#324](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/324) | [#341](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/341) | Discover fresh runs, charts, recovery and replay in Chromium | [dashboard_ablation](../tests/test_dashboard_ablation.py) | CPU | Run make demo-dashboard-test for actual UI checks |
| 23 | 12 | [#324](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/324) | [#341](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/341) | Distinguish filtered, report-page and full exports | [dashboard_table_query](../tests/test_dashboard_table_query.py) | CPU | Browser fixture uses 50,001 rows |
| 24 | 11 | [#323](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/323) | [#340](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/340) | Exercise supervised restart and cancellation with isolated workers | [demo_recovery](../tests/test_demo_recovery.py) | CPU | No forced OOM or reboot |
| 25 | 15 | [#327](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/327) | [#344](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/344) | Measure first, warm, resume, analysis, export and installation work | [benchmark_pipeline](../tests/test_benchmark_pipeline.py) | CPU | CPU timings are host-specific |
| 26 | 15 | [#327](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/327) | [#344](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/344) | Compare worker budgets on equal seeded inputs | [benchmark_pipeline](../tests/test_benchmark_pipeline.py) | CPU | Server and accelerator timings unmeasured |
| 27 | 17 | [#329](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/329) | [#346](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pull/346) | Match extracted and direct evidence and independently check duplicate refusal | [ablation_reviewer_parity](../tests/test_ablation_reviewer_parity.py) | CPU | Automated replication only |

## What the evidence establishes

A fresh automated run in a separate directory tests portability within the
listed environment. Independent human replication, full-scale reconstruction
of historical runs, native GPU equivalence and performance on other hardware
remain unverified. Historical outputs can be reused when compatible.
Missing lineage stays unknown. A proven contradiction disqualifies the
comparison. Never infer the coverage denominator from a projected run count
or treat a local inventory as proof of an external publication.
