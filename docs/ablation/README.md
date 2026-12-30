# Results-only ablation

An ablation asks how a measured outcome changes when one component changes.
Here the experiments have already run. For example, to study augmentation,
look for two records with the same evaluation population, classifier, feature
set, tuning policy and run identifier, one with original training data and
one with added samples. If no such pair exists, report the gap. The command
never fills it by training, tuning, generating samples or loading models.

[Run the analysis](#run-the-analysis) · [Configure](#configure) ·
[Inspect evidence](#inspect-evidence) · [Read effects](#read-effects) ·
[Recover](#recover) · [Dashboard](dashboard.md) · [Figures](figures.md)

## Run the analysis

Use the [project Python environment](../../README.md#setup) from the
repository root. No GPU or original training data is required. First inspect
the detected roots and the available study names.

```bash
make ablation-help
make ablation-dry-run
make ablation ARGS="--list-datasets"
make ablation ARGS="--list-studies"
make ablation ARGS="--list-classifiers"
make ablation ARGS="--list-metrics"
```

With the default configuration, `make ablation` runs `ablation.py` to
analyze all detected datasets under `paths.datasets_dir` (fallback
`Datasets`). All previews above leave reports unchanged. ZIP previews can
read members to identify the datasets. To keep writes separate, choose an
output parent outside the input tree. These examples use placeholder paths.
Replace them with your saved results and use a fresh destination.

```bash
make ablation ARGS='--dataset-root "Saved results" --output-dir Reports'
make ablation ARGS='--dataset-path "Saved results/Site A" --output-dir Reports'
make ablation ARGS='--archive "Saved results/site.zip" --output-dir Reports'
```

### Inspect CICDDoS2019 and LATAM DDoS IoT

For the following layout, inspect both local directories without writing
reports. The paths select datasets explicitly. The reader discovers the
runs and classifiers in each directory. A candidate file count does not
measure experimental coverage.

```bash
make ablation-dry-run ARGS='--dataset-path "Datasets/CICDDoS2019/01-12" --dataset-path "Datasets/LATAM DDoS IoT/Converted"'
```

To publish, use `make ablation` with the same `ARGS`. To isolate the output,
add `--output-dir Reports` inside those quotes. Use a fresh parent for
validation. Use `make ablation-verify` for the default tree or
`make ablation-verify ARGS="--output-dir Reports"` for that custom parent.
Passing only individual dataset paths can omit the combined report.
For an explicit inventory, include every referenced `--report-root`.

The [dated results](../../RESULTS.md) describe an earlier inventory.
Ongoing runs can change both the observed counts and the eligible pairs.

Repeat `--archive` to select multiple archives. An explicit path or archive
selection replaces both configured input lists. A root alone resets both
lists and resumes discovery. Avoid including the same experiment in a ZIP
and a directory as separate sources. Use `--exclude-dataset` with a directory
path or an exact archive-internal dataset root. Relative paths resolve from
the working directory. Use `--no-recursive` when selecting a dataset root
without searching for nested datasets.

Use `make ablation-coverage` and `make ablation-missing` for run coverage and
recorded gaps without publication. Each accepts the same quoted `ARGS`.
`make ablation-force` requests a rebuild. `make ablation-test` runs the
results-only tests. The [Makefile](../../Makefile) launches analysis
independently of the experimental pipeline. For optional automation, invoke
`make ablation ARGS="--after-workflow"` separately after a successful workflow.
It requires both `ablation.enabled` and `ablation.after_workflow` in the
effective configuration. The latter defaults to false.

### Verify a publication

After a successful default run, check the active snapshot references and
measurements from the repository root.

```bash
make ablation-verify
make ablation-resources
make ablation-cleanup-dry-run
```

1. Resolve `current.json` under each dataset's `ablation/` folder. Open
   `<locator.directory>/Summary.md` for a new report and check coverage before effects.
2. In the compact combined publication, follow `Datasets.json` to the
   exact local generations. Inspect `CD18_Compatibility` and
   `Scientific_Eligibility` when shared estimates are absent. The combined
   report has its own publication switch and does not require copying all
   local observation rows.
3. Look for `resources/current.json` at the combined destination. It
   identifies an execution, which may reuse an earlier scientific snapshot.
   If combined reporting is off, check the local resource histories.
4. Inspect retention decisions before changing policy. Legacy generations
   remain protected. A separate [recovery guide](#recover) covers damaged
   or interrupted publications.

### Benchmark saved evidence

```sh
make ablation-benchmark ARGS='--dataset-path "Datasets/CICDDoS2019/01-12" --dataset-path "Datasets/LATAM DDoS IoT/Converted" --no-plots --execution-strategy streaming'
make ablation-test ARGS='-k "test_domains or test_format_replay" -q'
```

The benchmark uses the usual dataset selection. Without selectors it uses
configured discovery. Each repetition forces a fresh analysis in its own
temporary directory. The command removes its own reports after validation.
It never publishes to the normal output directory. Input hashes and
machine-readable table digests must agree across repetitions. Enable
at least one of CSV and JSON for benchmarking. The dataset
index is compared without newly generated snapshot references.

Set `ablation.execution.benchmark_repetitions` or `--benchmark-repetitions`
to an integer from 1 to 100. The default is 3. The JSON result includes
elapsed and process CPU seconds, sampled peak RSS in MiB when available,
export bytes, observation counts and median elapsed time. Each measurement
includes the refresh and excludes the independent export check. Later
repetitions can benefit from filesystem caching. Leave the input selection
stable during the run. Compare identical settings across strategies.

`make ablation-test` keeps the warning-strict suite and accepts `-k`, `-q`
and `-x` through `ARGS`. Run `make ablation-help` to inspect analysis flags.
Use `--[no-]csv`, `--[no-]json`, `--[no-]markdown`, `--[no-]latex`,
`--[no-]plots` or repeated `--plot-format` options for exports. Use
`--[no-]progress`, `--[no-]prefer-cache-results` and
`--[no-]include-legacy-results` to override the corresponding YAML settings.

## Configure

The [complete defaults](../../config.yaml) live under `ablation`. Omitted
keys inherit defaults. An explicit `--config` selects a YAML file in place of
the working directory's config.yaml. Explicit CLI options take precedence.
Save this example as `study.yaml`.

```yaml
paths:
  datasets_dir: Saved results
ablation:
  discovery:
    include_partial_runs: true
    include_legacy_results: true
    prefer_cache_results: true
  matching:
    strict: true
    comparison_limit: 500000
  execution:
    incremental: true
    workers: 2
  reporting:
    generate_plots: false
  output:
    directory: Reports
```

```bash
make ablation ARGS="--config study.yaml --studies feature-selection,augmentation --verbose"
make ablation ARGS="--config study.yaml --no-strict-matching --no-cross-dataset"
```

- **Discovery and sources** — Use `discovery.stage_names` for custom result
  folders. The `sources` switches control eligible evidence. Inspect the
  complete source inventory even when some categories are disabled.
- **Filters** — Repeat `--classifier`, `--classifier-type`, `--feature-set`,
  `--hyperparameter-mode` or `--execution-mode` for literal values.
  Supply comma-separated `--runs`, `--metrics` and `--augmentation-ratios`.
  Runs are positive integers. Ratios are fractions, so 0.25 means 25%.
  Keep both levels of a contrast. A metric filter suppresses per-class F1
  fields. `--exclude-partial-runs` keeps only runs marked complete.
- **Studies** — Each YAML switch inherits true unless explicitly disabled.
  `--studies` selects just the named studies. Hyphens and underscores are
  interchangeable in metric and study names. `--cross-dataset` and
  `--no-cross-dataset` override that study separately.
- **References** — By default all eligible level pairs can contribute.
  Full Features and default hyperparameters sort first when present.
  Ratios sort numerically. Nondefault `references` restrict the comparison
  to a specified level. Inspect the exported before and after values.
- **Reporting** — Choose CSV, JSON, LaTeX, Markdown and plot outputs in
  `reporting`. Keep JSON or CSV enabled for dashboard tables. Use
  `--no-plots` to omit figures and `--no-latex` to omit the typeset summary.
  By default, `make ablation` shows one live progress bar on an interactive
  terminal and a completion line with available resource measurements.
  The ETA covers the dataset pass and appears after the first dataset finishes.
  Scanning, verification and publication show elapsed time. Set `NO_COLOR=1`
  to disable color or pass `--no-progress` to hide the bar.
- **Scripted analysis** — Use `make ablation ARGS="--verbose"` for one JSON
  record per dataset on stdout. Diagnostics and the completion line go to
  stderr. Set `ablation.execution.verbose` to `true` in `config.yaml` for
  persistent detail. Override it with `--no-verbose` or use `--quiet` to
  suppress both progress and summaries. With both streams redirected,
  default analysis writes just the plain completion line to stdout.
  Inspection commands retain their existing output formats.

## Choose shared analysis and publication independently

| Make arguments | Shared studies | Combined publication |
| --- | --- | --- |
| `--cross-dataset --combined-report` | Enabled | Enabled |
| `--cross-dataset --no-combined-report` | Relevant comparisons in individual reports | Disabled |
| `--no-cross-dataset --combined-report` | No pooling or shared comparisons | Consolidated inventory and local summaries |
| `--no-cross-dataset --no-combined-report` | Independent analyses | Disabled |

Run `make ablation-cross-dataset ARGS="--no-combined-report"` for shared
analysis without a joint publication. To skip shared inference while
retaining descriptive contrasts, use
`make ablation ARGS="--cross-dataset --no-cross-dataset-inference"`.

In YAML, `studies.cross_dataset` controls shared science,
`cross_dataset.inference_enabled` permits eligible inference and
`cross_dataset.publish_individual_subsets` includes shared comparisons
in individual reports. All three default to true. Setting
`--no-publish-individual-subsets` keeps the shared results in the combined
report and removes pooled inference from local effects.

`reporting.individual_reports` defaults to true. Set
`reporting.combined_report` to true, false or `auto`. Auto preserves
the historical joint publication condition of multiple datasets and
enabled shared analysis. Explicit `--combined-report` also works for one
dataset. Use `--no-individual-reports --combined-report --combined-report-mode full` for a combined
destination alone. A selection without an output or with no destination
for requested shared results fails before writing. Disabling a destination
leaves its existing publications untouched.

### Scientific compatibility and coverage

```bash
make ablation-cross-dataset ARGS="--cross-dataset-compatibility exact --no-include-descriptive"
make ablation ARGS="--cross-dataset-compatibility descriptive"
make ablation ARGS="--config approved-study.yaml --cross-dataset-compatibility harmonized --allow-harmonized"
```

Compatibility across datasets and evidence grade within a dataset are
separate. `exact` is the default. It checks both endpoints, including
task, labels, features, estimator and parameters, recorded component
settings, evaluation population and protocol, and metric semantics.
Validation and test populations cannot be combined. Grade B evidence or
incomplete evaluation context can appear as `descriptive` in otherwise
matching designs when `include_descriptive` is true. Use
`--no-include-descriptive` to exclude these rows. Explicit descriptive
mode restricts all shared comparisons to descriptions. Descriptive and
harmonized results never enter the exact independent-source test family.

Read `CD18_Compatibility` in the combined report or individual subsets.
Each row identifies the matched control and intervention terms, observed
pair count, other datasets lacking that design, eligibility and reason.
Metrics with the same support counts and participating sites share a row.
Use `metric_designs` to resolve each metric to its own comparison ID.
A site with no usable component pairs receives an explicit diagnostic.
Absence from this table does not prove an experiment was planned.
Disable this coverage study with `--no-coverage-compatibility` or
`ablation.cross_dataset.studies.coverage_compatibility: false`.

To document a cross-population comparison, begin with exact coverage.
Copy the source names from the `dataset` field and the identifiers from
`reference_terms` and `candidate_terms`. Review the corresponding source
artifacts before declaring that the terms are equivalent. In a dedicated
study configuration under `ablation.cross_dataset`, set the following.

1. Set `compatibility.mode` to `harmonized`, `allow_harmonized` to true,
   and write a nonempty `estimand` and `justification` in the same
   compatibility section. State what change is measured, which populations
   differ, and why each mapping is scientifically justified.
2. Fill `mappings.tasks`, `mappings.classes`, `mappings.features` and
   `mappings.components`. Each maps a dataset path to a dictionary of
   observed identifiers and their common names. Tasks use the literal
   task string. The other three use the complete 64-character identifiers
   from coverage. Declare both endpoints. Use one alias per distinct term
   within a dataset. Reuse that alias across datasets only for equivalent
   meanings. Duplicate or ambiguous declarations fail validation.
3. Keep the four `require_*` safeguards enabled. Unmapped terms are
   excluded. A mapping cannot override incompatible scoring, evaluation
   protocols, classifiers or augmentation doses. Inspect the exported
   `population_terms` and the within-population effects before interpreting
   shared means. A declared mapping records an assumption and cannot
   establish causality or independence.

### Component consistency and classifier ranks

Run all enabled shared studies with `make ablation-cross-dataset`. To declare a
practical threshold of 0.001 for accuracy and omit classifier rankings in a
specific analysis, use the following command. The threshold is illustrative.

```bash
make ablation ARGS="--practical-equivalence --neutral-threshold accuracy=0.001 --no-cross-classifier-rankings"
```

Repeat `--neutral-threshold METRIC=VALUE` for other metrics. In YAML, set
`ablation.cross_dataset.practical_equivalence.enabled` and its `thresholds`
mapping. Declare and justify margins before looking at results. Disabled or
unspecified margins use zero. The neutral interval includes both endpoints.
For positive margins an absolute tolerance of one binary64 spacing at 1
(about 2.22 × 10⁻¹⁶) absorbs subtraction rounding on unit-scale scores.
Zero margins use exact comparisons.
A practical threshold changes directional counts only. It supplies no
evidence of statistical significance.

Each row in the following table gives the key under
`ablation.cross_dataset.studies`. For CLI overrides replace underscores
with hyphens and prefix the key with `--cross-` or `--no-cross-`.

| Study | Key | Interpretation |
| --- | --- | --- |
| CD01 | `component_contributions` | Signed candidate minus control and direction-adjusted improvement |
| CD02 | `direction_consistency` | Improved, neutral and worsened counts and percentage improved |
| CD03 | `magnitude_consistency` | Mean, median, sample standard deviation, interquartile range and extremes |
| CD04 | `classifier_rankings` | Shared methods, ranks, coverage, concordance and eligible comparisons |
| CD05 | `feature_selection` | Feature changes involving full features |
| CD06 | `augmentation_effectiveness` | Original versus augmented training |
| CD07 | `augmentation_dose_response` | Observed ratios and incremental changes per unit of ratio |
| CD08 | `hyperparameter_optimization` | Default versus optimized settings |
| CD09 | `ensemble_contributions` | Matched individual and stacking models |
| CD10 | `per_class` | Paired F1 for explicit shared class labels in exact grade A comparisons |

Read the recorded before and after levels when choosing a nondefault
reference. Each dataset contributes its mean paired change once. A lower
false-positive rate gives a negative signed change and positive improvement.
Site-level spread describes repeat variation. A single pair has no sample
standard deviation. A declared source can span multiple datasets. Use the
design key to find the original pairs in shared effects. CD07 estimates
adjacent slopes only within an unambiguous series with the same reference
observations, support and augmentation method. There is no extrapolation.
CD10 needs a recorded class list and paired class scores on eligible
component contrasts. A vocabulary mapping alone cannot establish an
individual class correspondence.

Start with `Classifier_Ranking_Coverage`. Within a compatible block, the
analysis intersects available methods and excludes incomplete or ambiguous
runs. A verified ranking also excludes blocks where different names
refer to the same recorded model, classifier type, architecture, ensemble
members and scientific parameters. Aliases cannot fill a missing method.
It ranks the mean observed score per method per dataset, giving rank
one to the best score and midranks to ties. Spearman correlation and
Kendall tau-b are undefined for a constant ranking. Kendall W accounts for
ties. These measures describe agreement. Individual subsets keep local ranks,
correlations involving that dataset and the shared summaries.

The asymptotic Friedman test requires at least seven methods and the larger
of eleven datasets and the configured minimum source count. Each must be
a distinct declared source with one unique dataset fingerprint and
verified exact real-validation evidence.
Separate Holm families cover all tested omnibus hypotheses and all eligible
two-sided paired sign comparisons in the analysis. The sign tests require
the configured minimum number of nonzero source differences. Inspect both
adjusted probabilities before interpreting any pairwise finding.

### Heterogeneity, pooling and sensitivity

`make ablation-cross-dataset` includes CD13, CD14, CD15 and CD17.
Use `--no-cross-heterogeneity`, `--no-cross-meta-analysis`,
`--no-cross-sensitivity-analysis` or `--no-cross-methodological-robustness`
to omit a study. Their YAML keys under `ablation.cross_dataset.studies` are
`heterogeneity`, `meta_analysis`, `sensitivity_analysis` and
`methodological_robustness`. The separate `meta_analysis.enabled` and
`sensitivity.enabled` switches also control the corresponding outputs.

1. Declare `ablation.source_units` using the actual dataset paths and
   independently justified source names. Repeated runs and multiple
   exports of one dataset do not create new sources. Avoid padded names
   and duplicate paths, including aliases that resolve to the same root.
   A fingerprint assigned to conflicting sources blocks inference in
   that design. Different datasets may share a declared source.
2. Inspect the support records in `CD13_Heterogeneity` or
   `CD14_Meta_Analysis`. Each `variance_key` binds the exact design, site,
   source unit, paired changes, fingerprints and source artifact digests.
   Changed evidence requires a new review. Only exact grade A real
   validation comparisons with distinct source units and dataset hashes
   qualify. Every contributing site needs a declaration.
3. If a reviewed external analysis provides the sampling variance of
   that **paired mean change**, add a record under
   `ablation.cross_dataset.sampling_variances`, keyed by the full
   `variance_key`. Record `source_unit`, `variance`, `sample_size` (at least
   two independent sampling units), `method` (`paired_bootstrap`,
   `paired_analytic` or `paired_jackknife`), a traceable `evidence` reference
   and `verified: true`. Verification is a researcher attestation.
   Review the sampling design, clustering and shared control covariance
   before declaring a value. Never substitute seed dispersion or the
   standard error itself. Declarations are included in saved settings.
4. Rerun with the reviewed settings. Inspect all exclusion reasons.
   `insufficient_sampling_variance` means the variance evidence is
   incomplete. The numerical range for variance is 1e-30 through 1 on
   the squared native score scale. The larger of the general and
   meta-analysis independent-source minima applies, with a floor of five.

```bash
make ablation ARGS="--meta-estimator paule_mandel --meta-minimum-independent-sources 6 --meta-confidence-level 0.95"
make ablation ARGS="--no-meta-prediction-interval --no-sensitivity-leave-one-dataset-out"
```

The default estimator is restricted maximum likelihood (`reml`).
CD13 reports Cochran's Q, its chi-square probability, I², between-source
variance and its Q-profile interval where defined. I² is undefined at
zero Q. CD14 pools signed differences using inverse total variance
weights and a modified Knapp–Hartung interval with a unit floor on the
variance multiplier and k − 1 degrees of freedom. For positive estimated
heterogeneity, the optional approximate prediction interval uses k − 2
degrees of freedom. Interpret it only for exchangeable populations and
approximately normal random effects. Small studies provide weak evidence
about heterogeneity. Interval bounds are left on the untruncated scale.
See the [metafor estimator reference](https://wviechtb.github.io/metafor/reference/rma.uni.html).
The numerical tests compare both fits to independent reference values.

CD15 removes one dataset or all members of a declared source and
recomputes the equal-dataset mean. Relative change divides the signed
change by the absolute full mean. Values within 2.22 × 10⁻¹⁶
of zero have no reliable direction or percentage denominator.
With two datasets, the exercise is descriptive and limited. When a full
model exists, inspect each reduced model's eligibility and intervals
separately. Use `sensitivity.leave_one_dataset_out` and
`sensitivity.leave_one_source_out` to select omissions. CD17 compares
the descriptive mean with stricter validation support and, where all
units are declared, equal source weights.

### Dataset characteristics and historical efficiency

Run `make ablation-cross-dataset` for enabled studies. Use the switches below
to omit a study independently or set its key under `ablation.cross_dataset.studies`
to false.

| Study | YAML key | CLI override |
| --- | --- | --- |
| CD11 | `computational_efficiency` | `--no-cross-computational-efficiency` |
| CD12 | `pareto_efficiency` | `--no-cross-pareto-efficiency` |
| CD16 | `dataset_associations` | `--no-cross-dataset-associations` |

CD11 requires matching `Hardware`, `operating_system`, `thread_count`,
`accelerator` and `timing_scope` on both endpoints and across sites.
Document the processor and any GPU in the hardware field. Recorded
`concurrent_workload` must also agree. Use positive measured
`training_time_s` with `n_samples_train` or `inference_time_s` with
`n_samples_test`. Include both the predictive score and the timing
metric if applying a metric filter. Timing values reconciled from
duplicate records with inconsistent contexts are excluded from shared
cost comparisons. Mean seconds per sample use the
actual count at each endpoint. Total overhead and speedup compare
equal-dataset averages of raw seconds. Gain per additional second
requires a positive time increase. Current ablation telemetry never
supplies experiment timings.

CD12 compares one matched reference and its alternatives on common
support. A point is dominated when another has equal or better predictive
performance and equal or lower normalized cost with at least one strict
improvement. The observed frontier depends on the available methods.

CD16 reads existing Dataset Descriptor results via experiment metadata.
A unique `Dataset Name` must match the experiment's recorded `dataset`
exactly. Missing, ambiguous and cross-file summaries cannot fill a
per-file measurement. Recorded counts, file size and minority fraction
can be compared with direction-adjusted changes. No raw data is opened.
Spearman and Kendall tau-b describe rank association. Exploratory
Spearman tests use 9,999 two-sided permutations with a fixed local seed,
a plus-one correction and Holm adjustment across tested comparisons.
Check the leave-one-out correlation range. Association cannot establish
a causal effect.

Use `--associations-minimum-independent-sources 12` to increase the
threshold or `--no-associations-enabled` to disable the analysis.
The corresponding `associations` keys are `minimum_independent_sources`
and `enabled`. The minimum is ten independent declared sources with
different fingerprints, verified exact matching and real validation.
This floor cannot guarantee adequate power.

### Scientific plot examples

Read `Scientific_Eligibility` with the detailed study tables. Its counts
refer to exported rows and explicit exclusions. Empty tables carry a
missing-evidence reason. Plot previews select bounded groups, with
one-based source rows in the manifest. Correlation matrices show at most
eight sites and reference only the displayed pairs. Use PNG or SVG exports and
dataset and classifier filters to change the selection.
These renders use controlled test fixtures and illustrate separate
designs. They are examples only.

![Component and interaction examples](shared-effects.webp)

The critical-difference panel requires a Holm-adjusted Friedman
probability below 0.05 and untied ranks for at most 12 methods. The
exploratory Nemenyi distance applies within the displayed cohort, as in
[Demšar's multiple-dataset comparison](https://www.jmlr.org/papers/volume7/demsar06a/demsar06a.pdf).
Use the separate adjusted paired tests for sign comparisons.
Forest panels show approximate normal source intervals and the adjusted
pooled interval only for supported fits.

![Ranking and heterogeneity examples](shared-models.webp)

![Association, cost, influence and eligibility examples](shared-costs.webp)

### Combined report contents

Choose a mode with `make ablation ARGS="--combined-report --combined-report-mode compact"`
or set `ablation.reporting.combined_report_mode` in YAML. The mode selects
tables only when combined publication is active.

| Mode | Contents |
| --- | --- |
| `compact` | Dataset references and study availability plus shared coverage, comparisons, equal-dataset means and available inference when shared analysis is active. Both supplied configurations select this mode. |
| `standard` | Consolidated effects, inventory, coverage and shared comparisons. Omitting the mode preserves this historical setting. |
| `full` | Consolidated observations, study evidence, effects and coverage. Disable individual reports to make a self-contained snapshot without local dependencies. |
| `index` | Dataset references and study availability only. Shared results require individual subsets. |

Enable CSV or JSON for compact, index and full. Compact inference uses
`inference_design` for the stricter statistical grouping. Each support
entry identifies a dataset, source unit, observation pairs and matching
`shared_designs` in the descriptive summary when applicable.

Compact and index require individual reports. Keep the referenced snapshots
available. A compact mean gives each included dataset one vote regardless
of run count. The pair count describes evidence volume and does not count
independent sources. An empty shared table can indicate incompatible designs.

In the architecture viewer, select **Results-only ablation**. The earlier
[desktop](publication-previous-1440.webp) and [mobile](publication-previous-430.webp)
views link to maintenance commands. The current view links to
isolated measurements in `benchmark.py` on
[desktop](publication-after-1440.webp) and [mobile](publication-after-430.webp).

## Select intermediate storage

```bash
make ablation ARGS="--execution-strategy memory"
make ablation ARGS="--execution-strategy streaming --chunk-size 500 --fetch-size 250 --memory-budget-mb 512"
make ablation ARGS='--execution-strategy disk --temporary-directory "/path/to/private scratch" --temporary-storage-budget-mb 2048'
```

Choose storage with `ablation.execution.mode` or `--execution-strategy`.
The existing `--execution-mode` still selects a historical experiment
mode. Explicit `memory` uses the original reader. Both `streaming` and
`disk` use a private SQLite database per analysis attempt. Inventory-only
commands retain their existing behavior.

The default `auto` strategy chooses storage again on each stable-read
attempt. It uses the smaller of the configured memory target and available
RAM when the platform exposes that value. It selects streaming when ten
times the candidate file bytes reaches this target. This heuristic allows
eight times the input bytes for retained structures with 20% headroom.
Archive inputs choose streaming regardless of compressed size. Turning off
streaming or disk spill keeps automatic selection in memory. An explicit
request for disk or streaming with either switch off is rejected.

Disk telemetry records the selected `storage_strategy`. A storage failure
stops the refresh without retrying in memory. An operator can select memory
explicitly after checking available RAM. The heuristic cannot predict
group sizes or enforce a hard RSS ceiling. See [validation results](benchmarks.md)
for measured trade-offs.

CSV and JSONL input passes through a bounded member buffer. Decoding
preserves logical record numbers, source digests and malformed-tail
diagnostics. ZIP files use the same inventory and decoded byte limits.
JSON documents still use the bounded whole-document parser. Candidate
records, origins, conflicts and factor memberships are indexed on disk.
One comparison group is retrieved at a time. The scientific comparison
limit remains in force. The disk-backed strategies also index directed
interaction edges and deduplicate metric comparisons across studies.
Each effect retains its ordered observation pairs. Statistics use one
complete group at a time for exact medians and interpolated quartiles.
A group that exceeds the configured serialized size fails the refresh.
Narrow the selection or increase the budget before retrying.

Verified independent sources contribute one mean each. Bootstrap sampling
retains the configured seed, design order and batches of up to 64 draws.
The complete family of eligible tests enters Holm correction before
publication. A capacity failure never reduces the number of draws,
observations or tests. Repeated measurements cannot add independent units.

CSV and JSON exports use a deterministic column union and stream rows into
the staged snapshot. The writer hashes the bytes and checks the finished
files again before promotion. Markdown and LaTeX summaries read effects
in order. Categorical previews retain their displayed rows and full counts.
Selected observations, study tables, shared designs, scatter points and
the complete test family can still allocate memory above the soft target.
The budget is not a process RSS cap.

Configure `ablation.execution.streaming` with the following keys.
CLI options replace underscores with hyphens and begin with `--`, except
that `enabled` uses `--streaming-enabled`. Boolean flags accept `--no-`.

| Key | Initial value | Meaning |
| --- | --- | --- |
| `enabled`, `spill_to_disk` | true | Required by explicit streaming and disk modes |
| `chunk_size` | 1000 | Maximum record interval between ingestion capacity checks |
| `fetch_size` | 1000 | Maximum records per replay batch |
| `memory_budget_mb` | 1024 | Soft memory target in MiB for batches and serialized groups |
| `temporary_storage_budget_mb` | 4096 | Scratch budget in MiB |
| `minimum_free_disk_mb` | 2048 | Free disk reserve in MiB |
| `temporary_directory` | null | Existing private scratch parent outside the selected datasets, or system temporary storage |
| `cleanup_temporary_files` | true | Remove this attempt's workspace after closing the database |

Capacity failures abort the refresh and preserve the previous publication.
SQLite journals, file allocation and concurrent processes can affect
observed space. If diagnostics require retention, explicitly use
`--no-cleanup-temporary-files`. The reported directory can contain
sensitive experimental measurements. Protect it and remove it after
investigation. A forced process termination can leave private scratch
files. A retry always creates a new directory.

## Reuse verified results

Run `make ablation ARGS="--verbose"` to see refresh decisions. Use
`make ablation ARGS="--force"` for a fresh calculation from saved results.
Each new manifest records seven hashes under `refresh.fingerprints`.

| Domain | Consequence of a change |
| --- | --- |
| Source | Rebuild affected local studies and dependent shared analyses |
| Scientific | Rebuild changed matches or recalculate statistics on eligible matches |
| Cross-dataset | Recalculate shared designs and dependent summaries |
| Reporting | Republish the requested tables, formats and figures |
| Execution | Keep verified scientific reports across worker, strategy and budget changes |
| Maintenance | Keep verified reports when retention settings change |
| Telemetry | Keep verified reports and record the new monitored execution when enabled |

The manifest describes the execution that created the snapshot. A verified
hit leaves that immutable record intact. The selected source signatures,
implementation and library versions, settings, generation and output checksums
must agree. Code changes invalidate prior calculations conservatively.

When only formats or plots change, complete verified JSON tables can feed
the new exports directly. The writer replaces combined references with
the new individual snapshot identifiers. For a changed selection, the reader
normalizes saved inputs again for context and checks identities before
reusing unchanged local comparisons. It recalculates dependent shared
estimates and the complete hypothesis family. The `refresh.local_evidence`
and `refresh.reuse` maps use hashed dataset identifiers. Older snapshots,
missing intermediate tables, CSV-only publications or capacity constraints
can require recomputation. Inspect verbose output for the reason.

Disk-backed readers adjust future batch sizes using available process
headroom when RSS is measurable. The reader checks serialized group sizes
separately. Replay falls back to recalculation when the required JSON
exceeds a quarter of the configured soft target in disk-backed modes.
Automatic strategy selection remains on the compatibility baseline pending
the repeated equivalence and performance checks.

## Measure resource use

Run `make ablation ARGS="--verbose --resource-monitoring --resource-sampling-interval 1"`
for a JSON diagnostic on standard error. Use `--no-resource-monitoring` to
disable it. Both YAML files enable monitoring at one-second intervals.
The CLI overrides `ablation.resources` and accepts intervals from 0.01 to
86,400 seconds. Shorter intervals increase sampling work. Use
`make ablation-help` for the individual CPU, memory, disk, execution time,
process tree, dataset, stage and system context controls. Monitoring
settings do not change scientific identity or invalidate a current report.

- Wall time uses a monotonic clock around refresh, including cache checks
  and retries. UTC timestamps describe the measurement window. Nested
  stages are inclusive and cannot be summed. Dataset processing covers
  normalization through matching. Parsing, hashing and local export have
  separate dataset labels. Shared costs remain unassigned.
- Process CPU time includes threads. One busy core is 100 percent.
  Average core use is CPU seconds divided by wall seconds. System CPU
  percent uses total host capacity. A zero duration has no utilization.
- RSS uses MiB. The arithmetic mean and sampled peak include initial and
  final readings. Brief spikes can be missed. The operating system high
  water mark covers the process lifetime on Linux and macOS. Tree RSS
  adds descendants and may count shared pages multiple times. Stage
  boundary readings are absolute process sizes. System swap is host-wide.
- Input bytes count selected files once, including ZIP container sizes.
  The optional process read counter measures operating system I/O for the
  whole analysis. Missing counters appear as null. Snapshot bytes include
  manifests and exclude mutable pointers and maintenance logs. Peak staged
  bytes cover complete temporary publications before promotion. Retained
  snapshot bytes use the locked inventory after publication. Cache hits
  report verified reuse separately and skip a full retention inventory.
  Reclaimed bytes measure logical file sizes at successful removal.
  Free space is measured on the configured output or dataset root volume.
- `--no-resource-include-system-context` omits host CPU and memory
  context. `--no-resource-per-dataset` omits dataset labels from resource
  measurements. Ordinary verbose logs can still include local paths.

### Preserve and read execution history

```bash
make ablation ARGS="--resource-samples --resource-plots"
make ablation-resources
make ablation-resource-history
make ablation-resources ARGS='--report-root "Datasets/example/ablation"'
```

The last three commands read saved measurements without starting an
analysis. The latest command returns one JSON object. History lists one
object per execution, newest first. Use `--output-dir` for a custom
output tree or `--report-root` for an exact publication. Human-readable
summaries use standard error in interactive terminals and verbose mode.
Use `--quiet` to suppress them.

Each successful monitored refresh with selected inputs has its own
execution ID, including verified cache hits. The combined publication
owns `resources/` when enabled. Otherwise each selected individual
publication stores the same execution ID and shared costs. Count that
execution only once. The history command deduplicates these copies.
Resource files have independent lifetimes and do not participate in the
scientific manifest, identity, or retention graph.

- `resources/current.json` is the authoritative index. The CSV and JSONL
  files named `Execution_History` are derived views. A later publication
  refreshes these views if a write was interrupted.
- `resources/executions/<id>/` holds `Resource_Summary` in CSV and JSON,
  and applicable stage, dataset and storage CSV tables. Dataset IDs are
  one-way tokens of the scientific dataset keys. Shared stages have no
  dataset ID. Machine architecture requires `include_hardware_details`
  and system context. No host name or hardware serial is collected.
- In `ablation.resources`, `export_summary` and `export_history` default
  to true. Override them with `--no-resource-summary` or
  `--no-resource-history-export`. The latest measurement is still indexed
  when any export is enabled. Disabling all exports leaves history alone.
- `export_samples` and `generate_plots` default to false. Enabling either
  retains the sample series in memory for the run. Only the first writes
  `Resource_Samples.csv`. The second produces `plots/Resource_Usage.png`
  when timing or process data is available. Scientific plots have their
  own independent control.
- `history_retention.keep_last` defaults to 100 and
  `history_retention.max_age_days` to 90. Override with
  `--resource-keep-last` or `--resource-max-age-days`. Both limits apply
  on publication. Expiration checks ownership, file names and checksums.
  A pending journal recovers interrupted promotion or expiration under
  the resource lock. Modified and unknown files stop pruning. A resource export
  failure prints a diagnostic and leaves the scientific report usable.

[View an example resource chart](resource-usage.webp) from a small test fixture.
Its values describe that fixture only.

## Inspect evidence

Read `ablation/current.json` inside the selected dataset. New publications use
`ablation/YYYY-MM-DD-HHh-MMm-SSs-{hash}/`. For example, a publication
at 10:20:08 UTC on 29 December 2026 could contain

```text
ablation/
  current.json
  2026-12-29-10h-20m-08s-0d8f2e6c54ee4f57a6ca1f423ff9eab2/
    manifest.json
    Summary.md
```

Use the relative leaf in `locator.directory` (locator version 1). The suffix
is the original `snapshot` identifier, 32 lowercase hexadecimal digits from
UUID4. The manifest records the same UTC second in `published_at`, for
example `2026-12-29T10:20:08+00:00`. The pointer's SHA-256 `digest` covers
the manifest including this timestamp. The timestamp does not enter the
scientific cache key. The pointer determines the current generation even
when the clock moves backwards. Concurrent writers hold the refresh locks
through promotion. Distinct IDs may share a second. A collision leaves the
current pointer unchanged.

For a pointer without a locator, look for a single verified
`snapshots/<snapshot>/` or `<snapshot>/` under the same root. An unchanged
incremental run keeps that location. No migration is required. Run
`make ablation-verify` before using historical reports. A missing, ambiguous
or redirected location cannot supply verified evidence. Maintenance stops
when repeated IDs would make a pin or cleanup decision ambiguous. Use each
combined reference's own locator and digest to open the original individual
report, even if its current pointer has advanced.

A custom output parent
uses `Reports/ablation/datasets/<dataset-hash>/` for individual pointers.
ZIP reports use the same structure under the configured root by default.
When enabled, the joint pointer lives directly under the output parent's
`ablation/`. The joint Datasets table references the exact individual
publications when those are enabled. Follow these references
when comparing reports across refreshes.

1. Check **Source_Files** for digests, roles and read errors. **Datasets**
   counts selected observations. **Observation_Audit** identifies duplicate
   evidence, conflicts and excluded records. Trace observation identities
   through **Observations** and its origins.
2. Read **Run_Coverage**, **Experiment_Coverage** and **Missing_Experiments**
   before interpreting a gap. Coverage precedes observation filters. A plan
   can establish an expected denominator. An absent plan cannot establish
   that every combination was scheduled.
3. Inspect **Study_Availability** and **Excluded_Comparisons**. A missing
   score or an unsupported study supplies no zero-valued observation. A
   Stacking cache can contain only individual classifiers.
4. Use **Effects** and the study tables for estimates and contributing pairs.
   Check **Summary.md** or include **Summary.tex** with the LaTeX
   `longtable` package. See [figure interpretation](figures.md) and
   [dashboard filters and downloads](dashboard.md).

### Reconcile plans and measurements

Read the individual report before pooling datasets. Each run uses its
own runtime plan, cache family and target namespace. The denominator
counts unique tasks after planner exclusions. The numerator requires
one consistent observation with valid weighted F1 per eligible task.
A resource delay stays pending. A failed persistence event records a
write failure and says nothing about whether training succeeded.
Conflicting plans, unreadable plan members and absent plans cannot
establish a denominator. A run with no eligible tasks has no fraction.
Never multiply a single plan by the number of anticipated runs.

In `Experiment_Coverage`, read `category`, `reason`, `resolved_status`
and `metric_source` together. Repeated records contribute to
`duplicate_count` separately. Repeated declarations retain the legacy
`ambiguous_plan` display status even when their effective status is
known. Check `Plan_Errors` and `Observation_Audit` for conflicts.
`--exclude-partial-runs` selects completed tasks in complete runs only.

`Metric_Audit` records original gaps, invalid measurements, recovered
values, source digests and remaining gaps for each reconciled observation
before user filters. Sum `missing_macro_f1_score` and
`missing_per_class_f1_scores` separately. A missing score never becomes
zero. Only a linked Stacking raw confusion matrix with verified experiment
dimensions, ordered labels, test size, positive class support and compatible
recorded metrics can supply a score. Macro means give each class equal
weight. Weighted means use true support. Undefined precision contributes
zero. Timing gaps stay open. `Observations.derived_metrics` marks computed
fields in the analysis copy. Original files stay unchanged. Standard and
full combined reports include the audit. Use individual reports for
observation details with compact or index output.

### Compare supplied inventories

Use two approved results-only [bundle manifests](../zenodo.md) on a
POSIX filesystem. Supply the exact JSON files privately. The comparison
does not read archive members, query a repository or verify publication.
Use a fresh output path in an existing directory outside the source trees.

```bash
make ablation-compare ARGS='--local-inventory "Review/local.json" --publication-inventory "Review/public.json" --inventory-output "Review/difference.json"'
```

Explicit CLI settings override YAML under `ablation`. Choose the comparison
action with Make or `--compare-inventories`. Source switches govern ordinary
analysis. The comparison reads only the two named inventories.

| CLI | YAML under `ablation` | Default |
| --- | --- | --- |
| `--local-inventory` | `inventory.local_inventory` | Required for comparison |
| `--publication-inventory` | `inventory.publication_inventory` | Required for comparison |
| `--inventory-output` | `inventory.inventory_output` | Standard output, also selected by `-` |
| `--dashboard-events` / `--no-dashboard-events` | `sources.dashboard_events` | On, plan and persistence evidence |
| `--confusion-matrices` / `--no-confusion-matrices` | `sources.confusion_matrices` | On, raw counts |
| `--experiment-metadata` / `--no-experiment-metadata` | `sources.experiment_metadata` | On, required for recovery |

The report binds each manifest by SHA-256, preparation date, archive digest,
selection and revision when present. Compare included paths within shared
dataset scopes. Inspect exclusions, changed digests and paths present on
only one side. Paths outside shared scopes cannot establish missing files.
An empty overlap provides no evidence of agreement. A manifest can describe
a partial collection. Even identical declarations cannot prove archive
availability or the contents of a live release. Review paths before sharing.

### Supported inputs

Discovery recognizes saved result paths and stage directories, including
Stacking and cache_results. The [readers](../../utils/ablation/readers.py)
classify CSV, JSON and JSONL by fields and context. A Stacking table uses
`model_name`, `feature_set` and `execution_mode`. A logical run filename
can supply a missing run ID. Contradictory IDs fail validation. Evaluation
exports can carry classifier names and test scores. A ranked summary cannot
stand in for repeated observations.

Plans and events describe coverage. Raw confusion counts can supply
class evidence when their identity and ordering agree. Normalized matrices,
backups, existing statistics and summaries cannot add independent repeats.
Optimization trials, generator histories, feature metadata and importances
support only the studies that can interpret them. Check the recorded role
and errors for historical or unsupported schemas. Conflicting predictive
measurements are quarantined. Timing-only disagreements can leave the
predictive scores usable while withholding disputed timings.

ZIP processing reads members without extraction. Use stored or deflated
members, unique safe relative names and no links or encryption. Review
`limits` for member bytes, archive bytes, member count, rows and cells.
A rejected archive can stop the invocation. A damaged individual record
can instead appear as a diagnostic. Never point discovery at untrusted
live directories or use a private export as a public release without review.

## Read effects

The matcher holds the recorded evaluation context and other controls fixed
within a run. Review [the matching rules](../../utils/ablation/matching.py)
when deciding whether the historical metadata supports your claim.

| Grade | Interpretation | Treatment |
| --- | --- | --- |
| A | Matching controls and explicit membership evidence | Eligible for strict comparisons |
| B | Recorded controls match but membership verification is incomplete | Descriptive pairs unless strict matching excludes them |
| C | Missing level or ineligible evaluation context | Exclude |
| D | Ambiguous level or incompatible pair | Exclude |
| E | Missing counterpart or requested reference | Exclude |

Grade A requires task and class evidence, dataset, training and held-out
membership digests, feature and parameter records and a seed. The reader
cannot independently verify the producer's split construction. Timing
comparisons also require the same recorded hardware. Use `--strict-matching`
to reject metadata-only pairs. A matched difference remains observational.

A signed delta is candidate minus reference. For example, hypothetical
accuracy changing from 0.80 to 0.82 gives +0.02, or two percentage points.
Relative change is +2.5% in this example. Zero baselines are omitted from
relative means. A negative time delta can indicate improvement. Inspect the
metric-specific sample count, spread, win and tie counts and provenance.

### Check a saved comparison against run records

Use the same local [provenance store](../provenance.md) as the producer.
Ablation reads saved results, including ZIP members, and local manifest
records. It never opens the original training CSV or loads estimators.
An explicit CLI value overrides the corresponding top-level YAML key.

| Make argument in `ARGS` | YAML key | Default and effect |
| --- | --- | --- |
| `--enable-provenance` / `--disable-provenance` | `provenance.enabled` | True. Disabling skips optional store reads. Inline checks remain active. |
| `--provenance-dir PATH` | `provenance.directory` | Null selects `~/.local/state/ddos-detector/provenance`. Use a dedicated directory on a system supporting descriptor-relative, no-follow reads. |
| `--provenance-policy compatibility` / `--provenance-policy strict` | `provenance.policy` | Compatibility keeps historical rows readable. Strict requires enabled reading, a complete store and verifiable classification outputs. |
| `--strict-matching` / `--no-strict-matching` | `ablation.matching.strict` | False. Enable to publish only grade A pairs. This controls pair eligibility independently of store validation. |

```sh
make ablation ARGS='--dataset-path "saved results" --provenance-dir "run records" --strict-matching --no-plots'
```

1. Inspect `Source_Files` and `Observation_Audit`. A fingerprint identifies
   the evidence checked for an output. A matching recorded SHA-256 binds
   the saved bytes. The verifier checks the linked start, attempt state,
   cache use, event completeness, unique source, evaluation split and
   run-specific seed. A changed store is checked again before publication.
   Existing size, count, row and cell limits also bound manifest scans.
2. A file can contain results from earlier runs. Only a row explicitly
   carrying the matching `provenance_attempt_id` (32 lowercase hexadecimal
   characters) can obtain missing source, split digests or seed from that
   attempt. This field is optional. Never retrofit it from a lookup.
   Ordinary exports without a row link need their own evidence. Matching
   counts, labels, timestamps or filenames alone cannot verify membership.
3. Check the reason on each comparison and in `Excluded_Comparisons` or
   `Missing_Experiments`. A missing store leaves independent historical
   evidence eligible under compatibility. An unresolved explicit link,
   ambiguous output, partial record or cache lookup caps support at B.
   A known conflict excludes the comparison. The run audit covers the
   evidence link. Grade A additionally requires the task, classes, feature
   list, scientific settings and a distinct observed factor change.
   Augmentation requires growth within the requested training allocation.
   Two positive doses must admit at least one common original training
   count. A limited pool can supply fewer rows than requested, so the
   realized increase need not equal the requested quota. Recorded counts
   and hashes cannot prove the absence of leakage.
4. Compare the report generation and input fingerprint after a refresh.
   A changed matching record invalidates the affected analysis. Unrelated
   valid outputs do not change its fingerprint. Historical and pinned
   reports retain their original grades and remain readable.

### Study selection

| Question | Study keys |
| --- | --- |
| Which representation changed? | feature_selection, feature_extraction, feature_groups, feature_reduction |
| Which training data changed? | augmentation, augmentation_ratios, augmentation_methods |
| Which model or settings changed? | hyperparameters, classifiers, stacking, ensemble_composition, deep_learning |
| Do compatible contrasts recur? | pipeline_components, interactions, stability, cross_dataset |
| What does secondary evidence show? | per_class, computational_efficiency, pareto, optimization_convergence, generator_convergence, xai_agreement |

A positive ratio against zero tests augmentation. Two positive ratios
compare doses. Group and ensemble membership comparisons require one
changed member. An interaction needs compatible observations at all four
corners of a two-factor contrast. Cross-dataset analysis compares shared
designs after within-dataset matching. It cannot pair arbitrary best scores.

### Statistical eligibility

The [statistics module](../../utils/ablation/statistics.py) reuses the
Stacking metric summaries and augmentation bootstrap and Holm functions.
The pair mean describes recorded differences. Repeated seeds do not
supply independent sources. Leave `ablation.source_units` empty unless
independence is justified. Map each dataset path to a stable unit name,
using the same name for dependent repeats. For archives use the exact
dataset identifier printed by the CLI, including the archive and member root.

Only grade A pairs with a reference population of `real_validation` and
a declared unit contribute to inference. Differences are averaged within
unit and design before giving units equal weight. The default minimum is
five units. The default bootstrap uses 2,000 iterations, seed 42 and 95%
confidence. A two-sided sign test needs at least the minimum number of
nonzero units. Signed ranks additionally require `statistics.symmetric`,
no zeros and no tied absolute differences. Holm correction covers the tests
in the invocation. Check the inference status and source count separately
from pair counts. Avoid selecting configurations on held-out test results.

## Recover

- **No results** — Check the root, stage names, exclusions and archive
  layout with a dry run. Check `enabled` and any workflow gate.
- **Missing contrasts** — Remove restrictive filters, inspect the evidence
  grades and check coverage. Narrow a large selection if the comparison
  budget is exhausted. Do not lower evidence requirements to create a claim.
- **Changing inputs** — The reader retries an unstable inventory once.
  If the command exits with status 2, inspect the diagnostic and rerun after
  the producer settles. A lock timeout also returns 2. Leave active locks
  and experiment recovery files alone.
- **Stale reports** — An unchanged run verifies source, settings, analysis
  and output fingerprints before reuse. A changed selection can rebuild
  all reports because estimates can pool sources. A damaged export or
  mixed generation triggers a rebuild. For an unrecognized pointer, choose
  a fresh output parent and preserve the old directory for investigation.
  See [publication and recovery](../architecture/README.md#refresh-during-an-experiment).

For reproducibility retain the revision, invocation, effective configuration,
source hashes, snapshot manifest and selected table rows. Review local paths
and labels before sharing. To extend a schema, add a bounded fixture and
update discovery, role detection and normalization. To add a study, register
it in [studies.py](../../utils/ablation/studies.py), align configuration,
document its required controls and test both matched and missing evidence.
Verify deduplication, strict mode and identical incremental and forced tables.

## Inspect saved generations

Run `make ablation-snapshots` to list generations or `make ablation-verify`
to check the selected inventory. Both print one JSON record per generation
unless `--quiet` is set. A missing publication, invalid pointer, ambiguous
identity, checksum failure or unresolved reference returns a nonzero status.
These commands share the writer lock while inspecting each selected root.
They do not run scientific analysis or load experiment data.

Use `make ablation-storage` to additionally write `Storage_Inventory.csv` and
`Storage_Inventory.json` under each verified root's `maintenance/` directory.
Logical and allocated bytes cover files in each snapshot, including the
manifest. Allocated bytes are null when the platform lacks block counts.
Invalid generations can have incomplete counts. A historical manifest without
a retained pointer permits internal consistency checks only.

By default, discovery searches the configured dataset tree. Use the original
`--output-dir` for a custom publication or select exact report directories
with repeated `--report-root` arguments through `ARGS`. These override
`ablation.inventory.report_roots` in YAML. Include all referenced individual
roots when verifying a combined publication. References are resolved by
dataset, version and digest within this selection. A false referenced flag
cannot establish the absence of external references or permission to delete.

Explicit dataset or output selectors override configured report roots.
For custom output with `--dataset-path`, give the exact dataset directory
used at publication. This inspects only the corresponding individual root.
Use `--output-dir` alone to inspect the complete custom publication tree.
Do not combine explicit report roots with dataset or output selectors.
Inspection remains available when scientific execution is disabled.

### Locate the verifier in the architecture viewer

Open **Ablation snapshots** in the [experimental path](../architecture/README.md).
The verified sources panel links to the exact code revision. Older viewers
link to the figure renderer in the third position. The inspection view links to
`inventory.py` for reference resolution and export integrity. In the current
retention view, open `retention.py` for policy decisions or `cleanup.py` for
the quarantine and recovery sequence.
The layout below shows where to find the same links on smaller screens.

| Viewer | Desktop | Mobile |
| --- | --- | --- |
| Earlier publication view | [Desktop](inspection-before-1440.webp) | [Mobile](inspection-before-430.webp) |
| Snapshot inspection | [Desktop](inspection-after-1440.webp) | [Mobile](inspection-after-430.webp) |
| Retention and cleanup | [Desktop](retention-1440.webp) | [Mobile](retention-430.webp) |

## Retain and protect snapshots

Run `make ablation-cleanup-dry-run` before changing a retention policy. Each
JSON line reports a generation, age in days, logical bytes, pin status,
decision, reason and any remaining storage excess in bytes. The preview
takes refresh locks but never moves generations or changes retention state.

```sh
make ablation-snapshots
make ablation-pin ARGS="--snapshot-id $SNAPSHOT_ID"
make ablation-cleanup-dry-run ARGS="--keep-last 5"
make ablation-cleanup ARGS="--keep-last 5"
make ablation-cleanup-dry-run ARGS="--retention-policy age --max-age-days 30"
make ablation-cleanup-dry-run ARGS="--retention-policy size --max-size-mb 5120"
make ablation-unpin ARGS="--snapshot-id $SNAPSHOT_ID"
make ablation ARGS="--no-auto-cleanup"
```

Set `SNAPSHOT_ID` to the exact 32-character version from the inventory.
Use repeated `--report-root` selectors to disambiguate copies and include
all dependencies. Never remove directories to resolve an ambiguous ID.

| Policy under `ablation.retention` | Behavior |
| --- | --- |
| `disabled` | Preserve all generations |
| `latest` | Preserve current and recovery generations |
| `count` | Retain the newest `keep_last` valid generations, default three |
| `age` | Expire generations older than `max_age_days` |
| `size` | Apply `max_size_mb` in MiB of logical files per root, oldest first |
| `hybrid` | Apply count and any configured age and size limits together |
| `manual` | Apply the count limit only through explicit cleanup |

Protection always takes precedence. The default `minimum_valid_snapshots`
is two. Pinned or referenced generations can increase the retained count.
The size limit excludes maintenance files and cannot override protection.
Inspect `unmet_bytes` when a limit cannot be met. New publications register
only their own versions and original root set. A missing registration
protects historical generations. There is no automatic migration.
With a partial root selection, registrations involving absent roots are
protected. An incomplete dependency graph blocks cleanup.

Automatic cleanup requires `enabled`, `automatic_cleanup` and
`cleanup_after_success` under retention. It follows verification of a
fresh publication while the writer holds all selected leases. An unchanged
incremental hit leaves generations untouched. Changes to maintenance
settings alone do not invalidate scientific results. Inspection and cleanup
coordinate with writers using the same ordered locks. Independent readers
that do not acquire these leases should pin the version before long reads.

The `maintenance/` directory holds registration and pin state, a quarantine
journal, `Snapshot_Retention.csv` and `.json` plans and
`Cleanup_History.csv` and `.jsonl` receipts. Creation times are UTC Unix
seconds recorded at registration. Reclaimed bytes count removed logical
files. Allocated bytes use filesystem block counts where available and
cannot predict free space on shared or compressed storage.

After interruption, run `make ablation-cleanup` with the same scope.
An uncommitted move is restored before planning. A committed removal
resumes only after checks on retained reports and remaining files.
A damaged journal, unsafe redirect or corrupt publication stops maintenance.
Preserve the affected directories and recover from verified backups.
Maintenance errors after successful publication are reported on standard
error and leave the published scientific result available.
