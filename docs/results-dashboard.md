# DDoS-Detector Results Dashboard

The results dashboard is an independent, local-first Streamlit
application for exploring persisted experiment artifacts.

It does not import or start the training entry points.

## Installation

Create an independent virtual environment:

    python3 -m venv "$HOME/.venvs/ddos-results-dashboard"
    "$HOME/.venvs/ddos-results-dashboard/bin/python" -m pip install \
        -r requirements-dashboard.txt

## Startup

From the repository root:

    export DDOS_RESULTS_ROOT="$PWD/Datasets"
    "$HOME/.venvs/ddos-results-dashboard/bin/python" \
        -m streamlit run Dashboards/app.py \
        --server.address=127.0.0.1 \
        --server.port=8501 \
        --browser.gatherUsageStats=false

Open http://127.0.0.1:8501.

For remote execution, prefer SSH port forwarding rather than
exposing an unauthenticated Streamlit server to a network.

## Producers

The dashboard recognizes default result locations for:

- Dataset Descriptor
- Dataset Converter
- Genetic Algorithm
- Hyperparameter Optimization
- PCA
- RFE
- Extra Trees
- Stacking
- WGAN-GP

Use the producer and dataset selectors to navigate result artifacts.
CSV and compatible JSON histories provide interactive analytics.
Existing PNG and JPEG reports can be viewed directly.

Raw converted datasets are inventoried but not opened.

## Safety

- No training or inference is executed.
- No experiment cache is rewritten.
- Pickle, joblib and model checkpoint contents are not deserialized.
- Symbolic-link traversal is rejected.
- Result files have a 32 MiB read limit.
- CSV previews are limited to 50,000 rows. Full size-bounded single-metric summaries are available for truncated CSV files; cohort comparisons still require complete observations.
- Research charts use the configured plot budget (default 5,000) with endpoint-preserving display sampling; analytical exports retain complete computed tables.
- Inventory discovery is limited to 150,000 examined file entries.
- The dashboard binds to loopback by default.
- CSV exports neutralize spreadsheet formula prefixes.

The dashboard is intended for a trusted local filesystem.
It is not a hardened multi-tenant web service.

## Scientific interpretation

Each artifact is explored independently. Exported observations,
cached observations and repeated-run statistical reports are not
automatically concatenated or treated as independent experiments.

Group statistics are descriptive. Identical metrics from different
producers may use different test populations and averaging policies.

Use the existing Stacking/Statistics matched-comparison artifacts
for framework-defined repeated-run comparisons.

The dashboard does not infer causal effects, fabricate missing
observations or automatically claim statistical significance.

Primary cache CSVs are displayed as stored snapshots. Backup
recovery and production-level cache identity validation are not
performed by the dashboard.

## Validation

Run:

    python3 -m pytest tests/test_dashboard*.py -q -rs

For an actual result archive:

    python3 -m Dashboards.audit /path/to/CICDDoS2019.zip

The archive audit does not extract samples or checkpoints.
It reports recognized artifacts, CSV/JSON syntax coverage, preview-only reads, oversized and budget-excluded artifacts. Syntax checks are not semantic certification.

With dashboard dependencies installed:

    python3 -m Dashboards.smoke_check

## Current limitations

- Configured nonstandard output paths may need new discovery rules.
- In-place conversion is recognized when the explicit conversion sidecar is available. Historical data without such metadata remains inventory only.
- Research tables are paginated after computation; true paginated raw CSV loading and full multiway cohort analysis beyond the preview limit remain future work.
- Nested JSON schemas may require producer-specific adapters.
- Separate source snapshots are not a global experiment transaction.
- Interactive charts do not replace formal matched statistical analysis.
- Stacking emits scope-bound runtime plans for eligible nonempty runs. The workspace can compare them with manifest-verified observations. Pending is not failure or live execution; lifecycle evidence is not inferred.

## Native Makefile commands

Start the dashboard directly from the repository root:

    make dashboards

The default URL is http://127.0.0.1:8501.
The application automatically opens the system's default browser.
The former `make dashboard` command remains available as an alias.

Optional configuration:

    make dashboard-dependencies
    make dashboards DASHBOARD_PORT=8502
    make dashboards DASHBOARD_HEADLESS=true
    make dashboards DASHBOARD_RESULTS_ROOT=/path/to/Datasets

The independent dashboard environment is configurable through
DDOS_DASHBOARD_VENV.

The dashboard does not depend on the scientific framework's existing
dependencies target.

The launcher checks installed requirements and installs packages only
when the independent environment needs repair or initialization.

The default file watcher uses polling without requiring Watchdog.
Use `DASHBOARD_FILE_WATCHER=none` to disable source watching, or
`DASHBOARD_FILE_WATCHER=auto` to use Streamlit's automatic selection.

Streamlit's welcome and agent-skills advertisements are disabled.
Application errors and genuine runtime warnings remain visible.

Producer-specific research visualizations are available whenever
the selected artifact contains the necessary persisted columns.
Unsupported historical schemas remain visible in the generic explorer.

Stacking statistics are organized using the existing matched-comparison
directories. Raw cache observations and aggregate statistical reports
are not pooled together.

WGAN-GP training histories and quality metadata can be displayed
without loading model weights or generated dataset samples.

The dashboard binds exclusively to the local loopback interface.
Use SSH port forwarding for remote deployments.

This initial implementation is an artifact-driven analytics platform.
Full historical schema coverage and visual parity with the reference
dashboard gallery require further production validation.


## Indexed stacking feature reports

Stacking top-feature CSVs intentionally export an unnamed Pandas
index containing feature names.

For recognized `*_top_features_Run_N.csv` artifacts, the dashboard
presents that index as `feature_name` without modifying the source.

Empty feature reports are also supported. Duplicate headers,
unexpected unnamed columns, invalid feature-report schemas and
inconsistent row widths remain validation errors.

The filesystem reader and archive audit share the same parser.


## Dashboard integration tests

Run the normal scientific test suite from the repository root:

    python -m pytest -v

Run the independent Streamlit integration checks:

    make dashboards-test

The dashboard smoke checker intentionally does not match pytest's
automatic test-module discovery patterns. Streamlit is imported only
when the independent integration check is executed.

## Research analytics expansion

The artifact explorer now has a separate `Research Workspace` and registered
producer-specific scientific analyses. Select a dataset, producer, artifact and
scientific analysis. Research comparisons are deliberately not inferred from
raw cache CSVs: use Stacking `Statistics/Within_Runs/Observations.csv` produced
by the existing statistics exporter. Its manifest and file digests must pass
bounded validation. This is a read-time integrity check, not a guarantee of a
transactional snapshot across the whole running framework.

- Descriptor: class counts and proportions, feature types, missing counts,
  preprocessing measurements and composition.
- GA: explicit selected-feature frequencies and agreement, history and run
  diagnostics, bounded read-only fitness-cache inspection. Active journal/WAL
  databases are refused; no pickle is read. New GA plot generation emits a
  best-effort history JSON sidecar.
- HPO: native trial cache discovery, chronological best-observed objective,
  trial results, observed parameter relationships and recorded trial availability.
- PCA: fitted dimensionality, total explained variance and explicit component
  variance sidecars from future model exports. Historical scalar variance is not
  converted into a fabricated scree plot.
- RFE and Extra Trees: selected features, explicit rankings, cumulative
  importance and observed overlap.
- Stacking: existing framework cohort rankings, repeated-run statistics,
  matched contrasts, timing, Pareto frontiers, class reports, confusion matrices,
  paired tests, Cohen's dz and Holm adjustment on weighted F1 contrasts.
- WGAN-GP: native steps, generator/critic loss, gradient penalty, critic scores,
  Wasserstein estimates, class-quality reports, persisted quantiles and throughput.
- Converter: metadata about future conversion attempts and cleaned input shape;
  these metadata do not establish output row preservation or source integrity.

The workspace compares explicitly selected artifacts (up to eight feature
selection artifacts or four observation reports). It does not infer shared
feature universes or transfer generalization. For completeness, upload a JSON
array of explicitly planned combinations. Each record must contain
`cache_family`, `cache_identity` (the exact eight-element producer resume key),
`experiment_run`, and optionally `skip: true`. Missing rows are pending, not
failed. A valid weighted F1 observation is evidence of completion, not proof of
all downstream artifacts. Running/failed state requires authoritative telemetry.

Example plan (replace all identity fields with your actual producer values):

```json
[
  {
    "cache_family": "Results.csv",
    "cache_identity": ["separate_files", "Original", "original_only", "0.0", "None", "default", "Full Features", "RF"],
    "experiment_run": 1
  }
]
```

### Configuration and exports

Copy `dashboard-config.example.json` to a user-owned path and set
`DDOS_DASHBOARD_CONFIG` to that path. `hidden_pages` controls navigation
and `max_plot_rows` controls the research chart row budget. A legacy JSON
`theme` field is ignored for compatibility, without modifying the file.

Choose **System**, **Light**, or **Dark** in Streamlit's top-right app menu.
The choice is stored in browser-local storage, scoped to the browser profile
and origin (scheme, hostname, port). First visits follow the device setting.
Reloading or reopening on the same origin retains the last selection. Other
profiles and origins have independent settings. Clearing site data or private
browsing can reset it. Interactive charts follow native Streamlit appearance;
static publication exports retain their own template. Do not force a server
Streamlit theme if visitors should be able to choose their own. The incremental directory-listing index is stored under
`~/.cache/ddos-detector/dashboard-index`; producer directories are never written
by dashboard indexing. Files are still re-statted each refresh. If this cache
cannot be used, discovery falls back to the original scan.

The selected research table can be exported as CSV or escaped LaTeX. Static PNG,
SVG and PDF require Kaleido and an available compatible Chrome installation.
Static export is explicit, never launched during training.

### Validation and scientific limitations

```bash
python -m pytest -q tests/test_dashboards.py tests/test_dashboard_sections.py tests/test_dashboard_environment.py tests/test_dashboard_smoke_check.py tests/test_dashboard_research.py
python -m Dashboards.smoke_check
python -m playwright install chromium
python -m Dashboards.browser_check --output /tmp/ddos-dashboard-gallery
```

The browser gallery uses synthetic fixtures, not research data. Actual historical
archives must be checked separately. Specialized comparisons are disabled for
truncated CSVs and expensive selected reports over the interactive row budget.
Current statistical manifest verification refuses members larger than its byte
budget. Pairing inherits the framework's persisted evaluation context and cannot
establish identical underlying samples when source identifiers are absent.

Still outstanding: automatic plan generation and live execution states, complete
historical schema coverage, full parameter importance and search-space inference,
true transfer evaluation, hardware utilization telemetry, complete resource and
scientific provenance, loadings export, GA historical individual Pareto members,
Friedman tests, richer filter persistence, and comprehensive actual-data and
performance validation. No result is invented to fill these gaps.


## Scientific correctness and research expansion

The scientific analysis family selector computes the requested family only.
CSV filters are applied before both specialized and generic analytics.
For large filtered reports, explicit opt-in prevents surprise computation.
Matched pair enumeration uses a conservative cohort-specific candidate-pair
budget; oversized cohorts are reported, not sampled or silently substituted.

Native GA unquoted bracket lists, ranked Extra Trees selections, explicitly
identified selector contexts, nested WGAN-GP histories and cached per-class
F1 are supported. Selection frequency counts persisted records; distinct
recorded contexts are not proof of independent random seeds. Invalid or
ambiguous class metrics are excluded. Raw confusion matrices use integer
counts; normalized matrices require explicit row-normalized artifact evidence.

Repeated-run summaries reuse the existing Stacking metric statistics and
cohort identities. Pareto views compare observed costs and scores within
comparable cohorts; repeated-run Pareto views require identical valid run
coverage. The matched statistical family supports persisted metrics, paired
t-tests, Wilcoxon tests, Cohen's dz, rank-biserial effects and Holm corrections.
Friedman ranks and post-hoc tests require at least three classifiers and three
identical complete run blocks. These tests are exploratory; independent
replicates and appropriate statistical assumptions remain the user's
responsibility. Confidence intervals are displayed where persisted or
computed by the existing repeated-run statistics function.

PCA coefficient sidecars, Stacking runtime plans and unique conversion event
sidecars are emitted by future producer invocations. No historical values
are reconstructed from absent metadata. PCA coefficients are fitted unit
vectors, not supervised feature importance. HPO eta squared is unadjusted
observational association among replicated parameter levels, not a causal
importance estimate or Optuna fANOVA. Conversion histories deduplicate
explicit event IDs; they do not certify output row counts or byte integrity.

The workspace keeps dataset/hardware comparisons source-labelled. Transfer
views require explicit training dataset, testing dataset and protocol fields;
ordinary independently evaluated datasets are never inferred to be transfer
experiments. Hardware specifications and elapsed times are not utilization.

The native browser-local appearance mechanism is unchanged. Other persistent
browser preferences, authoritative lifecycle/heartbeat states, broader schema
registries, full large-report cohort computations, complete real-result
validation and exhaustive browser gallery coverage remain open work.


## Native contracts and recorded telemetry

The dashboard matches runtime plans against the native
`Statistics/Within_Runs/Observations.csv` report. Unknown cache families are
rejected. A known family with no observations at all cannot be proven from the
report and is deliberately shown as unavailable instead of pending. Statistics
members remain subject to the completed snapshot manifest. The native formatted
hardware description (`CPU | Cores: ... | RAM: ... GB | OS: ...`) and structured
hardware dictionaries are supported; capacity is not utilization.

The independent explainability root defaults to `./Explainability`; set
`DDOS_EXPLAINABILITY_ROOT` to the configured producer output directory if it
is different. The memory watcher root defaults to `./Logs/Memory_Watch`; set
`DDOS_MEMORY_WATCH_ROOT` to the configured watcher directory if it is different.
These are server launch settings, not personal browser preferences. The existing
native browser-local appearance setting is unchanged. No arbitrary extra roots
are traversed outside the explicitly selected results and supplemental roots.

The inventory screens recognized Stacking CSV headers. Unknown CSV schemas
remain visible as unrecognized inventory, not scientific results. This is
bounded header screening, not complete schema certification of every producer.
Ranking and confusion-matrix scientific calculations preserve the complete
artifact when explorer rows are filtered. Scores are validated for known metric
domains; unrecognized metric names have only finite-number validation. Cached
per-class F1 points are not additive bars. Contradictions between persisted
canonical identity and corresponding populated observation columns are rejected.

Large bounded CSV reports can calculate exact descriptive statistics for an
explicit grouping (at most four dimensions in the UI, 1,000 groups). The
32 MiB artifact limit remains. The complete report grouping is independent of
preview filters; it is not a paired or matched-cohort inferential test. The raw
explorer can paginate and choose visible columns; downloads contain all loaded
filtered rows, not only the displayed page. Full matched analyses above the
50,000-row preview limit remain unavailable. PCA principal angles require
orthonormal bases and identical feature universes; verify preprocessing and
scaling independently. Selectable Student t confidence and descriptive Pearson
and Spearman correlations are in the Research Workspace. They do not establish
independent runs, causality, or equivalence.

New telemetry is observational, best-effort and distinct from scientific caches:

- Stacking: cache persistence events are written outside the cache tree to
  `Dashboard_Events/*.lifecycle_meta.json`. Verified and failed refer to actual
  cache persistence/verification attempts, not classifier training or a currently
  running process. Existing optional watcher `phase_events.jsonl` and
  `memory_samples.jsonl` supply recorded phases and CPU/RAM/swap measurements.
  The watcher must be enabled in the producer configuration; historical absence
  cannot prove a failure or completion. GPU utilization is not recorded here.
- GA: `ga_dashboard/<state_id>/*.population_meta.json` records bounded surviving
  population members and existing evaluation callback counters after each
  generation. No masks are reevaluated; recovered request counts include
  multiplicities. Feature identities are mask positions, not inferred names.
  An absent batch is unknown/no recorded batch, not zero new evaluations.
  Population snapshots have a 10,000-member and 1,000,000-mask-cell budget.
- HPO: `Classifiers_Hyperparameters/Dashboard_Trials/` contains per-attempt
  `*.trial_meta.json` and grid scheduling `*.search_meta.json` sidecars. The
  scientific metric dictionary contents and cache CSV schema are unchanged.
  Legitimate zero, fallback zero, missing objective and partial-fold results
  are distinguished for newly observed attempts. The scheduling counts describe
  the moment after resume filtering, not final search completion. No Optuna
  fANOVA, pruned state, or historical failure is inferred from a grid CSV.
- WGAN-GP: persisted final quality audits can include correlation matrices for
  at most 128 reference-variable features per class. They reuse already
  computed diagnostics. Collapsed generated dimensions follow the original
  zero-association convention, not defined Pearson correlation. The quality
  acceptance policy is unchanged. No synthetic-to-Stacking lineage is inferred.
- Converter: small completed regular outputs (up to 32 MiB) may receive an
  output SHA-256; CSV row counts/column names and Parquet metadata are checked
  where supported. Oversized, unsupported, malformed or changing outputs are
  disclosed. These are historical observations at write time, not guarantees
  of current integrity. Row preservation is relative to the cleaned input.
  Source checksums and unbounded large-file verification are not implemented.

Use Research Workspace → Recorded producer telemetry to compare explicitly
selected same-dataset sidecars (up to 200 files and a 32 MiB aggregate inventory
budget). Distinct event IDs prevent accidental double counting; repeated
attempts for the same scientific identity are deliberately not merged. The
new metadata may increase disk usage and I/O; no wall-clock performance claim
is made. Use the actual native result archives for final scientific validation.


## Research completion iteration

The Research Workspace now compares complete verified observation reports up to
150,000 rows and 32 MiB per member; a bounded two-entry canonical cache accepts
only inputs up to 8 MiB. Verification still precedes cache reuse. Exact matched
comparison budgets remain enforced. The projected CSV explorer scans the whole
bounded file and retains only the requested page/columns, independent of the
50,000-row filtered preview.

Use **Paired equivalence testing** for TOST with a margin declared before
examining the results. The reported confidence interval is 1 − 2α; Holm adjusts
across the displayed family. Equivalence requires the paired t assumptions and
independent runs. Complete-block Friedman reports also provide an asymptotic
Nemenyi critical-difference diagram (α=0.05); non-separated ranks are not proof
of equivalence. HPO matched parameter contrasts require identical other
parameters and reject duplicate comparison cells. Parallel coordinates describe
observed numeric trial parameters. Optuna fANOVA is available for explicitly
exported AutoML COMPLETE objectives and exact persisted distribution contexts;
it is bounded and seeded, not causal, and historical failure fallbacks may remain.

The Stacking coordinator records explicit task transitions beside the existing
cache-persistence events. The last selected transition is **not** a current
liveness assertion. No missing event proves failure or cache invalidation.
GA generation evolution uses the recorded surviving population, not every
candidate ever evaluated. RFE fold sidecars record completed fold metrics,
rankings and support masks without extra fits; these are not intermediate
elimination-stage scores. Extra Trees comparisons require complete matching
feature universes and explicit selection of comparable snapshots.

Accepted WGAN-GP quality and fresh Stacking augmented evaluations can be compared
by matching observed single-source SHA-256 and byte size (≤32 MiB). Source
snapshots bracket loading, but cannot prove the exact bytes consumed. No filename
join, multi-source attribution, cache replay reconstruction or causal claim is
made. The quantile-gap metric is not a full distribution distance. Descriptor
multi-dataset coverage and class-composition divergence use native explicit
feature sets/counts; they do not establish feature distribution transfer.

Conversion events include bounded source fingerprints taken before cleaning and
CSV/TXT/Parquet output verification. Byte ratios are not lossless compression
claims. Large files, unsupported formats and missing historical evidence remain
explicitly unavailable. GPU telemetry is opt-in (`memory_watcher.capture_gpu`),
requires `nvidia-smi`, samples device-wide measurements no more frequently than
30 seconds, and does not attribute GPU consumption to a process or classifier.
The browser remembers dashboard and dataset choices locally per origin/profile
when storage is permitted; choices are restored only if still available. Native
Streamlit theme persistence is unchanged. Publication ZIPs include a
spreadsheet-safe CSV, escaped LaTeX, optional displayed figure, and SHA-256
member manifest. The source context identifies the view, not necessarily every
upstream producer artifact; do not treat it as full scientific provenance.

### Outstanding evidence and functionality

Full cross-dataset transfer experiments require a defined evaluation protocol;
this iteration does not train transfer models. Historical raw artifacts must be
supplied for exhaustive semantic validation. Remaining work includes full
multi-source consumed-byte lineage, cache invalidation/live heartbeat state,
GA worker utilization, intermediate RFE elimination-stage metrics, conditional
HPO grid importance and independent search runs, large ARFF/output validation,
process-attributed GPU energy, saved filters/favorites/metric preferences,
individual-view lazy evaluation and large matched analyses beyond current
budgets. The local installer runs Ruff, full production tests, browser preference
and theme checks, and static exports before publishing any commits.

### Separate analytical and rendering dependency contracts

The scientific environment can import the analytical provider registry, calculate
Nemenyi critical differences, and encode parallel coordinates without Plotly,
Streamlit or Kaleido. Plotly is imported only when a figure is constructed. Do not
add visualization dependencies to the training environment to satisfy analytical
tests.

From the repository root, `python -m Dashboards.headless_check` runs the dashboard
and cache-statistics regression suite with UI-only imports deliberately blocked.
`python -m Dashboards.figure_check` is a mandatory independent rendering check
in the dashboard environment; it validates actual Plotly Nemenyi and parallel
coordinate traces. The ordinary complete framework test suite remains mandatory,
as do Streamlit navigation, real Chromium preference restoration and static
figure exports. Oversized parallel-coordinate category sets retain analytical
tables and exports, with an explicit visualization warning.

### Interactive table controls

Every dashboard grid uses one read-only table component. Open **Table controls**
above an inventory, result, cache, definition or research table to:

- Search all supplied columns (including hidden columns) using literal,
  case-insensitive substring matching. Regular expressions are not interpreted.
- Combine filters across columns with AND semantics: contains, equals, does not
  contain, blank/nonblank, and inclusive numeric ranges. Missing/whitespace-only
  text is blank. Empty text or numeric inputs leave that predicate inactive.
  Numeric ranges exclude invalid and nonfinite values; invalid bounds are shown
  as an error instead of silently ignoring the predicate.
- Choose visible columns in the desired order, or clear the selection to hide all.
- Click a native Streamlit grid column header to sort its displayed page. For
  whole-table order, use **Sort entire table by**, descending order, and optional
  numeric interpretation for numbers encoded as CSV text. Ties retain the
  original row order and missing sort values appear last. Native text columns
  sort as text; explicit numeric interpretation is useful for CSV metrics.
- Change the page size (50, 100, 250, 500, 1,000 or 5,000 rows) and page number.
  Global search, filtering and sorting precede pagination. Query changes reset
  the page to one, and shrinking snapshots clamp stale page selections.
- Reset one table without resetting other tables or workspace/theme preferences.
- Prepare a filtered CSV of **all matching supplied rows** in the selected column
  order, not just the displayed page. The CSV uses the existing spreadsheet-safe
  export contract. Native client-only grid sorting, hiding and rearrangement are
  not applied to this export; use the explicit server controls to export them.

These controls operate on presentation copies. They never change the producer
artifact, cache, original cohort filters, charts, statistical analyses, or the
complete analytical/cohort/publication exports. Row counts describe the supplied
snapshot, not necessarily all historical records. The ordinary CSV/SQLite preview
limits still apply; the separately requested projected raw page searches only
that page. Full bounded summaries and raw projections remain available during
widget reruns; their cached computations are keyed by source content and are
limited to four results each for 60 seconds. A refresh reads source bytes again.
The overview inventory can now be explored beyond its former 100-row display.
Table controls are per session and schema; browser-local page/dataset/theme
preferences are unchanged. No new production training dependency is required.

Validation commands: `python -m Dashboards.headless_check` in the scientific
interpreter, `python -m Dashboards.table_check` in the dashboard interpreter, and
`python -m Dashboards.browser_check --output dashboard-gallery` with managed
Chromium. The browser check searches the actual Data Sources fixture and inspects
the filtered CSV download. The Streamlit check exercises multiple pages, sorting,
filtering, projection and isolated reset. The native header interaction is
provided by Streamlit's read-only grid; the explicit sort is independently tested.
