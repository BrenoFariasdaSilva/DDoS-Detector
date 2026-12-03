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
