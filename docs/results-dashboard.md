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
        -m streamlit run results_dashboard/app.py \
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
- CSV tables are limited to 50,000 rows.
- Plot rendering is limited to the first 5,000 filtered observations.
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

    python3 -m pytest tests/test_results_dashboard.py -q -rs

For an actual result archive:

    python3 -m results_dashboard.audit /path/to/CICDDoS2019.zip

The archive audit does not extract samples or checkpoints.
It reports recognized artifacts and bounded CSV validation coverage.

With dashboard dependencies installed:

    python3 -m results_dashboard.smoke_test

## Current limitations

- Configured nonstandard output paths may need new discovery rules.
- In-place conversion cannot be reliably distinguished from raw input.
- Very large tables require a future paginated reader.
- Nested JSON schemas may require producer-specific adapters.
- Separate source snapshots are not a global experiment transaction.
- Interactive charts do not replace formal matched statistical analysis.
- No automatic model or experiment completeness inference is performed.
