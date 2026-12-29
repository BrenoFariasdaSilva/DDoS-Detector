# DDoS-Detector dashboards

[Project overview](README.md) · [Experiment results](RESULTS.md) · [Configuration example](dashboard-config.example.json)

The local Streamlit application reads results that the experiment programs have already written. Use it to trace a score back to its source, compare matched runs, or inspect a training history without launching another experiment.

**First visit?** Run `make dashboards` from the repository root. Open **Overview**, select a **Dataset scope**, then open **Data Sources** and check the file paths. If you came here to compare original and augmented training, [jump to the comparison walkthrough](#data-augmentation-comparison).

> The screenshots use isolated synthetic examples. Their scores, machine details and run counts illustrate the controls. See RESULTS.md for benchmark results. Select a screenshot to inspect it at full resolution. These lossless WebP images were captured at 3× pixel density and are included in the checkout. Expand the alternate appearance under each view to see the other theme.

## Find a dashboard

| I want to… | Open |
| --- | --- |
| Check what the application discovered | [Overview](#overview) · [Data Sources](#data-sources) |
| Inspect the input population or conversion outputs | [Dataset Descriptor](#dataset-descriptor) · [Dataset Converter](#dataset-converter) |
| Compare feature searches or reductions | [Genetic Algorithm](#genetic-algorithm) · [PCA](#pca) · [RFE](#rfe) · [Extra Trees](#extra-trees) |
| Review tuning trials and model diagnostics | [Hyperparameter Optimization](#hyperparameter-optimization) · [Stacking](#stacking) |
| Inspect generator behavior and quality | [WGAN-GP](#wgan-gp) |
| Compare multiple files or test a statistical question | [Research Workspace](#research-workspace) |
| Inspect published component effects and missing evidence | [Ablation Studies](#ablation-studies) |
| Compare a controlled factor or rank configurations | [Methodology Comparison](#methodology-comparison) |
| Compare each original run with several training ratios | [Data Augmentation Comparison](#data-augmentation-comparison) |
| Explore a single file or check score definitions | [Data Explorer](#data-explorer) · [Metric Definitions](#metric-definitions) |

[Setup](#setup) · [Shared controls](#shared-controls) · [Files and limits](#files-and-limits) · [Export guide](#export-guide) · [Troubleshooting](#troubleshooting) · [Validation](#validation)

## Setup

Use Python 3.12 and Make from a checkout of this repository. See the [project setup instructions](README.md#setup) for platform prerequisites. The dashboard has its own Python environment. Viewing saved results does not require training a classifier or starting a GPU job.

```bash
make dashboards
```

The launcher prepares [the dashboard dependencies](requirements-dashboard.txt), binds to the local loopback interface and opens a browser. The default address is [http://127.0.0.1:8517/DDoS-Detector/](http://127.0.0.1:8517/DDoS-Detector/). If that port is busy, use the address printed in the terminal. Stop the server with **Ctrl+C** in that terminal. The singular `make dashboard` is an alias.

### Open another results tree

Point the launcher at the directory **above** the dataset folders. Preserve the producer directories inside each dataset. A folder containing just a copied CSV can lose the directory names that identify its producer.

```bash
make dashboards DASHBOARD_RESULTS_ROOT="/path/to/Datasets" DASHBOARD_HEADLESS=true
```

Headless mode suppresses automatic browser launch. Open the printed URL yourself. For a predictable address, choose a free port and disable automatic fallback.

```bash
make dashboards DASHBOARD_PORT=9000 DASHBOARD_AUTO_PORT=false DASHBOARD_BASE_URL_PATH=research
```

| Setting | Default | What it controls |
| --- | --- | --- |
| `DDOS_DASHBOARD_VENV` | `~/.venvs/ddos-results-dashboard` | Separate runtime environment |
| `DASHBOARD_RESULTS_ROOT` | `./Datasets` | Make passes this to the app as `DDOS_RESULTS_ROOT` |
| `DDOS_EXPLAINABILITY_ROOT` | `./Explainability` | Optional feature-attribution reports |
| `DDOS_MEMORY_WATCH_ROOT` | `./Logs/Memory_Watch` | Optional recorded process and GPU samples |
| `DASHBOARD_PORT` / `DASHBOARD_AUTO_PORT` | `8517` / `true` | First TCP port and whether to try others |
| `DASHBOARD_MAX_PORT_ATTEMPTS` | `100` | Maximum number of ports to try, including the first |
| `DASHBOARD_BASE_URL_PATH` | `DDoS-Detector` | URL prefix. Set it to an empty value for the server root |
| `DASHBOARD_HEADLESS` | `false` | Whether to skip opening a browser |
| `DASHBOARD_FILE_WATCHER` | `poll` | Streamlit source watcher. Options are `poll`, `auto`, `watchdog` and `none` |
| `DDOS_DASHBOARD_CONFIG` | Unset | Optional path to a JSON settings file |

The supplementary directories may be absent. They must not overlap each other or contain the primary results root. When inspecting a separate archive, check these paths too, so local diagnostic files do not appear alongside the archive.

### Configure visible pages

Copy [dashboard-config.example.json](dashboard-config.example.json) to a separate settings file. For example, to hide one page and reduce the size of sampled research plots, use the following content.

```json
{
  "hidden_pages": ["Dataset Converter"],
  "max_plot_rows": 2000
}
```

```bash
make dashboards DDOS_DASHBOARD_CONFIG="/path/to/dashboard.json"
```

Use exact sidebar titles. Leave at least one page enabled. The file must fit within 64 KiB. The plot limit accepts integers from 1 to 5,000 and defaults to 5,000. It applies to sampled scientific plots, not to the exported analytical table. A legacy `theme` field is ignored. Hiding a page only changes navigation.

## Shared controls

1. Choose **Dashboard** and **Dataset scope** in the sidebar. **All datasets** broadens the inventory. It does not by itself pool observations into one experiment.
2. Use **Refresh result inventory** when files arrive or change. Discovery metadata is cached for 15 seconds. The app also maintains a directory index under `~/.cache/ddos-detector/dashboard-index`, outside the result tree. It does not repair, migrate or rewrite experiment files.
3. For a producer page, narrow **Analysis section**, then **Artifact type**, then **Result artifact**. Read the displayed path. Two files can have the same name in different runs.
4. If present, use **Observation filters** to select the cohort. Within one field, any selected value matches. Across fields, all conditions must hold. Leaving a field empty keeps all its values. Filters appear for recognized dimensions with 2–200 distinct non-null values.
5. Pick a **Scientific analysis family** and then a **Scientific dashboard** if offered. The file schema determines which analyses have data. For reports above 2,000 filtered rows, opt in to computing the selected family. Complete rankings, SHAP importance lists and confusion matrices can retain the original context even when explorer rows are filtered. Read the scope caption.

**Appearance** offers System, Light and Dark. The browser remembers the page, dataset and appearance for that browser profile and origin. A different hostname or port has separate preferences. System follows the operating system. The augmentation grid also remembers metric selection and order. Use the sidebar appearance control when comparing themes.

### Search and export a table

Open **Table controls** on the table you want. These controls affect that table alone. To change the analysis or plot, change the observation filters above it.

| Control | Behavior |
| --- | --- |
| **Search table** | Literal, case-insensitive search across all columns, including hidden ones |
| **Visible columns** | Remove fields or reselect them in the desired order. Keep at least one for display and export |
| **Filter columns** | Apply contains, equals, does not contain, numeric range, blank or not blank rules |
| **Sort entire table by** | Order all supplied rows before pagination. Enable **Interpret sort values as numbers** for numeric CSV text, and **Descending order** for largest first |
| **Rows per page** | Choose 50, 100, 250, 500, 1,000 or 5,000. Changing the query or page size returns to page one |
| **Prepare filtered table CSV** | Enable the download for the visible columns across all matching pages |
| **Reset table controls** | Clear just this table’s settings |

**Two kinds of sorting matter.** On a standard Streamlit grid, a header click sorts the current page only. It does not change CSV order. Use **Sort entire table by** when exporting. On [Data Augmentation Comparison](#data-augmentation-comparison), the header arrows themselves order the full filtered result and its CSV.

## Overview

Start here to check coverage and storage. The four counters report dataset scopes, producers, artifacts and storage in MiB. The two bar charts answer different questions. A producer with many small reports can lead by count while a single large conversion dominates storage.

Use **Recently modified artifacts** to locate a new output and note its path and UTC modification time. One experiment can write a cache record, several charts and multiple reports. Use a plan or a matched observation table when counting experiments.

![Overview showing artifact counts and storage by producer in light mode](docs/dashboards/overview-light.webp)

<details>
<summary>Show Overview in dark mode</summary>

![Overview showing artifact counts and storage by producer in dark mode](docs/dashboards/overview-dark.webp)

</details>

## Dataset Descriptor

Open a description CSV and choose **Class distribution** to inspect counts or **Class imbalance** to compare reported percentages. For example, compare the attack share in Morning and Afternoon before interpreting an accuracy difference. A larger count can reflect a larger population rather than a higher share.

- **Dataset composition** can expose sample counts, feature types, missing values, feature availability and class drift.
- **Preprocessing impact** separates original rows, rows retained and recorded removal reasons. Check the denominator before comparing counts with proportions.
- **Dataset separability** includes supported visualizations. Clusters in a projection alone do not establish held-out performance.

If a class chart is absent, inspect the descriptor’s `Class Distribution` field. The parser expects named counts with percentages, such as `Benign: 800 (80%)`.

![Dataset Descriptor showing class distribution by dataset in dark mode](docs/dashboards/dataset-descriptor-dark.webp)

<details>
<summary>Show Dataset Descriptor in light mode</summary>

![Dataset Descriptor showing class distribution by dataset in light mode](docs/dashboards/dataset-descriptor-light.webp)

</details>

## Dataset Converter

Use the file-count chart to see which formats exist, then compare storage and inspect the inventory paths. Converted data files appear as metadata only. This page does not read raw traffic rows to decide whether conversion succeeded.

When conversion metadata exists, enable **Analyze recorded conversion history**. Distinct event IDs identify attempts. A repeated latest snapshot does not create a new attempt. The history selection supports up to 1,000 sidecars totaling 32 MiB. Narrow the dataset scope if that limit is exceeded. A missing event history means the success rate is unknown.

![Dataset Converter showing file formats and storage totals in light mode](docs/dashboards/dataset-converter-light.webp)

<details>
<summary>Show Dataset Converter in dark mode</summary>

![Dataset Converter showing file formats and storage totals in dark mode](docs/dashboards/dataset-converter-dark.webp)

</details>

## Genetic Algorithm

Choose a GA results file. In **Scientific analysis family**, select **Ga** to compare final runs. Start with `best_f1_final`, then examine `avg_population_f1`, selected feature count, convergence generation, Pareto size or hypervolume when available. Compare runs with the same search budget and evaluation protocol.

- For a history JSON, inspect best and average fitness over generations. A plateau in best fitness can coexist with changes in diversity or feature count.
- For explicit feature lists, choose **Feature** and examine frequency and agreement. Verify that the starting feature universe matches.
- A supported fitness database shows evaluated binary masks and selected counts. A cached mask is evidence of an evaluation, not an additional independent run. See [file limits](#files-and-limits) if a database is busy.

![Genetic Algorithm showing fitness across runs in dark mode](docs/dashboards/genetic-algorithm-dark.webp)

<details>
<summary>Show Genetic Algorithm in light mode</summary>

![Genetic Algorithm showing fitness across runs in light mode](docs/dashboards/genetic-algorithm-light.webp)

</details>

## Hyperparameter Optimization

Select **Optimization trials** and choose a trial CSV with `trial_hash`, `model_name`, `feature_set`, `f1_score` and `timestamp_full`. Read the convergence series as the best observed objective so far. A flat line can conceal many worse trials. Switch to trial performance to inspect the individual observations.

Compare elapsed time with the objective, inspect the best recorded parameters, then check the availability of valid scores and timestamps. Parameter associations describe the sampled search space. They do not isolate the effect of changing a single parameter. Use trial metadata to examine evaluation state and completed folds before treating a trial as fully evaluated. Keep tuning objectives separate from held-out test scores.

![Hyperparameter Optimization showing optimization trial history in light mode](docs/dashboards/hyperparameter-optimization-light.webp)

<details>
<summary>Show Hyperparameter Optimization in dark mode</summary>

![Hyperparameter Optimization showing optimization trial history in dark mode](docs/dashboards/hyperparameter-optimization-dark.webp)

</details>

## PCA

In a PCA results CSV, compare **Total explained variance by fitted dimensionality** with test F1 and extraction time where recorded. For example, if increasing the dimension adds little variance, compare both held-out scores and cost before deciding whether the larger fit helps.

For one fitted model, choose its `.variance.json` sidecar. The scree plot shows each component’s share, while cumulative variance adds the shares in sequence. Coefficients describe directions in the fitted feature space. Their signs can reverse between fits. For an aligned comparison across fits, use [PCA principal subspace stability](#pca-principal-subspace-stability).

![PCA showing explained variance by dimensionality in dark mode](docs/dashboards/pca-dark.webp)

<details>
<summary>Show PCA in light mode</summary>

![PCA showing explained variance by dimensionality in light mode](docs/dashboards/pca-light.webp)

</details>

## RFE

Recursive feature elimination produces a retained set and may also record ranks for the full input set. In **Feature**, inspect selection frequency across records and the pairwise overlap of the selected names. Use **RFE feature rankings** when the file contains `rfe_ranking`. A low rank and a high selection frequency answer different questions.

For repeated rankings, check the shared feature universe before comparing rank stability. If fold records exist, inspect the fold-level results and selection sizes. Comparing different retained counts can reveal a performance plateau. A list of selected names alone cannot reconstruct the elimination path.

![RFE showing feature selection results in light mode](docs/dashboards/rfe-light.webp)

<details>
<summary>Show RFE in dark mode</summary>

![RFE showing feature selection results in dark mode](docs/dashboards/rfe-dark.webp)

</details>

## Extra Trees

Choose a ranking CSV and select **Extra Trees**. Read **Ranked feature importance** in producer rank order. The `selected` flag identifies the retained subset. Switch to **Cumulative feature importance** to see how much importance the first *k* ranks account for.

The first three example weights, 0.34, 0.26 and 0.18, sum to 0.78. That is a share of the fitted model’s importance, not an expected accuracy of 78%. Correlated predictors can exchange rank. Use [Extra Trees ranking variability](#extra-trees-ranking-variability) to compare complete rankings from repeated fits.

![Extra Trees showing ranked feature importance in dark mode](docs/dashboards/extra-trees-dark.webp)

<details>
<summary>Show Extra Trees in light mode</summary>

![Extra Trees showing ranked feature importance in light mode](docs/dashboards/extra-trees-light.webp)

</details>

## Stacking

Use **Analysis section** to choose the question first. For a single run, open **Cached experiments** or **Published stacking results** and check the classifier, feature set, training mode and run number. Compare the test population and evaluation protocol before comparing scores.

| Question | Where to look |
| --- | --- |
| Which classes get confused? | **Confusion matrices**. Read across a true class to find its predictions and down a predicted class to find its sources. |
| Which models contributed? | **AutoML and ensemble results**. Check the recorded configuration and component results where available. |
| Which inputs mattered? | **Explainability**. Compare importance within the same model and explanation method. |
| Is the ranking stable? | Start with **Within-run results and classifier rankings**, then check **Across-run statistics and reproducibility** for repeated observations. |
| What changed between runs? | Inspect the statistical reports for augmentation, ratios, hyperparameters, feature selection or matched classifiers. Check **Experiment coverage and provenance** for missing contexts. |
| What was saved and when? | Use **Recorded lifecycle and resource telemetry** for events and samples. **Synthetic source observations** identifies recorded augmentation inputs. |

In the example matrix, the Benign row contains 740, 28 and 12. Of 780 actual Benign examples, 40 received another label. To compute precision for Benign, use the total of the Benign **column** as the denominator instead. Check whether the selected matrix shows raw counts or normalized values before doing arithmetic.

![Stacking showing raw confusion matrix for Benign, UDP and DNS in light mode](docs/dashboards/stacking-light.webp)

<details>
<summary>Show Stacking in dark mode</summary>

![Stacking showing raw confusion matrix for Benign, UDP and DNS in dark mode](docs/dashboards/stacking-dark.webp)

</details>

## WGAN-GP

Choose **Training convergence**, open a file ending in `metrics_history.json` and follow the step axis. Start with the critic loss (`loss_D`) shown below. Compare it with generator loss (`loss_G`), gradient penalty (`gp`), the Wasserstein estimate and real and synthetic critic scores where recorded. Inspect the same step range in each series.

- Use **Computational time** to compare generation cost and throughput for comparable output sizes.
- Check **Generation provenance** for the source and recovery context. Inspect **Generated visualizations** alongside class-level **Synthetic data quality** reports.
- To investigate utility, [match the quality snapshot to a fresh downstream evaluation](#synthetic-quality-and-downstream-observations). A stable loss curve alone says little about test F1.

![WGAN-GP showing critic loss over training steps in dark mode](docs/dashboards/wgan-gp-dark.webp)

<details>
<summary>Show WGAN-GP in light mode</summary>

![WGAN-GP showing critic loss over training steps in light mode](docs/dashboards/wgan-gp-light.webp)

</details>

## Research Workspace

Choose the analysis that fits your question, then select the inputs for that analysis. The workspace joins records from saved reports. Before interpreting a comparison, check which files qualified, how many observations survived and whether the runs share data.

- [Feature selection agreement](#feature-selection-agreement)
- [PCA principal subspace stability](#pca-principal-subspace-stability)
- [Extra Trees ranking variability](#extra-trees-ranking-variability)
- [Experimental completeness](#experimental-completeness)
- [Cross-dataset and hardware observations](#cross-dataset-and-hardware-observations)
- [Metric correlations and confidence intervals](#metric-correlations-and-confidence-intervals)
- [Paired equivalence testing](#paired-equivalence-testing)
- [Recorded producer telemetry](#recorded-producer-telemetry)
- [Synthetic quality and downstream observations](#synthetic-quality-and-downstream-observations)

### Feature selection agreement

To check whether two selectors kept the same predictors, choose one dataset and open **Selection artifacts (same feature universe)**. Select up to eight GA, RFE or Extra Trees CSV or JSON files containing explicit feature lists or selection flags. A single file can contain several selections. You need at least two usable sets for a comparison. The workspace accepts up to 200 selection records and rejects truncated CSVs.

In **Pairwise feature selection agreement**, compare the intersection and union counts. If two sets share six of ten distinct names, their Jaccard similarity is 0.6. Check that both selectors started with the same available features and spelling. Rankings alone cannot establish selection, and PCA components are excluded.

![Feature selection agreement in dark mode](docs/dashboards/feature-agreement-dark.webp)

<details>
<summary>Show Feature selection agreement in light mode</summary>

![Feature selection agreement in light mode](docs/dashboards/feature-agreement-light.webp)

</details>

### PCA principal subspace stability

Use this view when corresponding principal components appear to change sign or order between fits. In **PCA coefficient sidecars (same preprocessing)**, select two to eight `.variance.json` files from one dataset. Check that the fits used identical scaling and preprocessing. Each file must contain unique `feature_names` and finite, orthonormal rows in `component_coefficients`. Both fits need the same feature names, up to 512.

The workspace aligns columns by name. For each pair, `shared_k` is the smaller component count. The plot shows principal angles in degrees between the two spaces spanned by those leading components. Angles near zero indicate shared directions even when individual coefficients differ. Check the largest angle too, since a single direction can change substantially.

![PCA principal subspace stability in light mode](docs/dashboards/pca-stability-light.webp)

<details>
<summary>Show PCA principal subspace stability in dark mode</summary>

![PCA principal subspace stability in dark mode](docs/dashboards/pca-stability-dark.webp)

</details>

### Extra Trees ranking variability

To see whether a highly ranked feature stays important across fits, choose two to eight CSVs under **Full Extra Trees ranking artifacts**. Use one dataset and at most 32 MiB in total. Each file must cover the same features with unique `feature_name` values, consecutive `importance_rank` values starting at one, `selected` flags and `extra_trees_importance` values totaling one within tolerance or zero. A shortlist can fail these checks.

Use **Scientific dashboard** to compare per-feature means, standard deviations and ranges, then inspect individual observations. Pairwise Spearman correlations close to one indicate similar ordering even if importance magnitudes differ. Constant rankings yield no correlation. Verify preprocessing, estimator parameters and random seeds before interpreting variation across files.

![Extra Trees ranking variability in dark mode](docs/dashboards/ranking-variability-dark.webp)

<details>
<summary>Show Extra Trees ranking variability in light mode</summary>

![Extra Trees ranking variability in light mode](docs/dashboards/ranking-variability-light.webp)

</details>

### Experimental completeness

To find gaps in a planned run, select one `Statistics/Within_Runs/Observations.csv` under **Verified observation reports**. Keep its complete `Statistics/Manifest.csv` and all listed files together. Verification checks hashes and CSV row counts. Each report allows 150,000 observations, with a 32 MiB limit per file and 128 MiB across manifest members.

Choose a matching `Dashboard_Plans/*.plan_meta.json` under **Persisted runtime plan** to see the experiment matrix and status counts. Alternatively, upload a JSON array of 1–50,000 distinct records within 8 MiB. Include `cache_family`, the eight-string `cache_identity` array and a positive integer `experiment_run`. A matching valid weighted F1 marks completion. Otherwise, `"skip": true` marks a skip and the remaining entries are pending. Pending alone tells you nothing about current execution or failure.

![Experimental completeness in light mode](docs/dashboards/completeness-light.webp)

<details>
<summary>Show Experimental completeness in dark mode</summary>

![Experimental completeness in dark mode](docs/dashboards/completeness-dark.webp)

</details>

### Cross-dataset and hardware observations

To compare timings across machines, switch **Dataset scope** to **All datasets** if needed and select one to four verified Stacking `Observations.csv` reports. Start with **Source-labelled experiment comparison**. Check the source file, classifier, features, run, sample counts and evaluation protocol before comparing points on the dataset plots. Repeated experiment identities remain separate across reports.

**Recorded hardware and runtime** requires CPU model, core count, RAM, operating system and elapsed time. These fields describe machine capacity. They cannot establish utilization or a speedup. **Explicit cross-dataset transfer observations** appears only for rows with different recorded training and test datasets, an evaluation protocol and valid weighted F1. Separate benchmark scores alone cannot demonstrate transfer.

![Cross-dataset and hardware observations in dark mode](docs/dashboards/cross-dataset-dark.webp)

<details>
<summary>Show Cross-dataset and hardware observations in light mode</summary>

![Cross-dataset and hardware observations in light mode](docs/dashboards/cross-dataset-light.webp)

</details>

### Metric correlations and confidence intervals

To explore whether longer training coincides with higher weighted F1, select one verified Stacking `Observations.csv`. Narrow **Observation filters** to comparable experiments, choose up to 12 numeric fields under **Metrics**, then set **Confidence level** to 90%, 95% or 99%.

**Selected confidence intervals** shows each metric’s valid count and mean. Student’s t intervals require at least two values and assume independent observations with appropriate sampling. Switch to **Descriptive Pearson and Spearman correlations** for linear and rank associations. Each pair needs at least three rows with both values present and variation in both metrics. Check `pair_count` because missing measurements can change the sample between pairs. Shared training splits can make observations dependent, and association alone cannot explain a score change.

![Metric correlations and confidence intervals in light mode](docs/dashboards/correlations-light.webp)

<details>
<summary>Show Metric correlations and confidence intervals in dark mode</summary>

![Metric correlations and confidence intervals in dark mode](docs/dashboards/correlations-dark.webp)

</details>

### Paired equivalence testing

Before inspecting scores, decide how large a difference would matter in the metric’s own units. For example, a margin of 0.01 on a fractional score represents one percentage point. Select one verified Stacking `Observations.csv`, filter to comparable runs, choose **Matched dimension** and **Equivalence metric**, then enter a positive symmetric margin. Set **Significance level** and confirm that you specified the margin independently.

The two one-sided paired t-tests require at least three independent matched runs with varying differences. Duplicate runs or missing deltas exclude a comparison. Narrow the filters if the candidate count exceeds 10,000. Review the mean delta and interval (90% at α = 0.05), then check `equivalence_supported_holm` for the decision adjusted across displayed comparisons. An inconclusive test leaves equivalence unresolved.

![Paired equivalence testing in dark mode](docs/dashboards/equivalence-dark.webp)

<details>
<summary>Show Paired equivalence testing in light mode</summary>

![Paired equivalence testing in light mode](docs/dashboards/equivalence-light.webp)

</details>

### Recorded producer telemetry

To investigate a gap in recorded progress, choose **Telemetry producer** and select up to 200 files under **Recorded events** from one dataset, totaling at most 32 MiB. Use schema version 1 files with distinct event IDs.

- **ga** reads `.population_meta.json`. Compare population size, computed masks and recovered requests by generation where available.
- **hpo** reads `.trial_meta.json`. Compare evaluation outcomes and valid versus expected folds. Repeated attempts can share a trial.
- **stacking** reads `.lifecycle_meta.json`. Check persistence events and their recorded timestamps. A persistence failure concerns saving results, and a verified write describes the cache at that moment.

Check the source files before interpreting gaps. These views can only show events the producer recorded and you selected.

![Recorded producer telemetry in light mode](docs/dashboards/telemetry-light.webp)

<details>
<summary>Show Recorded producer telemetry in dark mode</summary>

![Recorded producer telemetry in dark mode](docs/dashboards/telemetry-dark.webp)

</details>

### Synthetic quality and downstream observations

To compare synthetic data quality with downstream weighted F1, choose up to 20 `.synthetic_quality_meta.json` files under **Quality source snapshots** and up to 200 `.synthetic_utility_meta.json` files under **Fresh evaluation observations**. Keep the combined selection within 32 MiB. Use schema version 1 events with distinct IDs and one quality snapshot per source. Matching requires identical recorded SHA-256 and byte size.

Compare the configured ratio with the actual ratio of synthetic to original training rows. Inspect the F1 plots for quality measures available across every class. Each class contributes equal weight to its quality mean. Cache replays cannot substitute for fresh evaluations. Matching snapshots cannot prove exactly which bytes training consumed or establish that synthetic quality caused a score change.

![Synthetic quality and downstream observations in dark mode](docs/dashboards/synthetic-quality-dark.webp)

<details>
<summary>Show Synthetic quality and downstream observations in light mode</summary>

![Synthetic quality and downstream observations in light mode](docs/dashboards/synthetic-quality-light.webp)

</details>

## Ablation Studies

Run `make ablation` separately and refresh the result inventory. Start with
**All datasets** to find individual and combined reports. Select **Explore**
to switch between these views.

- Use **Dataset Analysis** for paired effects. Check the matching grade,
  metric direction and pair count. Large tables use a temporary verified
  index. Search the full table, then export the displayed page.
- In the combined report, open **Cross-Dataset Analysis** and **Scientific
  Eligibility** to distinguish missing designs from measured effects.
  Filtering a design preserves all source contributions to that estimate.
- **Resource Consumption** shows execution history and optional samples.
  **Snapshot History** compares generations. **Storage and Retention** is
  read-only. Use `make ablation-cleanup-dry-run` to preview maintenance.

See the [page guide](docs/ablation/dashboard.md) for screenshots, limits
and downloads, and the [analysis guide](docs/ablation/README.md) for
configuration and report selection.

## Methodology Comparison

Use this page to compare two settings under matched conditions or to rank the available configurations. A high rank answers “which score was largest?” A matched difference answers “how did the score change for the same context?”

### Walk through a matched comparison

1. Select one **Result source**. Choose a family of numbered Stacking caches for current observations or a verified `Statistics/Within_Runs/Observations.csv` for a published snapshot. Use **Refresh methodology source** after a new write.
2. Select runs and narrow the cohort. Start with one run. Choose **Augmentation** as the contrast factor, **Original** as baseline and one observed augmented level as candidate. Other contrasts cover hyperparameters, feature selection and classifiers.
3. Choose the metric. For a combined score, the weighted F1 share defaults to 0.5. The remaining share goes to accuracy. Use the same weight when comparing rankings.
4. Inspect matching evidence. **Strict only** requires the recorded context checks to pass. **Strict and historical** also includes older observations with incomplete evidence. **All for audit** exposes known confounds. Check the split, test population, software and device evidence before drawing conclusions.
5. Set **Practical equality tolerance (metric units)**. At zero, even a small nonzero difference matters to the win or loss count. A tolerance of 0.001 on a fractional score treats differences within a tenth of a percentage point as ties. This descriptive choice does not test statistical equivalence.
6. Open **Matched comparison**. Read the signed difference as candidate minus baseline. Inspect the sorted differences, distribution or paired endpoints. Use per-run views and the classifier by feature heatmap to see where the direction changes.

The example shows 95 observations but only 12 historical pairs for the chosen comparison. Always report the paired count alongside the change.

![Walk through a matched comparison in light mode](docs/dashboards/methodology-light.webp)

<details>
<summary>Show Walk through a matched comparison in dark mode</summary>

![Walk through a matched comparison in dark mode](docs/dashboards/methodology-dark.webp)

</details>

### Choose an analysis view

| Analysis view | How to read it |
| --- | --- |
| Overview | Check the observed scope, eligible pairs and direction counts before reading averages. |
| Matched comparison | Inspect individual baseline and candidate values. With an original baseline, look for the augmentation dose response across available ratios. |
| Best weighted F1 | Rank by support-weighted class F1 within each `rank_scope`. |
| Best accuracy | Rank by the fraction correctly classified in each cohort. |
| Best combined | Compare the weighted blend of F1 and accuracy. Recheck the order if you change the weight. |
| Augmentation triples | Choose exactly three observed levels. Inspect the triple coverage audit for missing counterparts. |
| Interactions | Choose two factors and two levels per factor. Check all four cells before interpreting a difference of differences. |
| Joint configuration | Select two observed configurations. Multiple factors can change together. |
| One-factor alternatives | Select a reference and inspect observed alternatives that change one factor. Read the direction from the reference to the alternative. |
| Aggregate rankings | Compare means across runs. Leave **Require common observed runs** enabled to avoid comparing different run sets. |
| Repeated runs and statistics | Review one difference per eligible run and check the replication assumptions below. |
| Performance trade-offs | Check score against cost. A Pareto point survives because another observation cannot improve one objective without sacrificing another. |
| Absolute heatmap | Read the observed score levels. An empty cell gives no evidence of a zero score. |
| Coverage and audit | Identify exclusions, incomplete evidence and missing matches before changing filters. |
| Source discrepancy | Check disagreements between comparable sources before using an updated cache and an older report together. |

A standard deviation requires two runs. Paired intervals and two-sided tests require at least three strict pairs, distinct recorded splits and test identities, a stable environment, nonzero variance and an explicit declaration of independent replication. Only confirm independence when the design supports it. Holm adjustment covers eligible contrasts in the displayed family.

## Data Augmentation Comparison

Use this grid to follow the same experiment across several ratios. Select a dataset with active numbered Stacking caches. The grid discovers the runs and ratios in those files. **0%** means training on original data only. A 25% setting describes synthetic rows relative to original training rows. It does not mean 25% of the final training set.

1. Search for a classifier or feature set. Narrow **Run**, **Feature set** and **Hyperparameters**. The five identity columns show run, feature set, feature count, classifier and hyperparameters.
2. Open **Ratios** and choose the levels you want. **Coverage** can require a particular ratio or **With all selected ratios**. Start with all coverage to see missing counterparts.
3. Open **Metrics / Columns**. Weighted F1 and Accuracy appear by default. Check or uncheck a metric to show or hide its whole group. Use ↑ and ↓ to move the group left or right. **Clear metrics** leaves the identity columns. **Restore defaults** restores the two initial groups.
4. Select a second-row header to sort. ▲ means ascending and ▼ descending. Click again to reverse. Higher-is-better metrics start descending. Times, error rates and counts start ascending. Missing values sort last in either direction. Scroll horizontally on narrow screens.
5. Select **Download filtered CSV** for the ordered rows across all pages. **Reset filters & sort** also restores all ratios, the default metrics and 100 rows per page.

![Data Augmentation Comparison showing original and augmented F1 and accuracy in light mode](docs/dashboards/augmentation-light.webp)

<details>
<summary>Show Data Augmentation Comparison in dark mode</summary>

![Data Augmentation Comparison showing original and augmented F1 and accuracy in dark mode](docs/dashboards/augmentation-dark.webp)

</details>

### Read the colors and deltas

Each metric starts with its original value. Each selected ratio adds a measured value and a signed Δ. Hover over a number to check the value, unit and direction. Cell triangles indicate improvement or deterioration. Header arrows indicate sorting.

| Metric group | Green improvement | Red deterioration |
| --- | --- | --- |
| Weighted F1, Accuracy, Macro F1, Weighted Precision, Weighted Recall | Higher | Lower |
| False positive rate (FPR), false negative rate (FNR) | Lower | Higher |
| Elapsed, preprocessing, feature selection, hyperparameter optimization, training and inference time in seconds | Shorter | Longer |
| Training samples, test samples | Neutral counts | Neutral counts |

For example, F1 moving from 0.89 to 0.91 gives **+0.02**, a gain of two percentage points. FPR falling from 0.04 to 0.03 gives **−0.01**, also an improvement. A drop in accuracy is red even if F1 improves. An em dash means a missing observation or unavailable metric. Inspect **Metric coverage and interpretation** before assuming all rows have the same measurements.

### Check the matches

The grid uses validated primary cache snapshots. It keeps the dataset, run, evaluation context, classifier, feature identity, hyperparameter settings and test size aligned. Training size can grow with augmentation. For windowed LSTM inputs, distinguish source counts from the resulting windows. Matching labels and counts cannot prove that two fitted PCA transforms or held-out splits were identical.

An original row can remain visible with missing ratios. An augmented result without an eligible original cannot supply a baseline. Expand **Pairing audit** when present. It lists up to 100 notices, including unmatched rows and exclusions. Never fill missing scores with zero. For stricter evidence requirements or comparisons across repeated runs, use [Methodology Comparison](#methodology-comparison).

<details>
<summary>Choose and reorder metric groups</summary>

![Choose and reorder metric groups](docs/dashboards/augmentation-columns.webp)

</details>

<details>
<summary>Sort a numeric column in ascending order</summary>

![Sort a numeric column in ascending order](docs/dashboards/augmentation-ascending.webp)

</details>

<details>
<summary>Reverse the sort to descending order</summary>

![Reverse the sort to descending order](docs/dashboards/augmentation-descending.webp)

</details>

<details>
<summary>Explore the comparison on a narrow screen</summary>

![Explore the comparison on a narrow screen](docs/dashboards/augmentation-mobile.webp)

</details>

## Data Explorer

Select one result file and inspect its fields before choosing a plot. For a numeric field, use a histogram to inspect shape and a box plot to spot extreme values. For a category with 2–100 distinct values, compare grouped means or medians. Use a scatter plot to investigate two measures together. Under **Ordered observations**, choose **Order by** to set the horizontal axis. Each point represents a separate observation. Consecutive run numbers alone do not establish a trajectory.

The example compares SHAP and permutation importance. Check feature names and units before comparing the order. Restricting the observations changes the analytical cohort. Searching the displayed table only changes what you see in that table.

![Data Explorer showing SHAP and permutation importance in light mode](docs/dashboards/explorer-light.webp)

<details>
<summary>Show Data Explorer in dark mode</summary>

![Data Explorer showing SHAP and permutation importance in dark mode](docs/dashboards/explorer-dark.webp)

</details>

## Data Sources

Use this inventory to answer “which file am I looking at?” Search for a filename, compare its dataset, producer, type, path, size and modification time, then return to the corresponding producer page. Check the full path when names repeat. A file in the inventory may support only a metadata view. Raw or converted traffic files can be large and do not need to be opened to count them.

![Data Sources showing inventory with expanded table controls in dark mode](docs/dashboards/sources-dark.webp)

<details>
<summary>Show Data Sources in light mode</summary>

![Data Sources showing inventory with expanded table controls in light mode](docs/dashboards/sources-light.webp)

</details>

## Metric Definitions

Look up the field before comparing values from two reports. Check the averaging method, denominator and units. If a field is absent from the definitions, consult its producer and schema before assigning meaning to it.

- **Accuracy** is the fraction of correct predictions. **Macro F1** gives each class equal weight. **Weighted F1** weights each class by its support. A small class can lose recall while accuracy remains high.
- **Precision** asks how many positive predictions were correct. **Recall** asks how many actual positives were detected. In single-label classification, support-weighted recall can equal accuracy.
- For a binary decision, **FPR** divides false positives by actual negatives. **FNR** divides false negatives by actual positives. Check the positive class and aggregation in multiclass reports.
- Compare recorded seconds only across comparable hardware, sample sizes and measurement boundaries. Phase times can overlap.

![Metric Definitions showing score and timing definitions in light mode](docs/dashboards/definitions-light.webp)

<details>
<summary>Show Metric Definitions in dark mode</summary>

![Metric Definitions showing score and timing definitions in dark mode](docs/dashboards/definitions-dark.webp)

</details>

## Files and limits

Keep the layout written by the experiment programs. The following paths are relative to a results root, with `Example` standing for the dataset directory.

```text
Example/
└── Stacking/
    ├── Cache_Results/
    │   └── Cache-Example-Stacking_Classifiers_Results_Run_1.csv
    └── Statistics/
        ├── Manifest.csv
        └── Within_Runs/
            └── Observations.csv
```

This sketch shows the two source types. A verified report also needs **all other members listed in its manifest**. Keep numbered cache files separate from report exports. The augmentation grid expects the current 40-column version 2 schema and excludes backup files.

| Input | What to check |
| --- | --- |
| Discovery | Keep the results in ordinary directories. Discovery skips symbolic links and has a scan budget of 150,000 entries. Narrow the root for very large archives. |
| Regular reports | The standard reader limits a file to 32 MiB. CSV headers must have distinct, nonempty names and rows must have consistent widths. |
| CSV preview | Check the preview notice at 50,000 rows. Where offered, a raw projected page reads up to 1,000 rows without preview filters. Full-file grouped analysis supports up to four grouping fields within its limits. |
| Verified observations | Check manifest hashes and row counts. Allow up to 32 MiB per member, 128 MiB total and 150,000 observations per report. |
| GA fitness database | Keep `GA_Progress/fitness-*.sqlite3` intact. Read-only inspection can refuse a database with active journal files. Wait for a stable snapshot. |
| Supplementary reports | Explainability reports and memory-watch JSONL samples can come from separate roots. Confirm their paths in Data Sources. |

## Export guide

| To save | Use | Scope |
| --- | --- | --- |
| A customized table | **Prepare filtered table CSV** | Matching rows across pages of that table, in selected column order. A preview still limits the input. |
| An exploratory cohort | The observation download in Data Explorer | Loaded rows after observation filters, independent of table presentation. |
| A ratio comparison | **Download filtered CSV** | Selected groups and ratios in the grid's sort order, with raw numeric values. |
| A methodology result | **Download complete table (CSV)** | Full analytical result for the cohort, including rows beyond the displayed top ranks. |
| All four core tables | **Download complete four-table analysis** → **Prepare four tables** → **Download four tables (ZIP)** | Matched comparison and three rankings with a manifest. |
| A figure or publication table | Publication controls where available | Prepare LaTeX or export a PNG, SVG or PDF. Static figure rendering needs Kaleido and a compatible Chrome installation. |

The four-table archive contains `matched_comparison.csv`, `best_f1.csv`, `best_accuracy.csv`, `best_combined.csv` and `manifest.json`. Keep the manifest with the tables to preserve source digests, filters, tolerance, score weight and checksums. A publication bundle can include the analysis CSV, LaTeX, manifest and figure files. Check sampling captions when comparing plotted point counts with exported rows.

Before sharing a download, inspect filenames, machine details and dataset identifiers. CSV exports can escape spreadsheet formulas in text fields. Keep the source artifacts for reproducibility.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| The browser did not open | Check headless mode and the printed port and URL prefix. Keep the launcher running. |
| A dashboard is missing | Check `hidden_pages` and the settings file used by the running process. |
| Overview is empty | Check the parent directory, dataset scope, access permissions and symbolic links. Refresh the inventory and inspect Data Sources. |
| A chart is missing | Check the analysis section and required fields. Clear observation filters, inspect valid numeric counts and opt in to large analyses where offered. |
| A result changed while loading | Wait for the producer to finish writing. Refresh and select the file again. Keep cache backups and journals intact. |
| A verified report fails | Check that the manifest and all files came from the same export. Retrieve a complete matching snapshot. |
| A comparison returns few rows | Clear coverage and run filters. Confirm both levels exist in the same run. Inspect the audit for incompatible settings or missing evidence. |
| CSV order differs from the screen | For a standard table use **Sort entire table by** and prepare the download again. For the augmentation grid use its own header and download button. |
| Appearance or metric choices disappeared | Check the browser profile, hostname, port and site storage. Private browsing can discard preferences. |

## Validation

For a quick navigation check run `make dashboards-test`. For the full browser checks, use the dashboard environment with the [development dependencies and Chromium](README.md#setup) installed. From the repository root on macOS or Linux, run the following commands.

```bash
source "${DDOS_DASHBOARD_VENV:-$HOME/.venvs/ddos-results-dashboard}/bin/activate"
python -W error -m Dashboards.headless_check
python -W error -m Dashboards.figure_check
python -W error -m Dashboards.table_check
python -W error -m Dashboards.smoke_check
python -W error -m Dashboards.browser_check --output "$(mktemp -d)"
```

These checks exercise temporary fixtures. For a manual check, switch themes, narrow the dataset, verify a known value against its source, reverse a numeric sort and compare a downloaded CSV with the filtered row count. Keep captures of private results outside the repository.

[Back to the dashboard index](#find-a-dashboard)
