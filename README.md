<div align="center">

# [DDoS-Detector.](https://github.com/BrenoFariasdaSilva/DDoS-Detector) <img src=".assets/Images/ddos-detector.svg" width="28" height="28" alt="">

</div>

<div align="center">

**End-to-End Machine Learning Framework for Large-Scale, Reproducible, and Cross-Domain Research**

DDoS-Detector is an open-source, end-to-end machine learning framework for large-scale, reproducible, and cross-domain research, originally developed and experimentally evaluated for DDoS detection.

The name reflects the original DDoS research at the Federal University of Technology – Paraná (UTFPR). Researchers can reuse the tabular classification pipeline for compatible datasets. Start with the [format and schema guide](docs/dataset-compatibility.md) or run the [synthetic sensor example](docs/sensor-example.md).

Designed for computationally demanding research, the framework incorporates adaptive parallel execution, CPU/GPU resource management, disk-backed data processing, memory-efficient training, persistent caching, checkpoint recovery, configurable experiments, statistical reporting across repeated runs, real-time progress monitoring, ETA estimation, and Telegram notifications.

In the 13-class CICDDoS2019 benchmark (approximately **48.7 million original network-flow records**), the December 14, 2026 snapshot contains **484 recorded individual-classifier evaluations across five partially completed runs**. The highest recorded weighted F1-score is **89.8812%** (LSTM + RFE, default hyperparameters, original data, Run 2). The highest recorded accuracy is **91.0113%** (LSTM + RFE, default hyperparameters, 25% training augmentation, Run 1). These are distinct evaluations, not a single combined score.

Detailed experimental results: [RESULTS.md](RESULTS.md).

[Explore the dashboards](DASHBOARDS.md) with screenshots, analysis walkthroughs and export instructions.

**Zenodo results publication** is an independent path from experiment outputs to a public DOI. The [offline bundler](Scripts/zenodo_bundle.py) packages dataset results into a manifest and archive parts. The [publisher](Scripts/zenodo_publish.py) verifies a new or existing snapshot. The [deposit client](Scripts/zenodo_deposit.py) uploads results-only drafts, submits approved releases to the [Zenodo community](https://zenodo.org/communities/brenofariasdasilva/) and verifies public files. The [citation tracker](Scripts/zenodo_citations.py) prepares manual CAIDA reports for applicable versions.

[Explore the full architecture and Zenodo workflow](https://brenofariasdasilva.github.io/DDoS-Detector/) · [Browse the GitDiagram overview](https://gitdiagram.com/brenofariasdasilva/ddos-detector)

---

</div>

<div align="center">

![Framework](https://img.shields.io/badge/Framework-End--to--End%20ML-2563EB)
![Lines Of Code](https://raw.githubusercontent.com/BrenoFariasdaSilva/DDoS-Detector/image-data/badge.svg)
![GitHub Code Size in Bytes](https://img.shields.io/github/languages/code-size/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Commits](https://img.shields.io/github/commit-activity/t/BrenoFariasdaSilva/DDoS-Detector/main)
![GitHub Last Commit](https://img.shields.io/github/last-commit/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Forks](https://img.shields.io/github/forks/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Language Count](https://img.shields.io/github/languages/count/BrenoFariasdaSilva/DDoS-Detector)
![GitHub License](https://img.shields.io/github/license/BrenoFariasdaSilva/DDoS-Detector)
[![GitHub Stars](https://img.shields.io/github/stars/BrenoFariasdaSilva/DDoS-Detector)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/stargazers)
![GitHub Contributors](https://img.shields.io/github/contributors/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Created At](https://img.shields.io/github/created-at/BrenoFariasdaSilva/DDoS-Detector)
[![Latest Release](https://img.shields.io/github/v/release/BrenoFariasdaSilva/DDoS-Detector)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/releases/latest)
![wakatime](https://wakatime.com/badge/github/BrenoFariasdaSilva/DDoS-Detector.svg)
[![Open Issues](https://img.shields.io/github/issues/BrenoFariasdaSilva/DDoS-Detector)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues)
[![Closed Issues](https://img.shields.io/github/issues-closed/BrenoFariasdaSilva/DDoS-Detector)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues?q=is%3Aissue+is%3Aclosed)
[![Open Pull Requests](https://img.shields.io/github/issues-pr/BrenoFariasdaSilva/DDoS-Detector)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pulls)
[![Closed Pull Requests](https://img.shields.io/github/issues-pr-closed/BrenoFariasdaSilva/DDoS-Detector)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pulls?q=is%3Apr+is%3Aclosed)
[![Monthly Commits](https://img.shields.io/github/commit-activity/m/BrenoFariasdaSilva/DDoS-Detector/main)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/commits)
[![Merged PRs](https://img.shields.io/github/issues-search/BrenoFariasdaSilva/DDoS-Detector?query=is%3Apr%20is%3Amerged&label=merged%20PRs&color=blue)](https://github.com/BrenoFariasdaSilva/DDoS-Detector/pulls?q=is%3Apr+is%3Amerged)
![Language](https://img.shields.io/badge/Language-Python-3776AB)
![Evaluated domain](https://img.shields.io/badge/Evaluated%20domain-DDoS%20Detection-b21d41)
![Data](https://img.shields.io/badge/Data-Tabular%20classification-2563EB)
<a href="https://gitdiagram.com/brenofariasdasilva/ddos-detector?utm_source=readme&utm_medium=badge"><img src="https://gitdiagram.com/diagram-badge.svg" alt="GitDiagram repository overview" height="20"></a>
![Feature Selection](https://img.shields.io/badge/Feature%20Selection-PCA%20%7C%20RFE%20%7C%20GA%20%7C%20Extra%20Trees-237b7c)
![Classifiers](https://img.shields.io/badge/Catalog-16%20Individual%20%2B%20Stacking-0984e3)
![AutoML](https://img.shields.io/badge/AutoML-Optuna-e67e22)
![Augmentation](https://img.shields.io/badge/Augmentation-WGAN--GP-6c5ce7)
![Explainability](https://img.shields.io/badge/Explainability-SHAP%20%7C%20LIME-8e44ad)

![RepoBeats Statistics](https://repobeats.axiom.co/api/embed/deca67a753c6ad283c2b87e95f2b676767739706.svg "Repobeats analytics image")

</div>

## Table of Contents

- [DDoS-Detector. ](#ddos-detector-)
  - [Table of Contents](#table-of-contents)
  - [Introduction](#introduction)
  - [End-to-End Machine Learning Lifecycle](#end-to-end-machine-learning-lifecycle)
  - [Architecture](#architecture)
    - [Framework Architecture](#framework-architecture)
    - [Methodology-to-Code Workflow](#methodology-to-code-workflow)
    - [Experimental Methodology](#experimental-methodology)
  - [Features/Capabilities](#featurescapabilities)
    - [Supported Classifiers](#supported-classifiers)
  - [Setup](#setup)
    - [Git](#git)
      - [Linux](#linux)
      - [macOS](#macos)
      - [Windows](#windows)
    - [Clone the Repository](#clone-the-repository)
    - [Python, Pip and Venv](#python-pip-and-venv)
      - [Linux](#linux-1)
      - [macOS](#macos-1)
      - [Windows](#windows-1)
    - [Make](#make)
      - [Linux](#linux-2)
      - [macOS](#macos-2)
      - [Windows](#windows-2)
    - [Dependencies/Requirements](#dependenciesrequirements)
  - [Usage](#usage)
    - [Stacking training augmentation](#stacking-training-augmentation)
    - [Automatic OOM recovery](#automatic-oom-recovery)
      - [Select independent Stacking runs](#select-independent-stacking-runs)
      - [Identify a run during execution](#identify-a-run-during-execution)
      - [Check resource capacity before selecting runs](#check-resource-capacity-before-selecting-runs)
    - [Interpreting Stacking memory](#interpreting-stacking-memory)
    - [Automatic recovery after Linux reboot](#automatic-recovery-after-linux-reboot)
      - [Recovery management](#recovery-management)
      - [Explicit Telegram recovery events](#explicit-telegram-recovery-events)
      - [Server setup and verification](#server-setup-and-verification)
      - [Disposable proof of unattended boot](#disposable-proof-of-unattended-boot)
    - [Runtime controls and provenance](#runtime-controls-and-provenance)
    - [Stacking cache and recovery](#stacking-cache-and-recovery)
    - [Completed model retention](#completed-model-retention)
  - [Results](#results)
    - [Data augmentation comparison dashboard](#data-augmentation-comparison-dashboard)
    - [Methodology comparison dashboard](#methodology-comparison-dashboard)
  - [How to Cite?](#how-to-cite)
  - [Contributing](#contributing)
  - [Collaborators](#collaborators)
  - [License](#license)
    - [Apache License 2.0](#apache-license-20)

## Introduction

The framework separates dataset conversion, feature studies, generation, tuning, classification and reporting. Researchers can extend the [classifier catalog](classifiers/catalog.py), configure runs in [YAML](config.yaml.example) and compare repeated evaluations using a shared result schema. Disk-backed arrays and resource-aware worker scheduling support large workloads. The [performance and compatibility report](docs/performance.md) gives CPU measurements for one reporting stage and the limits of the validation.

| Evidence | Scope |
|---|---|
| Recorded experiments | [CICDDoS2019 results](RESULTS.md) cover an incomplete network classification grid. The LATAM DDoS IoT section describes preparation. |
| Tested example | [Synthetic industrial monitoring](docs/sensor-example.md) exercises numeric sensor classification and a held-out evaluation. |
| Prospective research | Healthcare outcome classification, finance and fraud detection, telecommunications fault diagnosis and environmental sciences require appropriate labels, domain validation and suitable group or time splits. |

The lifecycle supports research experiments. It provides no evidence of real-time deployment readiness. Share the exact revision, environment, configuration, input identities and run coverage with results so others can reproduce the comparison. The live stars and forks badges indicate community interest only.

Verified results must be published in the [Breno Farias da Silva Zenodo community](https://zenodo.org/communities/brenofariasdasilva/). Use `make zenodo-publish` and follow the [review and publication guide](docs/zenodo.md#publish-a-reviewed-snapshot). A private draft or pending community submission is not a public result.

## End-to-End Machine Learning Lifecycle

The framework covers nine conceptual stages. The solid path below follows an individual model with default parameters. Dashed branches show optional work.

```mermaid
flowchart TD
    A["01 · Dataset Engineering<br/>Conversion · Profiling · Compatibility"] --> B["02 · Preprocessing<br/>Clean · Split · Fit on training rows"]
    B --> C["03 · Feature Representation<br/>Full or selected features · PCA"]
    C --> F["06 · Model Training<br/>Individual classifiers · Optional stacking"]
    C -.-> D["04 · Training Augmentation<br/>Use compatible synthetic samples"]
    D -.-> F
    C -.-> E["05 · Manual Optimization<br/>Load matching search results"]
    E -.->|"selected settings"| F
    F --> G["07 · Evaluation<br/>Original holdout · Metrics"]
    G -.-> H["08 · Model Explainability<br/>Original-only path"]
    G --> I["09 · Reporting<br/>Statistics · Dashboards · Exports"]
    H -.-> I
    I -.-> ZB["Offline Zenodo bundle<br/>Manifest and archive parts"]
    ZB -.->|"Verified results only"| ZP["Zenodo community review<br/>Public DOI if accepted"]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef ml fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef science fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    class A,B,C data
    class D,E,F ml
    class G,H,I science
```

The stages describe capabilities. AutoML can conduct its own search, training and evaluation. See [the worked example](docs/reproduce.md) for a run that uses the solid path.

## Architecture

[Open the interactive Archify diagram](https://brenofariasdasilva.github.io/DDoS-Detector/) ([editable JSON](docs/architecture/experimental-path/experimental-path.architecture.json), [regeneration guide](docs/architecture/README.md)). The map distinguishes core Stacking stages from independent tools and conditional paths. Download the [standalone viewer](docs/architecture/experimental-path/index.html) to inspect its pinned source links locally.

### Framework Architecture

```mermaid
flowchart TB
    INPUT[("Compatible labeled tables")] --> DATA
    subgraph DATA["Data Engineering"]
        direction LR
        A["Dataset Engineering"] --> B["Preprocessing"] --> C["Feature Engineering"]
    end
    subgraph ML["Machine Learning"]
        direction LR
        E["Model Configuration"] --> F["Training"]
        E -.-> D["Optional Training Augmentation"] -.-> F
    end
    subgraph SCI["Scientific Evaluation"]
        direction LR
        G["Evaluation"] --> I["Statistical Analysis"]
        G -.-> H["Optional model explainability"]
    end
    DATA --> ML --> SCI
    subgraph INFRA["Cross-Cutting Computational Infrastructure"]
        J["CPU/GPU Management · Parallel Execution"]
        K["Persistent Caching · Checkpoint Recovery"]
        L["OOM Recovery · Memory-Efficient Processing"]
        M["Experiment Provenance · Progress and Notifications"]
    end
    INFRA -.- DATA
    INFRA -.- ML
    INFRA -.- SCI
    SCI --> OUT["Scientific Results"]
    OUT --> DASH["Interactive Dashboards"]
    OUT --> EXPORT["CSV / LaTeX Publication Exports"]
    OUT -.-> ZB["Offline Zenodo bundle<br/>Manifest and archive parts"]
    ZB -.->|"Verified results only"| ZP["Zenodo community review<br/>Public DOI if accepted"]
    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef ml fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef science fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    classDef infra fill:#f1f5f9,stroke:#64748b,color:#334155
    class INPUT,A,B,C data
    class D,E,F ml
    class G,H,I,OUT,DASH,EXPORT science
    class J,K,L,M infra
```

Dashed connections indicate optional paths or shared infrastructure. Recovery and resource-management capabilities depend on the entry point, configuration and platform; see [Usage](#usage).

Use `make zenodo-bundle-dataset DATASET="CAIDA 2007"` or `make zenodo-bundle-all` offline. Run `make zenodo-publish` separately to generate or select a snapshot. Full bundles stay local. Only verified results with [reviewed metadata and redistribution rights](docs/zenodo.md) can go to community review.

The next diagram traces the repository modules. [Recorded coverage](RESULTS.md) is narrower than the available software paths.

### Methodology-to-Code Workflow

Solid arrows show the main data and control relationships. Dashed arrows mark independent tools, optional paths or artifact handoffs. The [GitDiagram overview](https://gitdiagram.com/brenofariasdasilva/ddos-detector) selects components automatically. Use the diagram below to trace the complete Zenodo workflow.

```mermaid
flowchart TD

subgraph group_data["Dataset engineering"]
  node_conversion["Dataset conversion"]
  node_descriptor["Dataset reports"]
  node_preprocessing["Preprocessing and splits"]
end

subgraph group_methods["Modeling methods"]
  node_feature_selection["GA feature masks<br/>[genetic_algorithm.py]"]
  node_pca["PCA reduction<br/>[pca.py]"]
  node_rfe["RFE selection<br/>[rfe.py]"]
  node_extra_trees["Extra Trees ranking<br/>[extratrees.py]"]
  node_augmentation["WGAN-GP samples<br/>[wgangp.py]"]
  node_hpo["Manual search<br/>[hyperparameters_optimization.py]"]
  node_classifiers["Individual classifiers<br/>[catalog.py]"]
  node_automl["Optuna AutoML<br/>[automl_pipeline.py]"]
  node_explainability["Model explainability"]
end

subgraph group_runtime["Experiment runtime"]
  node_configuration["Experiment configuration<br/>[configuration.py]"]
  node_main_eval["Classifier evaluation<br/>[main.py]"]
  node_stacking["Stacking experiments<br/>[stacking.py]"]
  node_recovery["OOM and restart recovery<br/>[oom_supervisor.py]"]
  node_metadata["Run and hardware metadata<br/>[run_metadata.py]"]
end

subgraph group_insights["Research insights"]
  node_results["Stacking outputs"]
  node_cache["Per-run result cache"]
  node_baseline_results["Baseline summaries"]
  node_statistics["Repeated-run statistics"]
end

subgraph group_dashboard["Results dashboard"]
  node_dashboard_app["Dashboard application<br/>[app.py]"]
  node_inventory["Artifact inventory<br/>[catalog.py]"]
  node_readers["Artifact readers<br/>[readers.py]"]
  node_research_views["Research views<br/>[views.py]"]
  node_table_view["Interactive tables<br/>[table_view.py]"]
end

subgraph release_path["Zenodo bundling and publication"]
  node_bundle["Offline bundler<br/>zenodo_bundle.py"]
  node_snapshot[("Bundle/ snapshot<br/>Manifest and archive parts")]
  node_verify["Publisher<br/>Restore and verify checksums"]
  node_local["Local only<br/>Full content or dry run"]
  node_deposit["Authenticated deposit<br/>Resume from journal"]
  node_review["Community review<br/>brenofariasdasilva"]
  node_public["Verify public DOI,<br/>membership and files"]
  node_bundle --> node_snapshot
  node_snapshot --> node_verify
  node_verify -->|"Full or dry run"| node_local
  node_verify -->|"Screened results only"| node_deposit
  node_deposit -.->|"Approved metadata and rights"| node_review
  node_review -.->|"Accepted"| node_public
  node_public -.->|"Verified CAIDA reference"| node_caida["Manual CAIDA report<br/>Track receipt by version DOI"]
end

node_researcher(("Researcher"))
node_results -.->|"Selected artifacts"| node_bundle
node_researcher -.->|"Generate offline"| node_bundle
node_researcher -.->|"Select existing snapshot"| node_verify
node_external_data[("Compatible labeled inputs")]
node_researcher -->|"configures"| node_configuration
node_configuration --> node_stacking
node_configuration -.-> node_main_eval
node_external_data --> node_stacking
node_external_data -.-> node_main_eval
node_external_data -.-> node_descriptor
node_conversion -.->|"validate schema"| node_external_data
node_main_eval --> node_baseline_results
node_stacking --> node_preprocessing
node_feature_selection -.->|"names"| node_stacking
node_pca -.->|"component count"| node_stacking
node_rfe -.->|"names"| node_stacking
node_extra_trees -.->|"ranking"| node_stacking
node_augmentation -.->|"training candidates"| node_stacking
node_hpo -.->|"parameter artifacts"| node_stacking
node_stacking -->|"individual grid"| node_classifiers
node_stacking -.->|"original rows for separate study"| node_automl
node_stacking -.->|"original only"| node_explainability
node_stacking -.-> node_recovery
node_stacking --> node_metadata
node_stacking -->|"completed rows"| node_cache
node_cache -.->|"compatible resume"| node_stacking
node_cache --> node_statistics
node_stacking --> node_results
node_statistics --> node_results

node_researcher -->|"opens dashboard"| node_dashboard_app
node_dashboard_app -->|"builds inventory"| node_inventory
node_dashboard_app -->|"loads artifacts"| node_readers
node_dashboard_app -->|"routes views"| node_research_views
node_research_views -->|"renders tables"| node_table_view
node_results -->|"provides artifacts"| node_dashboard_app

click node_bundle "https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/main/Scripts/zenodo_bundle.py"
click node_verify "https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/main/Scripts/zenodo_publish.py"
click node_deposit "https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/main/Scripts/zenodo_deposit.py"
click node_caida "https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/main/Scripts/zenodo_citations.py"
click node_public "https://zenodo.org/communities/brenofariasdasilva/"
click node_hpo "https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/main/hyperparameters_optimization.py"
click node_cache "https://github.com/BrenoFariasdaSilva/DDoS-Detector/blob/main/utils/stacking/cache_storage.py"
click node_configuration "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/configuration.py"
click node_main_eval "https://github.com/brenofariasdasilva/ddos-detector/blob/main/main.py"
click node_stacking "https://github.com/brenofariasdasilva/ddos-detector/blob/main/stacking.py"
click node_conversion "https://github.com/brenofariasdasilva/ddos-detector/blob/main/dataset_converter.py"
click node_descriptor "https://github.com/brenofariasdasilva/ddos-detector/blob/main/dataset_descriptor.py"
click node_preprocessing "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/stacking/preprocessing_pipeline.py"
click node_feature_selection "https://github.com/brenofariasdasilva/ddos-detector/blob/main/genetic_algorithm.py"
click node_pca "https://github.com/brenofariasdasilva/ddos-detector/blob/main/pca.py"
click node_rfe "https://github.com/brenofariasdasilva/ddos-detector/blob/main/rfe.py"
click node_extra_trees "https://github.com/brenofariasdasilva/ddos-detector/blob/main/extratrees.py"
click node_augmentation "https://github.com/brenofariasdasilva/ddos-detector/blob/main/wgangp.py"
click node_classifiers "https://github.com/brenofariasdasilva/ddos-detector/blob/main/classifiers/catalog.py"
click node_automl "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/stacking/automl_pipeline.py"
click node_explainability "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/stacking/explainability_pipeline.py"
click node_recovery "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/oom_supervisor.py"
click node_metadata "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/run_metadata.py"
click node_results "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/stacking/final_file_storage.py"
click node_statistics "https://github.com/brenofariasdasilva/ddos-detector/blob/main/utils/stacking/statistics_analysis.py"
click node_dashboard_app "https://github.com/brenofariasdasilva/ddos-detector/blob/main/Dashboards/app.py"
click node_inventory "https://github.com/brenofariasdasilva/ddos-detector/blob/main/Dashboards/catalog.py"
click node_readers "https://github.com/brenofariasdasilva/ddos-detector/blob/main/Dashboards/readers.py"
click node_research_views "https://github.com/brenofariasdasilva/ddos-detector/blob/main/Dashboards/views.py"
click node_table_view "https://github.com/brenofariasdasilva/ddos-detector/blob/main/Dashboards/table_view.py"

classDef toneNeutral fill:#f8fafc,stroke:#334155,stroke-width:1.5px,color:#0f172a
classDef toneBlue fill:#dbeafe,stroke:#2563eb,stroke-width:1.5px,color:#172554
classDef toneAmber fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f
classDef toneMint fill:#dcfce7,stroke:#16a34a,stroke-width:1.5px,color:#14532d
classDef toneRose fill:#ffe4e6,stroke:#e11d48,stroke-width:1.5px,color:#881337
classDef toneIndigo fill:#e0e7ff,stroke:#4f46e5,stroke-width:1.5px,color:#312e81
classDef toneTeal fill:#ccfbf1,stroke:#0f766e,stroke-width:1.5px,color:#134e4a
class node_conversion,node_descriptor,node_preprocessing toneBlue
class node_hpo,node_feature_selection,node_pca,node_rfe,node_extra_trees,node_augmentation,node_classifiers,node_automl,node_explainability,node_external_data toneAmber
class node_configuration,node_main_eval,node_stacking,node_recovery,node_metadata toneMint
class node_cache,node_results,node_baseline_results,node_statistics toneRose
class node_dashboard_app,node_inventory,node_readers,node_research_views,node_table_view,node_researcher toneIndigo
```

Standalone feature scripts write results under `Feature_Analysis/`. The Stacking runner reads GA, RFE and Extra Trees feature names or a PCA component count. It fits or reuses its own training-fitted PCA and applies the matching transform to the holdout. Full features and explicit lists are also available. Cleaning can remove constant columns before splitting and discard nonnumeric predictors. Check the resulting schema and record the split.

The individual grid fits on training data and scores on the original holdout. A `cv_method` field alone does not establish ten independent test folds. Optional stacking uses ten stratified folds to generate out-of-fold training inputs. The training-partition scaler can be shared across those folds. AutoML has configurable cross-validation. Standalone selectors have separate protocols, and the [PCA chooser](utils/stacking/feature_artifact_loading.py) can rank by `test_f1_score`. Manual search uses ten folds and fits transforms within its search procedure. External selections can still introduce bias. Verify each upstream artifact before claiming nested validation.

[AutoML](utils/stacking/automl_pipeline.py) takes original cleaned or recombined rows and prepares its own split, scaling, search and evaluation. Check the predictor list before comparing it with the individual grid. AutoML takes the target from the final column but drops the last **numeric** column when constructing predictors. With a text target this can discard a real predictor. The [sensor example](docs/reproduce.md) disables AutoML.

Supply an isolated training CSV to `wgangp.py`. It trains on the supplied population. In the [ratio experiments](utils/stacking/dataset_evaluation.py), `--test-augmentation` controls comparisons of training strategies. Synthetic rows supplement training after the original split. The evaluation uses the original holdout. The December 14 [snapshot](RESULTS.md) includes 405 original-only and 79 augmented-training observations. Stored scores alone cannot verify generator isolation or identical split membership.

`dataset_descriptor.py` provides optional diagnostics. The `main.py` baseline builds its own models and summaries. Stacking writes run caches under `Stacking/Cache_Results/` by default. [Retention settings](#completed-model-retention) determine which classifier binaries remain. Match predictor and label semantics before considering reuse on another dataset.

Follow [planning](utils/stacking/planning.py), [run metrics](utils/stacking/run_metrics.py) and [SHAP helpers](utils/stacking/shap.py) for the supporting code. The [Makefile](Makefile) launches scripts independently.

### Experimental Methodology

This diagram shows the intended separation for a classification study. The researcher supplies isolated upstream inputs and must verify their provenance.

```mermaid
flowchart TD
    A[("Labeled dataset")] --> B["Dataset Preparation"] --> S["Training / Testing Split"]
    S --> TRAIN["Original Training Partition"]
    S --> TEST["Original Held-Out Test Partition"]
    TRAIN --> FIT["Fit Training-Scoped Transformations"]
    FIT --> FS["Feature Representations<br/>Full · GA · RFE · PCA · Extra Trees"]
    FS --> TF["Apply Matching Fitted Transformations"]
    TEST --> TF
    FS --> AUG["Training Strategies<br/>Original-only or Configured Synthetic Ratios"]
    TRAIN -.-> GAN["WGAN-GP<br/>Pre-isolated Training Input"]
    GAN -.-> AUG
    AUG --> OPT["Default or Optimized Hyperparameters"]
    OPT --> MODELS["Individual Classifiers · Optional Stacking"]
    B -.->|"original rows"| AUTO["Optional AutoML<br/>Own split · Search · Evaluation"]
    AUTO -.-> REPORT
    MODELS --> EVAL["Held-Out Evaluation"]
    TF --> EVAL
    EVAL --> METRICS["Classification Metrics · Confusion Matrices"]
    EVAL -.-> EXPLAIN["Optional Explainability · Original Only"]
    METRICS --> STATS["Repeated-Run Statistical Analysis"]
    STATS --> REPORT["Scientific Reporting"]
    EXPLAIN -.-> REPORT
    REPORT --> DASH["Dashboards"]
    REPORT --> EXPORT["Publication Exports"]
    REPORT -.-> ZB["Offline Zenodo bundle<br/>Manifest and archive parts"]
    ZB -.->|"Verified results only"| ZP["Zenodo community review<br/>Public DOI if accepted"]
    classDef data fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    classDef ml fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    classDef science fill:#e0f2fe,stroke:#0284c7,color:#0c4a6e
    class A,B,S,TRAIN,TEST,FIT,FS,TF data
    class AUG,GAN,OPT,MODELS,AUTO ml
    class EVAL,METRICS,EXPLAIN,STATS,REPORT,DASH,EXPORT science
```

This is a conceptual design, not proof of a fully nested or leakage-free selection procedure. Standalone selector and generator artifacts have their own provenance and must be checked for training isolation. Synthetic ratios are configurable; the original-only control is 0%, and supported nested-selection additions include 5%, 10%, 15%, 25%, 50%, 75% and 100% relative to original training rows. See [Stacking training augmentation](#stacking-training-augmentation) and [Results](#results) for actual recorded coverage.

## Features/Capabilities

- **Dataset engineering** includes tabular conversion, optional PCAP and STATS ingestion, dataset profiles, t-SNE plots and compatibility reports. [Check the four output formats and reader limitations](docs/dataset-compatibility.md).
- **Feature selection:** Full features, PCA, RFE, Genetic Algorithm (GA), Extra Trees and explicit feature lists.
- **Hyperparameter optimization (HPO):** Feature-set-aware grid search and default-versus-optimized classifier evaluation. See [HPO configuration](config.yaml.example).
- **AutoML and stacking:** Optuna-based model and ensemble search; out-of-fold stacking with a default Random Forest meta-estimator and SVM excluded from base estimators.
- **Data augmentation** includes conditional WGAN-GP generation and checkpoint recovery. Stacking can supplement training while retaining original test rows. [Oversampling and weighting](utils/augmentation_baselines.py), [SMOTE](utils/interpolation_baselines.py) and [CTGAN or TVAE](utils/generative_baselines.py) are separate programmatic controls with their own dependencies and validation requirements.
- **Experiment execution:** `separate_files`, `combined_files` and `both` execution modes; repeated runs, configurable experiment filters, historical runtime sorting and parallel worker controls.
- **Performance and memory:** CPU/GPU resource management, disk-backed arrays, execution-local dataset reuse, low-memory mode and automatic OOM recovery.
- **Caching and recovery:** Persistent experiment results, checkpoint-based GA recovery, parallel feature-mask evaluation and opt-in hybrid CPU scheduling; the remainder-aware GA candidate requires validation before production use.
- **Model explainability** covers [SHAP, LIME, permutation and model-specific importance](utils/stacking/explainability_pipeline.py). Available outputs depend on the estimator and configuration.
- **Monitoring and notifications:** Progress tracking, ETA estimation, sound alerts, Telegram notifications and validated stacking runtime controls. See [durable local and cross-host Telegram delivery](docs/telegram-delivery.md) and [HPO notification policy](utils/hpo_notifications.py).
- **Statistical reporting:** Cache-wide experiment comparisons, across-run statistics and a report-only CLI. See [stacking cache statistics](utils/stacking/statistics_analysis.py).
- **Dashboards:** Independent, read-only Streamlit interface for exploring experiment artifacts without starting training or inference. See [dashboard entry point](Dashboards/app.py).

### Supported Classifiers

| Category | Models |
| --- | --- |
| Conventional ML (10) | Random Forest, SVM, XGBoost, Logistic Regression, KNN, Nearest Centroid, Gradient Boosting, LightGBM, Extra Trees, Decision Tree |
| Neural/deep learning (6) | MLP, FT-Transformer, Tabular ResNet, ResNet18, AutoEncoder, LSTM |
| Ensemble | scikit-learn `StackingClassifier` |

The [shared catalog](classifiers/catalog.py) registers 16 individual families. The checked-in [configuration](config.yaml) lists 14 for Stacking, with Extra Trees and Decision Tree available on request. [Manual search](hyperparameters_optimization.py) starts with nine and has [seven opt-in families](classifiers/hpo_catalog.py). The AutoML constructor accepts 15 names, excluding Nearest Centroid. Its actual search space depends on the study. [The separate baseline](main.py) builds nine models. See the [LSTM sequence protocol](utils/lstm_sequences.py) before comparing sample counts.

These counts describe implementations. The [December snapshot](RESULTS.md) contains individual evaluations and has no SVM, meta-classifier or AutoML rows.

For guarded KNN inference tuning and target-workload validation, see [exact KNN inference implementation](classifiers/_knn_prediction.py) and [benchmark](Scripts/benchmark_knn_exact.py).

## Setup

For a first run, [classify a synthetic CSV and verify recovery](docs/reproduce.md). The walkthrough uses an isolated environment, one estimator and a disposable workspace. The Make setup below also configures supported services.

### Git

Install Git to clone the source and record the revision used for your experiments.

#### Linux

To install `git` on Linux, run:

```bash
sudo apt install git -y # For Debian-based distributions (e.g., Ubuntu)
```

#### macOS

If you don't have Homebrew installed, you can install it by running the following command in your terminal:

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

To install `git` on MacOS, you can use Homebrew:

```bash
brew install git
```

#### Windows

On Windows, you can download `git` from the official website [here](https://git-scm.com/downloads) and follow the installation instructions provided there.

### Clone the Repository

```bash
git clone "https://github.com/BrenoFariasdaSilva/DDoS-Detector.git"
cd "DDoS-Detector"
git rev-parse HEAD
```

### Python, Pip and Venv

Use Python 3.12, the version used by the validation workflows, with Pip and the `venv` module. If `python3` selects another version, create the environment with `make dependencies PYTHON_CMD=python3.12`. The pinned scientific dependencies are not a claim of compatibility with every Python 3 release.

#### Linux

On distributions that provide these versioned packages:

``` bash
sudo apt install python3.12 python3.12-venv -y
```

Package availability varies by distribution. Verify `python3.12 --version` before creating the project environment.

#### macOS

``` bash
brew install python@3.12
```

#### Windows

Install Python 3.12 from the official [Windows downloads](https://www.python.org/downloads/windows/), enable "Add Python to PATH", and restart your terminal. Verify the selected version and create the environment explicitly:

```powershell
py -3.12 --version
py -3.12 -m venv venv
```

### Make 

`Make` is used to run automated tasks defined in the project's Makefile, such as setting up environments, executing scripts, and managing Python dependencies.

#### Linux

``` bash
sudo apt install make -y
```

#### macOS

``` bash
brew install make
```

#### Windows

Available via Cygwin, MSYS2, or WSL.

### Dependencies/Requirements

1. Install the project dependencies with the following command:

   ```bash
   cd DDoS-Detector # Only if not in the repository root directory yet
   make dependencies
   ```

   This command creates the project virtual environment in `venv/`, installs the pinned Python dependencies in that environment, and automatically provisions and checks Chromium for table-image exports. Core experiment Make targets use this dependency setup; no separate `playwright install chromium` command is required. After successful installation, Make calls `services-setup` to provision supported Linux boot/OOM recovery and install, enable and start configured Telegram delivery services. Active services are not restarted, intentional recovery pauses remain in effect, and missing host permissions or incomplete role configuration are reported explicitly. See [automatic service setup](docs/telegram-delivery.md#automatic-user-service-setup) for the one-time private role configuration; normal setup requires no manual `systemctl` commands.

   **Automatic table-image setup (Linux, macOS and Windows):** the shared renderer uses the active virtual environment's interpreter and stores Playwright-managed browser binaries in `venv/playwright-browsers/`. A real headless screenshot verifies the installed revision before an experiment starts. If it is missing or incompatible, the setup installs the matching Chromium version. Concurrent experiments serialize browser installation with a file lock. On Linux, missing system libraries are installed when the process has root or non-interactive sudo access. No password prompt is attempted by detached jobs.

   When a browser download or system-library installation is restricted, a working system Chromium/Chrome/Edge is tried; otherwise the verified browser-free PNG renderer preserves the displayed table values, headers and row striping (CSS-specific styling may differ). If a browser stops working during a run, the exporter automatically switches to the browser-free renderer. The PNG is validated and atomically replaces its destination only after successful rendering. CSV/model generation and experiment settings are unchanged.

   Direct invocations such as `venv/bin/python pca.py` (Windows: `venv\Scripts\python.exe pca.py`) also check rendering before computation; imported exporters check lazily. For supported operating systems and browser networking requirements, see [Playwright's browser documentation](https://playwright.dev/python/docs/browsers). Browser setup cannot bypass network restrictions, administrator policy, insufficient disk space or unsupported operating systems. Other project dependencies retain their existing platform requirements.

   The rendering setup can be independently verified using `venv/bin/python -m utils.table_images` (Windows: `venv\Scripts\python.exe -m utils.table_images`). Regression tests run with `venv/bin/python -m unittest discover -s tests -p test_table_images.py -v`. The portability workflow checks managed Chromium installation and PNG exports in clean Linux, macOS and Windows virtual environments.

For the full build and test suite, start with the core environment and install the dashboard packages there too. Type checks and test collection import Streamlit and Plotly. The standalone dashboard launcher still uses its own environment.

```bash
make dev-dependencies
venv/bin/python -m pip install -c "requirements.txt" -r "requirements-dashboard.txt" -r "requirements-dev.txt"
make check-build
venv/bin/python -m pytest -ra -W error
```

`check-build` compiles every Git-tracked Python file, then runs Ruff, Flake8, Black, mypy and `pip check`. The separate `make fix-style` command **edits tracked Python files** with Black and Ruff whitespace fixes (W291, W292 and W293). Review the diff before committing. On Windows, use `venv\Scripts\python.exe` for direct Python commands.

The dashboard has a separate environment under `~/.venvs/ddos-results-dashboard/`. Run `make dashboards` to prepare its runtime requirements and launch Streamlit. See the [illustrated dashboard guide](DASHBOARDS.md#find-a-dashboard) for setup, controls and worked examples.

The local dashboard starts at `http://127.0.0.1:8517/DDoS-Detector/`. If that port is occupied, it tries the next port in sequence and prints the selected URL. The server binds only to `127.0.0.1`. Use `DASHBOARD_PORT`, `DASHBOARD_BASE_URL_PATH`, `DASHBOARD_AUTO_PORT=false`, and `DASHBOARD_MAX_PORT_ATTEMPTS` to configure launch behavior. For example:

```bash
make dashboards DASHBOARD_PORT=9000 DASHBOARD_BASE_URL_PATH=DDoS-Research
make dashboards DASHBOARD_HEADLESS=true
make dashboards DASHBOARD_PORT=8501 DASHBOARD_BASE_URL_PATH= DASHBOARD_AUTO_PORT=false
```

The sidebar appearance choice is stored per browser profile and origin alongside dashboard and dataset choices. A new port has a separate browser storage origin, so preferences from port 8501 or a previous fallback port must be selected again on first visit.
The native dataframe header uses one dark blue color in both appearances because Streamlit renders that header in a canvas; table cells follow the selected appearance. The sidebar selector controls the dashboard appearance, and the native Streamlit appearance menu is hidden to avoid conflicting choices.

For dashboard validation, use the dashboard environment’s Python to install the test dependencies and Chromium.

```bash
python -m pip install -c requirements.txt -r requirements-dashboard.txt -r requirements-dev.txt
python -m playwright install chromium
```

The constraints keep shared scientific and rendering dependencies on the repository's pinned versions. Run headless, figure, table, smoke and browser checks as `python -W error -m Dashboards.headless_check`, `Dashboards.figure_check`, `Dashboards.table_check`, `Dashboards.smoke_check` and `Dashboards.browser_check --output <temporary-directory>` respectively. These checks use temporary fixtures rather than training workloads.

To inspect existing experiment results in the browser without copying them, run `python -m Dashboards.browser_check --results-root Datasets --output <temporary-directory-outside-repository>`. Browser screenshots and logs contain result metadata; keep the output outside the repository.

The optional downloader uses HTTP links. Check availability, data terms and independent integrity evidence before using downloaded files. For CICDDoS2019, [the provider](https://www.unb.ca/cic/datasets/ddos-2019.html) requests citations to both the dataset and its associated paper.

```bash
make download_datasets
```

`download_datasets.sh` targets CICDDoS2019 (`CSV-01-12.zip`, `CSV-03-11.zip`) into `Datasets/CICDDoS2019` and CIC-IDS-2017 labelled flows into `Datasets/CICIDS2017`, using `wget` and `unzip`.

Manual dataset layout example:

```text
Datasets/
  CICDDoS2019/
    01-12/
    03-11/
  CICIDS2017/
    TrafficLabelling/
```

## Usage

For a bounded example, [run and verify one classification experiment](docs/reproduce.md). The following [Make targets](Makefile) are independent examples. Several use configured dataset directories and can launch substantial workloads. Inspect `make -n stacking` and `venv/bin/python stacking.py --help` first. The `stacking-full` preset requests combined files, training augmentation comparisons, feature selection and hyperparameters while disabling ensemble stacking and AutoML.

```bash
make dataset_converter
make dataset_descriptor
make dashboards
make genetic_algorithm
make extratrees
make pca
make rfe
make hyperparameters_optimization
make stacking
make stacking ARGS="--combined-files --dataset-path ./Datasets/CICDDoS2019/01-12 --disable-augmentation --disable-automl"
make stacking-full
make wgangp CSV_PATH=./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv MODE=train EPOCHS=60
```

To train with dedicated class-conditional fidelity batches, run
`python wgangp.py --mode train --csv_path ./Datasets/CICDDoS2019/01-12/DrDoS_DNS.csv --fidelity-batch-size 32`.
The same flag works in `both` mode. For generation from a dedicated checkpoint, use the matching flag with
`--csv_path` to select the versioned default output, or specify a separate `--out_file`. The adversarial sampler
and minibatch size stay the same. Correlation and quantile objectives require at least 32 original observations
in a class, and correlation also requires at least two variable encoded features.

The WGAN-GP metrics history and dashboard report objective activation counts by epoch and sample loss components
at `training.log_interval`. Zero loss can coincide with an active objective. Disabled objectives, unavailable
references and insufficient generated rows have distinct statuses. Loss sampling can be disabled with
`training.fidelity_diagnostics: false`.

For a newly generated population, pass `--distribution-diagnostic-rows 512` to `wgangp.py` or set
`quality.distribution_diagnostic_rows: 512` in YAML. The final `.quality.json` contains per-class marginals, matched-size
real-to-real calibration on disjoint samples of the audit reference, and bounded multivariate diagnostics.
Pairwise geometry excludes categorical codes, which have their own marginal and joint frequency distances.
The centroid-ball support estimates use Euclidean features, following the metric framework of
[Alaa et al.](https://proceedings.mlr.press/v162/alaa22a.html).
These descriptive measurements leave the existing domain and statistical acceptance rules unchanged.

Compare real training (TRTR), synthetic training (TSTR), and augmented training (TR+STR) on the same
real validation population. Supply the real training and validation partitions from your experiment.

```bash
python -m utils.synthetic_utility \
  --real-training train.csv --synthetic-training generated.csv --real-validation validation.csv \
  --label-column Label --classifier "Logistic Regression" --classifier "Nearest Centroid" \
  --feature-quality euclidean --output evaluation.validation_utility.json
```

Use repeatable `--feature` flags to select ordered raw predictors or `--trusted-stacking-bundle` with a saved
classifier bundle and its integrity sidecar to reuse the fitted Full, GA, RFE, PCA, Extra Trees, or explicit
representation. Without either option, the command uses standalone numeric features and fits a scaler on bounded
real training samples. The report records sampled and source class counts, classifier metrics, and compute measurements.
Use the `.validation_utility.json` suffix under a configured dashboard data root to view the report in WGAN-GP.

To compare saved epochs, generate the same class quotas to separate paths from each checkpoint and pass each
checkpoint/CSV pair to the validation selector. The selector verifies the checkpoint, CSV, and domain-report
digests, then ranks eligible candidates using real validation metrics and worst-class safeguards.

```bash
python wgangp.py --mode gen --csv_path source.csv --checkpoint epoch30.pt \
  --n_samples 4096 --out_file epoch30.csv --distribution-diagnostic-rows 512
python -m utils.wgangp_checkpoint_selection \
  --real-training train.csv --real-validation validation.csv --final-epoch 60 --interval 30 \
  --candidate 30 epoch30.pt epoch30.csv --candidate 60 epoch60.pt epoch60.csv \
  --output checkpoint-comparison.json
```

Training recovery continues from the latest eligible saved checkpoint. The comparison report identifies the
best evaluated epoch without modifying checkpoint files.

Set `generation.selection_validation` to a `utility_v1`, `distribution_v1`, `diversity_v1`,
`class_consistency_v1`, or `hybrid_v2` policy with explicit real training and
validation CSVs to rank a bounded shortlist from the complete candidates that pass generation quality checks.
The hybrid policy combines weighted F1, minimum class coverage and worst-class distribution fidelity.
Use an explicit separate `--out_file`
for these experiments.

`--preserve-source-precision` fits and decodes raw features as Float64 while keeping the encoded training
matrix Float32. This preserves large integer categories above the Float32 exact range. Optional
`--mmd-fidelity-weight`, `--diversity-fidelity-weight`, and `--classification-fidelity-weight` use dedicated
class batches and distinct artifact namespaces. Vary one weight at a time when measuring its effect.

`utils.wgangp_budget_search` provides a restartable Python API for sampling training configurations and
pruning at common cumulative optimizer update budgets. Its evaluator callback owns the isolated training run,
resumes its checkpoints, and returns the actual update and observation counts with validation evidence.
Call it from an installed local evaluator with
`python -m utils.wgangp_budget_search --spec study.json --evaluator experiment:evaluate --workspace scratch --time-limit 3600`.
The spec supplies `search_space`, `seed`, `max_trials`, `update_budgets`, `real_validation_sha256`, and
`scoring_policy`. The evaluator controls training on the supplied experiment data and cooperates with the deadline.

### Stacking training augmentation

Augmentation percentages are relative to the number of original training rows. An exact 25% addition therefore
accounts for 20% of the resulting training set. The proportional allocation and `legacy` row-selection policy are
the defaults. To isolate augmentation quantity across otherwise identical runs, use `--augmentation-selection
nested_v1` and configure `stacking.augmentation_ratios` with any of 5%, 10%, 15%, 25%, 50%, 75%, and 100%
as decimal fractions. The original-only grid entry provides the 0% control. For a fixed source row order, seed,
real training population, and allocation settings, each smaller selected set is contained in each larger set.
Proportional nested selection uses stable highest-averages class quotas and retains the common supply ceiling.

The `stacking.augmentation_allocation` section in [config.yaml.example](config.yaml.example) also supports uniform,
minority-only, inverse-frequency, square-root inverse-frequency, target-count, validation-difficulty,
synthetic-quality, and combined difficulty and quality policies. Limits on the synthetic-to-real ratio and available
candidate rows can reduce the actual budget, which is reported by class. Difficulty scores must come from real
validation observations. Fix the input scores across the ratio grid when testing nested subsets.

New augmented grids store results in a content-addressed subdirectory of the configured Stacking results
directory. Versioned generator output names can be selected by updating `stacking.data_augmentation_suffix`.
To run the same grid with RFE and GA, select both representations and set `stacking.augmentation_ratios` to
`[0.25, 0.50]`. The grid includes the original-only control.

```bash
python stacking.py --config experiment.yaml --csv source.csv --separate-files \
  --enable-augmentation --test-augmentation --augmentation-selection nested_v1 \
  --feature-sets rfe,ga --disable-automl --disable-stacking
```

For bounded validation benchmarks in Python, `utils.augmentation_baselines.evaluate_augmentation_baselines`
compares original-only training, random oversampling, and supplied generation controls at fixed class quotas.
Use `synthetic_population_control` to compare prevalidated WGAN-GP samples from different model versions
against these controls without changing the Stacking partitions.

Pass `class_weighted=True` to add inverse-frequency sample weighting on the original training rows for reference
classifiers that accept sample weights. The report identifies this arm separately and records zero augmented rows.

Optional controls use `utils.interpolation_baselines.make_smote_control` for SMOTE or SMOTENC and
`utils.generative_baselines.make_tabular_generator_control` for class-wise CTGAN or TVAE. Pass these factories'
outputs in the benchmark's `generators` mapping. Use a separate experiment environment with the optional
backends tested here, `imbalanced-learn==0.14.0` and `ctgan==0.13.0`. Interpolation requires an explicit feature
schema. Declare only interpolation-safe continuous columns and mark discretely encoded columns as categorical.
Both factories require a domain validator that returns a boolean per added training row. The benchmark requires
all arms to meet the same selected class quotas. [SMOTENC API](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html)
[CTGAN package](https://pypi.org/project/ctgan/0.13.0/).

For repeated comparisons, pass the benchmark reports to `utils.augmentation_ablation.summarize_paired_ablations`
as `AblationRun(ratio, source_unit, report)` objects. Use the same source unit for different seeds or repeated
partitions from the same source. Use distinct source units only for independently collected populations.
The summary reports deltas paired to the 0% arm and averages repeats within each source unit. Bootstrap
intervals and Holm-adjusted paired tests require at least five eligible source units.

### Automatic OOM recovery

Direct runs of all ten experiment entry points, including `stacking.py`, use the shared lightweight OOM supervisor on POSIX systems. Typed Python/PyTorch allocation failures can retry; ordinary failures and cancellation do not. Primary-process SIGKILL recovery requires a fresh Linux cgroup v2 OOM counter increase **and** a trusted kernel journal record naming the unreaped child in its post-launch time window. A shared-cgroup counter, exit code 137 or bare SIGKILL alone is insufficient. Kernel evidence requires a readable local system journal on a native Linux host with the same host PID namespace; arbitrary PID namespaces, missing source timestamps, delayed or ambiguous records and unavailable journals fail closed. An allocation failure immediately before the post-launch evidence boundary may lack attributable kill evidence. Windows runs directly because process-group supervision requires POSIX.

Stacking uses the same owner in sequential, persistent-worker and mixed modes. A coordinator allocation failure replays the same invocation without inventing a skip rule. A confirmed worker OOM retains the native exact feature-set/classifier/hyperparameter-mode/augmentation-ratio skip rule, with kernel victim evidence captured before reaping. An already reaped worker or unavailable evidence cannot authorize a skip. Both failure types consume one bounded OOM budget; reboot attempts use their separate budget. The supervisor stops owned worker groups before retrying. With boot enrollment the process tree is boot owner → shared OOM supervisor → Stacking coordinator → persistent workers; without enrollment it begins at the shared supervisor. The boot owner owns prior-boot replay, and the shared supervisor consumes native worker handoffs. Enrolled handoffs and authorized skip additions are durable in the existing registry; unenrolled handoffs use private per-attempt state without detached relaunchers.

Stacking retains validated completed combinations, cache rows and compatible saved-model evidence through its native readers. An unfinished fit can repeat; exact mid-fit resumption is not provided. Coordinator-only allocation escapes preserve the ordinary scientific code paths and artifact formats; exact AST checks cover the native fallbacks. Native cache identities do not hash the Stacking entry-point source. Immutable code, data, configuration, interpreter/dependencies and device context are checked before replay even when boot recovery is unavailable. Unsafe rerun/force settings or changed inputs block retries while preserving the original requested invocation. If every owner is killed or the host never returns, recovery is unavailable.

`execution.oom_recovery` in `config.yaml` sets the shared default: enabled, at most three restarts, 10 seconds before the first retry, doubled on each retry, capped at 300 seconds. Each script can override those fields under its own `<script>.oom_recovery` mapping. Direct-script CLI options take precedence: `--no-auto-restart-on-oom`, `--auto-restart-on-oom`, `--oom-max-restart-attempts`, `--oom-restart-delay`, `--oom-restart-backoff-factor`, and `--oom-restart-max-delay`. For example, `make rfe ARGS="--oom-max-restart-attempts 1 --oom-restart-delay 5"`; set `execution.oom_recovery.enabled: false` or pass `--no-auto-restart-on-oom` to disable automatic recovery. Stacking also accepts its existing `stacking.auto_restart_on_oom` and `stacking.oom_max_restart_attempts` settings. Its legacy enabled default overrides a disabled shared setting; a script-specific policy or explicit CLI override can disable it.

Recovery replays the same script, arguments, working directory, and configuration. It reuses only verified, matching persisted work: completed evaluations or dataset files in `main.py`, conversion and descriptor artifacts per source file, HPO trials, Extra Trees experiments, PCA components, RFE folds and models, GA generations and fitness cache entries, and WGAN paired training checkpoints or accepted generation blocks. WGAN training resumes at a saved epoch (an unfinished epoch or step can repeat); generation resumes its journaled unique blocks, while unfinished quality work can repeat. GA `--no-resume`, WGAN `--from_scratch` for training, and disabled WGAN unique-generation journaling turn off supervision for the affected mode. Existing GA cache identities remain compatible; source/configuration mismatches and incomplete artifacts are rejected rather than reused.

`[OOM RECOVERY]` JSON log records show the execution ID, evidence, process status, retry attempt, delay, and final outcome. A `recovered` event means a retry completed; `retry_exhausted` and `unrecoverable_failure` identify failed runs. Script logs and detached Make logs append across supervised attempts. When Telegram is enabled and configured, lifecycle notices use the existing outbound queue without starting another polling listener.

Useful `stacking.py` CLI controls include `--combined-files`, `--separate-files`, `--both`, `--feature-sets full,pca,rfe,ga,extra_trees`, `--enable-hyperparameters`, `--disable-hyperparameters`, `--enable-automl`, `--disable-automl`, `--enable-stacking`, `--disable-stacking`, `--experiment-runs`, `--rerun-cached-experiments`, `--skip-combination`, `--only-combination`, and `--disable-explainability`.

#### Select independent Stacking runs

With no `evaluation.experiment_run_workers` setting or only zeros, Stacking runs 1 through
`stacking.experiment_runs` sequentially without a run pool. The five YAML keys are examples.
A CLI map replaces the entire YAML map. Use each positive decimal ID once and assign exactly 0 or 1.
A 1 selects that run and keeps its original seed and result paths. As soon as any ID is active,
omitted and zero entries stay inactive, regardless of the count. No other runs start afterward.

| Add to a Stacking invocation | Eligible runs in admission order |
| --- | --- |
| `--experiment-runs 5 --experiment-run-workers 1=0` | 1 through 5 sequentially, including when YAML selects other IDs |
| `--experiment-runs 5 --experiment-run-workers 1=1,2=1,3=0,4=0,5=0` | 1 and 2 |
| `--experiment-run-workers 2=1` | 2 alone |
| `--experiment-run-workers 6=1,2=1` | 2 and 6, starting 6 if absent |
| `--experiment-run-workers 1=1,2=1,3=1,4=1,5=1` | All five, subject to admission |

Wait for the old owner to exit before launching one coordinator. Inspect `make boot-recovery-status`
and live processes first. To inspect eligible work, run the same arguments directly with
`python stacking.py` and append `--cache-recovery-only --cache-recovery-format json`.
Keep the same feature, HPO, augmentation and filter options. Quote filters containing `||` or `&`.
The diagnostic reports unresolved evidence separately and performs no training.
Clear positive selections before cached reruns, statistics-only runs or model pruning.

Combined mode prepares one population. Separate mode prepares one file at a time.
The coordinator validates results and backups per ID, shares read-only input snapshots and
orders pending experiments within each run. Verbose `[CACHE ORDER]` reports the
on-disk result separately from `[PENDING SORT]`. A reconciled pair needed a repair
even though the merged rows were in order. The coordinator skips fully cached runs and can evaluate a single
remaining run inline. Final reports still use committed results. Multiple runs use spawned
processes on Linux and macOS. Disable feature-set workers for multiple runs. A single selected
combined run can use the existing feature-set pool. Independent feature pools each require at
least one slot and cannot enforce a shared limit across runs.

#### Identify a run during execution

The coordinator owns shared staging and notification delivery. A planning message for Run 6
means its grid is being resolved. A run starts only after admission. Local lines identify
the run, and Telegram includes the experiment run alongside the execution ID. The first RFE
artifact row is a selector choice independent of the experiment run. Training stages count
units in the current fit. Pending duration estimates the work remaining in serial order.

In htop toggle between command line and short thread names. With setproctitle, the full
command keeps the requested process name and appends a role such as `[Coordinator]`,
`[Run 6] [Evaluator]`, `[Run 6] [Inline]` or `[Run 6] [Feature GA] [Worker 1]`.
An inline run temporarily uses the coordinator PID. Linux short names such as
`DDOS-R6-EVAL` have a 15-byte limit. Native library threads can retain their own names.
Inspect `ps -eLo pid,ppid,tid,nlwp,comm,args -ww` and group threads by process.
Use the recovery registry and process start identity for ownership decisions.

The console and detached log show one line per lifecycle event, for example
`[RUN 2][WAITING]` or `[RUN 1][PREDICTION]`. For machine consumers, the
`execute_runs(on_event=...)` callback receives schema 2 dictionaries with scope,
role, phase and attempt. For a fit or durable commit, join the serialized cache identity with the
dataset and run ID. Run zero is shared. Counts of verified commits are distinct from
recovered rows. A projected worker count describes a candidate, while active workers
and admitted reservations describe the scheduler's state at the decision.

#### Check resource capacity before selecting runs

Start with `--n-jobs 1 --feature-extraction-n-jobs 1`. The number of selected IDs sets the
maximum concurrency. For example, `--experiment-run-workers 2=1,6=1` can run 2 and 6 together or run 2
then 6 inline. It never fills gaps. Use a single coordinator for the output directory.

Run the same scientific arguments with `--cache-recovery-only --cache-recovery-format json`
before a large job. The existing `runs`, `details` and `totals` describe recovery. The additional
`resources` object (schema 1) gives selected IDs, assumptions, a provisional schedule and
representative light, median and heavy demands by modeled memory. CSV appends resource columns
to the original rows. Summary shows the limiting phase and compact estimates. Inspect
`planned_recovered` separately from historical variants, incompatible entries and unresolved
evidence. Missing population or class evidence can leave capacity unknown.

For compact output use `--cache-recovery-only --cache-recovery-format summary`.
It shows the first planned group, the first modeled solo candidate, counts and independent
RAM, disk and accelerator maxima. Changing from `summary` to `json` or `csv` keeps the
scientific selection. Save the JSON as `plan.json` and inspect individual limits with

```bash
jq '.resources | {selected_run_ids, forecast_counts, observations}' plan.json
jq -r '.resources.runs[].experiments[] | select(.solo=="constrained" or .solo=="unknown") |
  [.dataset,.execution_mode,.run,.global_id,.feature_set,.classifier,.augmentation_ratio,
   .hyperparameters_enabled,.solo,.limiting_phase,.solo_reason] | @tsv' plan.json
```

Within `resources`, `forecast_schema: 2` adds `runs[].experiments` for non-recovered
identities and `observations` keyed by each run's `observation_id`. Each experiment carries
its zero-based run-local detail index, canonical ID, seed, schedule position, resume key,
dimensions, phase breakdown and CPU, device, RAM and disk requirements. CSV appends
`forecast_*` fields to the same rows, with observation details only on their first use.
Historical variants and recovered hits do not receive pending forecasts.

`feasible` means the modeled phases fit this observation. `conditional` needs additional
evidence such as candidate supply. `constrained` identifies an isolated capacity refusal
and `unknown` marks insufficient evidence. `excluded` records a cached-rerun restriction.
The four pair checks compare preparation and fit to one identified peer in another run.
`staggered` permits some combinations and `queued` means none fit. The separate legacy
representatives describe example peaks. Actual scheduling uses fresh grants.
The projection assumes a dense source gather until the staged layout is known and cannot
measure the actual candidate pool or its metadata from the original row count.

This inspection reads saved results, feature and HPO tables and, when needed, a CSV header.
It does not load training matrices, start evaluators or reserve future capacity. The examples
assume float64, recorded attack labels and requested quotas. Actual availability, class counts,
eligible synthetic rows, dtypes, accelerator capacity and the pending order can change. To exclude
the original-only experiments, prepend `0||` to the quoted skip expression. A process name
containing `AugOnly` has no effect on selection.

During execution, use the structured event fields for the execution ID, run ID, PID and dataset.
Run 0 identifies preparation or cleanup. An early disk check covers mandatory snapshots.
The owner validates cache evidence before loading a needed synthetic pool. A fully recovered run
requires no evaluation grant. Each pending group needs permission to prepare its split and
transformations. The next check uses observed train and test counts before classifier-specific
copies, sequence construction or fitting. A `reserved` record alone proves no training.
Look for `phase_granted`, `fit`, `committed` and finally `finalized`.

| Resource | How to read the decision |
| --- | --- |
| RAM | Bytes are exact accounting units. Divide by 1,073,741,824 for GiB. Host headroom is available memory less the watcher reserve on total RAM. Each visible finite Linux cgroup v2 high or max limit also bounds headroom at its threshold less current use. Swap and reclaimable cache provide no extra credit. |
| Shared inputs | `shared_bytes` measures files on disk. Preparation reserves the full original working set once, even for reduced features. Different lanes can touch disjoint candidate pages, so their candidate allowances add up. A fit retains its own arrays. |
| Private work | Fresh headroom must cover active and proposed peaks. Only observed startup memory can offset a spawned runtime. Missing observations, later growth and inline execution earn no credit. |
| Storage | Same-device scratch and output share a budget. The planner reserves 10% of available space, deducts attributable live split and ratio blocks from future writes, and checks available inodes including missing directories. |
| CPU and accelerator | Affinity, visible CPU quotas and nested jobs constrain overlap. Accelerators, Gradient Boosting and ensembles retain exclusive fit locks. Unknown device capacity cannot authorize a device fit. |

After an initial pair refusal, `staggered` means one evaluator can start safely.
The coordinator rechecks the queue on phase changes, durable commits, worker exit and
at two-second intervals. A fit can free enough capacity for another preparation. A
worker limit or insufficient room for a spawned runtime can still require inline work.
Elapsed-time ordering ranks pending classifiers within each feature, hyperparameter
and ratio group. Groups retain first-seen order for preparation reuse, with the ensemble
last inside its group. The fastest estimate across groups need not be first.

When memory blocks a concurrent run, the elapsed-time scheduler can try a smaller
assignment for the first pending identity, then inspect up to eight later slots in
that run. This requires reusable combined preprocessing. Only independent CPU models
on fixed features qualify. The search stops at PCA, LSTM or an ensemble group.
The coordinator checks preparation and fit before dispatch and checks each allocation
again in the worker. A single original-only assignment can leave the synthetic pool
closed. After one such assignment, the coordinator reconciles durable results and
returns to the original queue. The canonical CSV order stays unchanged.

For large file-backed float32 and float64 splits, scaling fits up to eight columns
at a time using all training rows in order. The assembled scaler still transforms
the full matrix. GA and Extra Trees can release full mappings before spilling their
independent selected arrays. The planner counts compact synthetic labels and
provenance from the staged files when their representation is known.

With one evaluation job, multiclass Gradient Boosting can still use up to four
class workers. KNN can request native threads, and neural models can start loaders.
These claims estimate potential CPU use. Check `quota_cpus`, `required_cpus` and
`oversubscribed` for isolated work. The scheduler preserves estimator settings.
An ensemble claims the available CPU pool during fitting.

Linux checks advertised user and group quotas including soft limits. An unverifiable
advertised quota, including a project quota, blocks new writes. With `statvfs_only`,
verify site limits separately. Unplanned files and changing quotas can still cause
write failures. The forest archive bound assumes uncompressed binary trees and
atomic publication. Small compressed archives cannot predict worst-case disk usage.

A completed fit can still have a long prediction ahead. Training, prediction and
admission waits share `evaluation.training_progress_interval_minutes` (default 15).
Override it with a positive finite value such as `--training-progress-interval-minutes 2.5`.
Phase changes appear immediately. During a blocking prediction the heartbeat reports
elapsed time and marks row progress unavailable. It sends no Telegram notification.
Only `committed` confirms a verified cache write. For dense float64 brute-force KNN,
the coordinator counts the training matrix once when the fitted array shares its
buffer, both inputs are C-contiguous and explainability is disabled. Prediction
workspace and persistence remain reserved. This does not guarantee overlap.

When reservations conflict, look for `waiting` or `fallback`. The coordinator checks
queued work on phase changes, worker exit and a two-second deadline. After a memory
refusal, a worker unwinds and exits. If its preparation and denied phase now fit
alongside a peer, the coordinator can retry it once after checking the cache.
Otherwise it retries in isolation. In a selected run, the first isolated
refusal triggers `resource_retry`, durable cache reconciliation and a fresh check. A
narrower assignment can release the candidate pool or sequence metadata needed only by
later groups. A second isolated refusal (`isolation_denied`) leaves the affected fit or
preparation group pending while other work continues in its established order. A failed
probe, missing committed evidence, invalid input, cancellation or actual allocation error
still follows the error or recovery path. Existing all-zero sequential behavior is unchanged.

For an interrupted cold PCA group, a small run-local scratch record preserves NumPy state
and exact projection fingerprints. A retry repeats the original fitting path and checks
the resulting arrays. A later invocation uses normal fitted-transformer cache semantics.
Keep scratch on a filesystem supporting hard links for atomic marker publication.

Check the final `resource_deferred` and `unsupported` events for each unresolved identity,
reason, attempt and phase demand. `runnable_finished` means only the runnable subset drained.
An `incomplete` run retains its verified cache rows and skips complete-run exports.
A best-effort dashboard plan marks unresolved records `resource_pending` so historical
observations cannot complete them. Check `dashboard_plan_published` before relying on that
view. The captured log remains the operational record. A `partial` execution exits with
status **3** after feasible work drains. This status alone triggers no OOM restart.
After owner release and a capacity or evidence change, rerun with identical scientific
arguments. There is no persistent exclusion list. Uncommitted work can repeat.

Native libraries,
object sizes, unbounded trees and external pressure can exceed estimates. Measure a representative
run and inspect the watcher and cgroup events before relying on overlap.

For native numeric frames, the splitter gathers the original stratified indices in
column chunks. A combined split cache can write float32 and float64 partitions directly
to its own files above `spill_min_array_nbytes`. Each later group opens private
copy-on-write views. The planner counts the full destination and scaler workspace even
for mapped arrays. Extension dtypes and uncertain layouts retain the materialization
allowance. Full-width scaling preserves the fitted scaler, recovery evidence and PCA
inputs even when only a subset of features is pending.

The disk candidate pool can dictionary-encode repeated string labels once for all
evaluators. Mixed or missing labels keep their original representation. Row positions
are retained across groups when a sequence consumer needs them. The selection, order
and fitted transformations always belong to the individual run.

LSTM fitting and HPO use the original partition rows plus ordered source positions,
valid window starts and final-timestep labels. Only each requested batch expands across
timesteps. Group sorting and validation still need memory proportional to row count.
The estimator reserves both partitions, grouping, mixed-label scanning, recurrent state
and transfer buffers. The ordinary array-returning utility writes large numeric outputs
to temporary storage in chunks, including shuffled-history ablations. Its small and
object-dtype outputs stay in memory. Indexed training views borrow their inputs and
cannot be detached into background explainability jobs.

Large compatible sequential augmented Random Forest fits can store completed trees in a self-contained ZIP64 artifact while retaining the existing `.joblib` filename. These artifacts are intentionally not direct `joblib.load` files; production consumers must use `utils.stacking.disk_forest.load_classifier_bundle`, which also remains compatible with legacy joblib bundles. Set `stacking.memory_management.disk_forest_min_train_nbytes` to a negative value to disable this storage mode.

### Interpreting Stacking memory

Progress and its Telegram ETA use one sample from the fitting process per emitted row.
`Worker RAM` retains its legacy RSS meaning. `Process RSS` shows it in greater detail.
Worker CPU uses one logical CPU as 100% and can exceed 100%. System CPU covers the host.
`System RAM`, host used and classifier training RAM percentages use host pressure.
Host used means total minus available. The OS may count cached pages as available while
the same pages remain resident in a process. Machine fields use bytes and displays use
GiB (1,073,741,824 bytes). Measurements are sequential, timestamped in UTC and can
change between reads. Progress marks a snapshot older than 30 seconds as stale.

| Reading | Interpretation |
| --- | --- |
| RSS | All resident mappings, including clean files, repeated views and pages shared with other processes. Summing RSS can count the same page repeatedly. |
| PSS and File PSS | Resident mappings apportioned among users of each page, including processes outside this execution. File PSS counts the file portion. Proportional anonymous and shared-memory fields are separate. |
| USS | Linux private clean plus private dirty. A clean read-only file mapped by one process can be privately accounted. A second reader can change the split. Private/shared accounting does not follow the mapping flags alone. macOS uses psutil USS when supported. |
| Anonymous | Linux rollup `Anonymous`. A private copy-on-write fault can increase this value. It cannot establish live allocations attributable to one estimator. |
| Linux detail | `smaps_rollup` supplies anonymous/file/shmem PSS, clean/dirty private/shared pages, swap and huge-page counters. Approximate `status` fields such as `RssFile` stay separate. Never add overlapping fields. `rss_source` identifies a fallback to `status`. Unsupported or inaccessible metrics remain null or unavailable. |
| Pressure | Visible cgroup v2 levels can include other work and charged file cache. Compare current usage to each high/max limit. Dirty or writeback pages, shmem and historical peaks must not be added to current usage. No extra capacity is assumed from cache, swap or RSS minus SHR. |

For example, an operator reported 68.154 GiB RSS, 68.148 PSS and 68.146 USS alongside
25.260 GiB anonymous and 42.888 GiB File PSS. These are rounded process observations.
The subsequent 131,226,100 KiB total and 100,616,400 KiB available imply 83.441 GiB
host-only headroom at a 90% threshold, before checking cgroups and outstanding commitments.
Neither sample determines the next fit's peak or whether another evaluator fits.

At preparation and fit decisions, inspect these `resources` fields in the event callback.

- `memory.processes` lists the coordinator and owned run evaluators. Inline execution lists
  its host process once for the current run. `memory.aggregate` deduplicates leaders by TGID
  and creation time. It excludes other descendants. An incomplete PSS sum is unavailable.
- `evidence` describes the headroom probe. Compare `available_memory_bytes` with
  `required_memory_bytes`, including modeled private commitments still unconsumed and
  a resident allowance. Linux bounds private dirty anonymous bytes from below
  with `max(0, Anonymous + Private_Dirty - Rss)` from a single rollup. macOS uses USS.
  The smaller of the two readings bracketing admission is capped by the first verified
  reading and the runtime allowance. Neither reading identifies live estimator arrays.
  `credited_private_bytes` records the amount actually applied. Progress samples never grant capacity.
- With the watcher enabled, `memory_samples.jsonl` retains target and legacy child fields.
  `target_memory` details the target. When tree capture is on, `tree_memory` also includes
  auxiliary descendants of unknown role. Child detail lives in `process_tree.jsonl`.
  Never add those totals to the scheduler aggregate or to cgroup charges.

For a read-only Linux check, choose a current process from a trusted phase record.
Use its exact `tgid` and `started` values, keeping all digits. `ID` may also be a thread of
that same process. Supply the configured pressure threshold (default 90).

```bash
python -B -m utils.stacking.memory_telemetry "$ID" --tgid "$TGID" --started "$STARTED" --threshold-percent 90
```

The command resolves the leader, checks the caller's UID and the expected creation time,
then reports process and cgroup measurements and `free -h` when available. Add `--json`
for exact fields. Recheck the phase record if the process exits or its identity changes.
Use [Linux procfs documentation](https://docs.kernel.org/filesystems/proc.html) for kernel accounting details.

### Automatic recovery after Linux reboot

On supported Linux hosts, **effective OOM restart automatically requests boot recovery**. A normal
`python script.py` launch provisions or verifies a user-owned backend and durably enrolls the logical run
before computational work. No additional recovery flag, installation command or interactive prompt is required.
`python -m script` and the existing Make targets use the same entry-point hooks. Help/version, imports,
worker subprocesses, dry runs, dashboards and Stacking maintenance commands do not install or enroll anything.
Experiments started before enrollment are not adopted retrospectively.

OOM policy uses the existing shared resolver: CLI overrides script settings, which override shared settings and
framework defaults; Stacking's legacy OOM controls remain recognized. Its native default
`stacking.auto_restart_on_oom: true` also applies when that legacy key is absent, so a shared
`execution.oom_recovery.enabled: false` alone does not disable Stacking. Use
`stacking.oom_recovery.enabled: false`, `stacking.auto_restart_on_oom: false` or
`--no-auto-restart-on-oom` to disable it explicitly. Early boot enrollment and native recovery resolve this
same effective policy. Enrollment follows the requested effective
policy even where native OOM handling cannot catch a particular failure. In particular, sequential Stacking is
eligible with shared coordinator OOM supervision. Standalone boot recovery leaves OOM restart disabled.

| Effective OOM restart | `--boot-recovery` / configured policy | Boot behavior | OOM behavior |
| --- | --- | --- | --- |
| Enabled by default, configuration or CLI | Unspecified / `auto` | Automatically provision and enroll | Enabled |
| Enabled | `enabled` | Same backend and logical run | Enabled |
| Enabled | `disabled` | Reject the conflicting settings before launch | Launch rejected |
| Disabled | Unspecified / `auto` | No enrollment or provisioning solely for this run | Disabled |
| Disabled | `enabled` | Automatically provision and enroll this standalone run | Disabled |
| Disabled | `disabled` | No enrollment | Disabled |

An existing configuration without the new namespace follows this matrix. Optional operational settings are:

```yaml
execution:
  boot_recovery:
    policy: auto
    backend: auto
    max_attempts: 3
    readiness_attempts: 12
    retry_seconds: 30
    max_concurrent: 1
```

A script's `<script>.boot_recovery` mapping overrides shared values; `--boot-recovery auto|enabled|disabled`
overrides the policy. Extra Trees uses the `extra_trees` configuration section. Positive integer limits are
bounded to 1–100; the retry interval is 1–3600 seconds. Boot launch attempts and readiness failures are persisted
separately from the native OOM attempt budget. Ordinary configuration/scientific failures are terminal, and
blocked or exhausted jobs require deliberate remediation and a selected retry. Manager restarts and subsequent
boots do not reset these budgets.

`auto` prefers a usable `systemd --user` manager with verified lingering. Installation may attempt
`loginctl --no-ask-password enable-linger` for the current account, without sudo; lingering allows that account's
user manager to run without a login and can keep its other enabled user services active after logout.
If this backend is unavailable, verified user cron is the fallback. Only one backend is managed per
host/account/checkout scope. Systemd installs an enabled `ddos-recovery-*.service` under the user's systemd
configuration directory, attached to `default.target`. Cron installs a uniquely marked personal `@reboot` entry
and preserves unrelated entries. Installation enables future boot dispatch; it does not start registered work.
Both backends invoke a private, host-guarded bootstrap with absolute interpreter and checkout paths and a minimal
environment. Neither depends on an SSH session, shell profile, graphical login or external monitoring computer.

Backend setup is idempotent and serialized. An intentional maintenance pause or uninstall persists across
ordinary launches and boots; automatic setup never clears it. OOM-disabled launches also leave previously
installed protection and other enrolled runs alone. A denied lingering request, unusable user manager, forbidden
crontab, unsupported platform or unsafe context produces a prominent `[BOOT RECOVERY]` diagnostic. Requested
protection, installed/enabled integration and actual operational status are separate values. A safe original
experiment can continue with a truthful blocked status; conflicting artifact ownership fails closed.
On macOS and Windows, boot provisioning is unavailable and normal experiment/OOM behavior remains applicable.

Recovery state is private: owned directories use mode 0700 and records/logs use 0600. The default scope is
`${XDG_STATE_HOME:-$HOME/.local/state}/ddos-detector/<machine-identity>/<installation-scope>`.
Supported storage must provide local persistent filesystem locking, atomic rename and fsync; network/shared
state storage and volatile filesystems are rejected. Output ownership is also checked against supported local
persistent storage. Host/account guards prevent a shared home from dispatching another host's jobs, and checkout
identity prevents recovery from an unintended clone. A binding in the account's canonical home under
`.config/ddos-detector/hosts` prevents changing `HOME`, `XDG_STATE_HOME` or `--state` from hiding unfinished
ownership records. Restore the original state location after a mismatch; automatic state-root migration is not
supported. Keep the registry and history when repairing infrastructure.

The state machine is `registered → running`, followed by `completed`, `failed`, `cancelled` or `interrupted`.
A verified later kernel boot can move eligible acknowledged work through `deferred → starting → running`;
failed compatibility checks yield `blocked`, and depleted boot attempts yield `exhausted`. A record without an
acknowledged start is never assumed to have been running at shutdown. Per-run locks, inherited ownership
handshakes and output claims prevent duplicate live writers across normal launches, controllers and OOM handoffs.
Each child registers its PID, kernel start identity, process group and boot before scientific imports. Closing an
owner rejects late handshakes and cleans verified descendant groups even if the OOM supervisor was killed.
Unverifiable survivors retain an output/admission barrier; a read-only liveness check releases that barrier only
after the groups are gone, without reviving a terminal run or signalling a reused PID.
Records are atomically replaced and fsynced. A completed native unit is reused only with validated native
completion evidence; a crash between final artifact publication and registry completion may replay the outer
entry point and validate/reuse those units rather than infer success from an output directory.

The controller admits one recovered workload by default, with deterministic registry ordering and continued
admission of deferred work while its daemon remains available. `max_concurrent` raises the controller's admission
capacity; pending/live recovered runs use the most restrictive enrolled limit. Surviving inherited claims still
occupy slots after a controller restart. Scientific arguments and native worker configuration are preserved. Overlapping
output claims are rejected regardless of this capacity. Readiness checks cover the original working directory,
interpreter, input storage and enrolled CUDA runtime/device identities. Missing resources defer within bounded
limits; changing devices, falling back from CUDA to CPU or changing scientific inputs is forbidden.

Exact argv, working directory, interpreter, source/configuration digests, installed dependency versions and
scientific input manifests are checked before replay. Directory manifests detect newly discovered source files;
selector/HPO metadata and lookup candidates are included where applicable. The original configuration is not
silently replaced by a newly edited YAML file: an edit blocks replay. No automatic checkout, dependency upgrade,
artifact migration or relaxed deserialization occurs. The registry stores allowlisted nonsecret environment
values and hashes private `.env` providers, without copying credentials. Transient Telegram credentials are not
persisted; optional recovery notifications rely on existing private providers and never gate local training.
Manual changes inside site-packages without a version change are outside the installed-version comparison.

Recovery granularity remains native; it cannot continue an arbitrary machine instruction:

| Entry point / Make target | Reused progress after compatible replay | Unfinished work |
| --- | --- | --- |
| `stacking.py` / `stacking`, `stacking-full` | Validated model/feature/hyperparameter/data-source/ratio/run cache units, in sequential and persistent-worker modes | Rerun an unfinished estimator/unit; preserve existing OOM skip handoffs |
| `main.py` / `main` | Completed model metric/report bundles | Rerun an unfinished model and regenerate deterministic summaries |
| `wgangp.py` / `wgangp` | Paired saved training checkpoints, optimizer/scaler/RNG state; journaled accepted generation blocks | Repeat an unfinished epoch or uncommitted quality work |
| `genetic_algorithm.py` / `genetic_algorithm` | Saved generations/runs, fitness cache and Python/NumPy RNG state | Repeat work after the last durable generation |
| `hyperparameters_optimization.py` / `hyperparameters_optimization` | Validated trials/folds and result upserts | Rerun an unfinished fold/trial |
| `dataset_converter.py` / `dataset_converter` | Validated prepared input and completed atomic format outputs | Repeat an unfinished conversion; in-place conversion is blocked |
| `dataset_descriptor.py` / `dataset_descriptor` | Validated complete report/image bundles | Repeat an unfinished report |
| `extratrees.py` / `extratrees` | Validated completed selection CSV | Repeat an unfinished selection |
| `pca.py` / `pca` | Completed component checkpoints and fitted estimator objects | Repeat an unfinished component; enrolled ownership/tags remain stable across boots |
| `rfe.py` / `rfe` | Completed fold records and verified fitted model bundle | Repeat an unfinished fold; enrolled ownership/tags remain stable across boots |

Replay is blocked for destructive or nonresumable settings such as GA `--no-resume`, WGAN `--from_scratch`,
forced generation or disabled generation journaling, in-place conversion and Stacking cached-rerun allocation.
Explicit CLI settings are retained and rejected as unsafe rather than silently removed. Source hashes and native
serialization identities remain strict; pre-enrollment interrupted PCA/RFE supervisor namespaces are not migrated.
A native checkpoint with missing/incompatible integrity evidence is not certified as reusable progress.

GA admits one coordinator per output directory through the fixed `ga_progress/ga-sweep.lock`.
With a custom progress state directory it also locks that directory's `ga-sweep.lock`, in that order.
On Linux, the pinned `filelock` uses a kernel `flock`; an unlocked lock file may remain after a stop and is reused.
A competing coordinator is refused with exit code 75 before GA preparation and scientific start notices.
An unavailable lock or filesystem returns 78; inspect permissions and storage before retrying.
Managed recovery treats exits 75 and 78 as admission refusals without spending OOM or boot retry attempts.
The detached Make target only confirms that its outer process started; inspect its log and recovery status for admission.
Do not remove or replace the lock file. For a managed run, inspect `make boot-recovery-status`, select its exact
`run_id`, then use `make boot-recovery-cancel ARGS="--run-id RUN_ID --terminate"` if that run should stop.
Wait until status shows the owner and its descendants released before relaunching with the same scientific options.
For an unmanaged holder, inspect the exact lock with `stat`, `findmnt -T`, `lslocks`, `lsof --` or `fuser -v --`
where available, and correlate its PID, parent, group, session and start time with `ps` before taking action.
Missing process output alone does not prove release, and cross-host lock behavior depends on the filesystem.

For a confirmed dead owner, use `make boot-recovery-cancel ARGS="--run-id RUN_ID"` followed
by `make boot-recovery-status`. Management persists cancellation before checking permission
to signal. A request with `--terminate` can therefore return 2 with the cancellation recorded
when process identity cannot be proved. No signal is sent in that case. If boot recovery
reports unauthenticated Python sources, inspect `git ls-files --others --exclude-standard -- '*.py'`
in that checkout. Review ownership and provenance before changing any files. This warning
is independent of run capacity.

`SIGINT`/Ctrl-C records cancellation; use the management cancellation command for durable exclusion.
An ambiguous `SIGTERM` (including exit 143), owner disappearance or controller stop preserves interruption and
requires a later boot for replay. An observed child `SIGKILL` without a native OOM handoff is a failed run; a missing
owner alone remains ambiguous. This protects orderly shutdown from being misclassified as deliberate cancellation, while a service
restart in the same boot does not restart dead work automatically. External process kills cannot always reveal
operator intent. Cancelling through management persists intent before any optional verified signal. Pausing or
uninstalling recovery does not terminate an already running experiment.

#### Recovery management

Stop managed Linux experiments in this checkout for the current user by exact repository-relative script path.

```bash
make stop-experiments ARGS="stacking.py"
make stop-experiments ARGS="stacking.py main.py"
```

At least one filename is required. Missing, empty, whitespace-only or invalid input fails before any cancellation.
Selective termination never implicitly stops all runs. It cancels matching unfinished registrations, prevents
automatic restart and checks that output claims have cleared. Other runs, artifacts, logs and history are preserved.
A failure means you should inspect the reported conflict or remaining owner before relaunching.

To stop every managed experiment for this user and checkout, including stale registrations, run

```bash
make stop-all-experiments
```

This dedicated command rejects nonempty arguments, including filenames. It preserves experimental artifacts
and recovery history, prevents automatic restart and leaves other users and checkouts alone.

These Make targets call the same tested CLI, forward `ARGS`, propagate failures and do not install dependencies
or start training as a side effect of diagnostics:

```bash
make boot-recovery-status
make boot-recovery-logs
make boot-recovery-test
make boot-recovery-install                         # Optional proactive setup; normal eligible launch does this
make boot-recovery-disable                         # Persist maintenance pause; keep history and active work
make boot-recovery-enable                          # Explicitly clear maintenance and verify/setup backend
make boot-recovery-uninstall                       # Remove only managed integration; persist administrative opt-out
make boot-recovery-resume ARGS="--dry-run"          # Inspect registered state; no workload starts
make boot-recovery-resume ARGS="--run-id RUN_ID"    # Guarded eligible recovery after a verified later boot
make boot-recovery-resume ARGS="--run-id RUN_ID --retry"  # Reset selected retry budgets after remediation
make boot-recovery-cancel ARGS="--run-id RUN_ID"    # Durable exclusion; leave current process running
make boot-recovery-cancel ARGS="--run-id RUN_ID --terminate"  # Also request verified owned-process cancellation
```

Replace `RUN_ID` with the registered 32-character hexadecimal ID shown by status. A cancelled, completed or failed
run cannot be resurrected with enable/resume/retry. `--retry` is restricted to a selected blocked, exhausted or
deferred run, cannot accompany `--dry-run`, and still enforces boot, ownership and compatibility checks.
`--backend systemd|cron|auto` is available on install/enable; switching an existing integration requires deliberate
uninstall followed by enable with the selected backend. Uninstall preserves history, unrelated units/crontab
entries and lingering itself. Cron has no atomic compare-and-swap interface: concurrent edits are checked by
rereading, but a final replacement race remains an operating-system interface limitation.

The direct equivalents are `python -m utils.boot_recovery ACTION` with the same options; use the exact experiment
interpreter, or `make PYTHON="/absolute/path/to/python" boot-recovery-status`. Status is JSON and reports original
OOM/boot policy, maintenance, backend, kernel boot identity and per-run states/reasons/attempt history.
`boot_execution_proven: false` / `boot_proven: false` deliberately remain false until an independent actual boot
exercise establishes the deployment: a configured unit, mocked boot ID, active cron daemon or successful registry
diagnostic does not prove unattended boot execution. The CLI does not automatically certify such external proof.
Recovery logs rotate in private state storage; `boot-recovery-logs` reads their bounded tails. Systemd also records
service output in the user journal. Use `systemctl --user list-unit-files 'ddos-recovery-*.service'` to identify the
owned unit and `journalctl --user -u UNIT_NAME` for its journal, checking the matching installation first.

#### Explicit Telegram recovery events

Recovery uses the existing bot credentials (`TELEGRAM_API_KEY` and `CHAT_ID`, from the environment or the
existing `.env` provider) and `telegram.enabled` setting. No second bot or inbound listener is introduced.
An environment-only provider is supported. Enrolled runs retain their original notification-enabled setting;
already queued messages are retained. Credentials are not copied into boot records or the outbound queue;
a rebooted process still needs its existing provider to be available.

| Heading | Meaning |
| --- | --- |
| `[NORMAL START]` | A manually initiated trusted script has entered its bootstrap |
| `[OOM DETECTED]` | Typed allocation failure or attributable kernel OOM victim evidence confirmed an interruption |
| `[OOM RESTART SCHEDULED]` | A bounded automatic retry was scheduled; no successful relaunch is claimed |
| `[OOM RESTARTED]` | The relaunched trusted Python script acknowledged entry |
| `[SERVER RESTART DETECTED]` | An acknowledged unfinished run belongs to an earlier kernel boot |
| `[BOOT RECOVERY STARTED]` | The trusted entry point actually started after reboot |
| `[BOOT RECOVERY RESUMED]` | Native checkpoint/cache validation and consumption succeeded |
| `[RECOVERY COMPLETED]` | A recovered execution completed successfully |
| `[RECOVERY DEFERRED]` | Recovery awaits readiness or an admission slot |
| `[RECOVERY FAILED]` | A recovery launch or execution failed |
| `[RECOVERY BLOCKED]` | Safety, compatibility, maintenance or backend capability prevents protection/recovery |
| `[RECOVERY EXHAUSTED]` | The applicable persistent retry budget is exhausted |

Messages begin with the heading and include available hostname/local interface IP, OS, script, stable logical
execution ID, timezone-bearing timestamp, reason, the applicable independent boot/OOM attempt budget, previous
and current process IDs, selected configuration/dataset summary and validated progress. Supported CLI selectors
override reported YAML defaults. A configured multi-dataset summary is labeled as configured rather than an
active-file claim. The display ID is preserved through supervisors, detached Stacking retries and reboots;
it is separate from the boot registry's internal run ID. Existing Stacking execution-targeted controls retain
their normalized ID convention.

Starting a process does not prove native progress recovery. The first accepted native reuse emits the resumed
notice, while later completion can include the validated checkpoint/cache summary. An unfinished native unit
may still repeat at the granularity documented above. Boot-ID change does not establish a power outage or its
cause. Downtime is omitted unless an explicitly verified interruption timestamp is available; elapsed time
since the experiment originally started is not reported as downtime. Historical notification retries retain
their original boot identity and event timestamps.

The existing outbound queue now lives beneath
`${XDG_STATE_HOME:-$HOME/.local/state}/ddos-detector/telegram/<host-account-scope>/`, with private directories
and files. Local queue mutations are synchronized and atomic; network calls, timeouts, rate limiting and
retry sleeps run in the same detached outbound drainer, outside scientific processes and producer locks.
A process-safe inherited lease serializes worker startup and idle exit. Per-execution streams preserve causal
notification order while unrelated experiments remain deliverable. Full Telegram retry deadlines survive
worker restart. Owned valid legacy temporary queues are imported without discarding unrelated files.

Lifecycle events have durable deduplication receipts. Queue failure does not acknowledge an event; native
progress evidence and boot-controller reconciliation permit later retry. The controller also wakes existing
pending notifications after boot, including completed-run messages. Delivery is **at least once**: a crash
after Telegram accepts a message but before local acknowledgement can produce a duplicate. No exactly-once
claim is made. Delivered receipts and permanent rejection records are retained; corruption fails visibly
without overwriting the original queue. Changing credentials or state roots does not automatically merge
another queue. Queue guarantees require persistent storage with working POSIX locks and synchronization.

Telegram being offline never triggers scientific retries or changes results. Missing providers, unavailable
queue storage and worker startup failures produce local diagnostics while preserving scientific execution.
Undelivered messages remain queued when storage accepted them; provider/storage repair may be needed before
delivery can resume. A host crash before an event was durably created cannot be reported retroactively from
absence of a PID alone. No live Telegram messages are sent by regression tests.

Real reboot/power-loss/unattended-boot and disposable-VM tests, the unavailable development continuation watcher,
and CUDA hardware validation remain deferred under the approved acceptance criteria; they were not passed.

#### Server setup and verification

The previously checked accounts on `delta` (`brenofarias`) and `ai-core-04` (`a2300516`) had lingering enabled and
an active cron daemon. Those observations are historical capability checks, not deployment or reboot evidence.
No production server was changed or rebooted during local implementation. Revalidate each account independently.
After safely updating an idle checkout, activate that server's existing experiment environment and open its actual
repository directory; do not guess another server's path or interpreter.

On **delta**, in the existing checkout under the `brenofarias` account:

```bash
test "$(id -un)" = brenofarias
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
experiment_python="$(python3 -c 'import sys; print(sys.executable)')"
printf 'Repository: %s\nInterpreter: %s\n' "$repo_root" "$experiment_python"
"$experiment_python" --version
loginctl show-user "$(id -u)" --property=Linger
systemctl --user show-environment >/dev/null
systemctl is-active cron
"$experiment_python" -m utils.boot_recovery status
"$experiment_python" stacking.py --auto-restart-on-oom
```

On **ai-core-04**, in that account's existing checkout and activated experiment environment:

```bash
test "$(id -un)" = a2300516
repo_root="$(git rev-parse --show-toplevel)"
cd "$repo_root"
experiment_python="$(python3 -c 'import sys; print(sys.executable)')"
printf 'Repository: %s\nInterpreter: %s\n' "$repo_root" "$experiment_python"
"$experiment_python" --version
loginctl show-user "$(id -u)" --property=Linger
systemctl --user show-environment >/dev/null
systemctl is-active cron
"$experiment_python" -m utils.boot_recovery status
"$experiment_python" stacking.py --auto-restart-on-oom
```

The final line is the ordinary experiment launch, with automatic enrollment; append that run's normal scientific
arguments unchanged. If a systemd capability check fails, inspect the selected fallback rather than assuming a
login-only service protects the workload. On either server, optional proactive setup and later inspection are:

```bash
"$experiment_python" -m utils.boot_recovery install --backend auto
"$experiment_python" -m utils.boot_recovery status
"$experiment_python" -m utils.boot_recovery logs
"$experiment_python" -m utils.boot_recovery resume --dry-run
# Deliberate administrative actions, only when desired:
"$experiment_python" -m utils.boot_recovery disable
"$experiment_python" -m utils.boot_recovery enable
"$experiment_python" -m utils.boot_recovery uninstall
```

These commands require neither sudo nor deployment to `/etc/systemd/system`. If account policy denies both
no-login backends, the status must remain blocked until the hosting administrator permits an appropriate backend.
Home/data mounts, executable environments and required GPUs must be available at boot. Software recovery begins
only after Linux starts; automatic hardware power-on after an outage is a BIOS/UEFI, hypervisor or infrastructure
responsibility. Encrypted/unmounted homes, failed disks and unavailable devices can prevent recovery.

#### Disposable proof of unattended boot

`make boot-recovery-test` uses temporary isolated registry state and reports `boot_execution_proven: false`; it
never reboots the host, provisions a backend or runs a real experiment. Local tests with injected Linux
capabilities, controlled boot IDs and bounded subprocesses exercise policy, ownership and crash transitions.
They are not a genuine Linux reboot or a no-login systemd deployment test; actual boot behavior remains unverified
until the following deployment exercise succeeds in a disposable Linux VM.

1. Use an isolated VM with a normal non-root account, a disposable checkout/environment and synthetic data only.
   Record `/proc/sys/kernel/random/boot_id`, `id -u`, the checkout SHA and the selected interpreter. Install/verify
   the backend with that account and check lingering or the managed personal crontab. Keep VM console/hypervisor
   access available independently of the experiment's login session.
2. Start a bounded synthetic experiment through one of the normal entry points. Verify its registry record has
   `started: true`, the expected output ownership and ready protection. Save the run ID and its native checkpoint
   evidence. A run that completed before the interruption is not a valid interrupted-work test.
3. While that acknowledged dummy workload is running, use the VM's console/hypervisor to perform a controlled
   reboot or simulated power loss. Never perform this experiment on either production research server.
4. Allow the VM to boot without opening SSH, a console login, a graphical session or manually invoking Python.
   Observe the backend through out-of-band VM facilities where available; wait for the configured readiness and
   admission windows. Do not mistake the act of logging in to inspect state for proof that dispatch happened earlier.
5. Afterward, read the journal/private logs and result evidence. Verify a new real kernel boot ID, the same logical
   run ID, a boot-boundary history entry, an unattended launch timestamp preceding any login, bounded attempt
   counts, no competing writer and native progress/result uniqueness. Compare the synthetic uninterrupted baseline
   at the documented checkpoint granularity. Archive the VM test evidence separately from scientific results.
6. In the disposable VM, verify repeated controller invocation does not duplicate that run; test maintenance,
   cancel and uninstall, then destroy only the disposable resources. Successful installation/cron startup alone
   is not a substitute for this end-to-end evidence.

### Runtime controls and provenance

- **Pending order:** Use one of `--sort-pending-by-f1`, `--sort-pending-by-accuracy`, `--sort-pending-by-metrics` (F1, then accuracy), or `--sort-pending-by-elapsed-time`. Metric ordering uses comparable cached rows from the current run only, with elapsed time as a tie-breaker; unranked tasks come last. It does not change model selection, cache eligibility or experiment groups, and ensembles remain last. `--no-sort-pending-by-metrics` disables metric ordering; see `stacking.pending_sort` in `config.yaml.example`. Metric ordering is incompatible with `--rerun-cached-experiments`.
- **Logs and ETA:** Logs use America/Sao_Paulo timestamps and durable progress snapshots for noninteractive streams. Lifecycle rows and Telegram training starts show the available ETA immediately. Completed units estimate active fit. Historical combination times and classifier averages estimate remaining work through prediction, so completed training can still leave prediction and evaluation pending. The source and scope identify what the finish time covers. Later phases show `unavailable` without applicable timing evidence. Only compatible earlier runs supply `Previous Run Duration`. `ETA Pending Run Experiments` is a snapshot of serial work for this run, including active tasks until persistence. Parallel wall time may differ. No new CLI arguments are needed. Scheduling and notification intervals are unchanged. Use `tail -F` for detached logs; do not interrupt an active fit just to update logging.
- **Hardware provenance:** Report host labels use `CPU | Cores: N | RAM: X GB | OS: system release` (physical cores where detectable; host RAM in GiB). Experiment-row `Hardware`/`hardware` describes the execution host; report-level labels (including `Report_Hardware`) describe the report writer, not every contributing experiment. Recovered rows retain recorded hardware or remain unknown; HPO records the winning trial's host. WGAN-GP preserves structured GPU/device metadata and records generation hardware in provenance. Conversion metadata records its host separately; raw datasets, numerical confusion matrices and feature-usage matrices retain their schemas.
- **Compatibility:** Existing entry-point signatures, serialized estimator paths, cache identities and caller-owned recovery/locking policies matter for resumed experiments. Shared helpers do not imply identical policy across producers. Validate pinned dependencies and representative CPU/GPU runs before changing performance settings or restarting a worker; use a separate checkout for validation while experiments are active.

### Stacking cache and recovery

Stacking keeps a 40-column result cache and a sibling backup for each dataset and numbered run.
Completed experiments are matched by their saved scientific configuration. Normal execution,
resume and `--cache-recovery-only` use the same reader and matcher. Recovery-only leaves cache
files untouched. Missing runs start empty, and a header outside the fixed format is reported as
an error. Results excluded by the current experiment selection remain stored.

Normal resume and each completed write place results in canonical plan order, including
skipped combinations. Rows outside the plan follow in stable identity order. Recovery and
completion order do not affect placement. Scheduling with `--sort-pending-by-elapsed-time`
remains independent. Existing caches are reordered under the run lock without retraining,
new arguments or manual migration.

### Completed model retention

By default, completed classifier binaries are omitted only after their cache row and per-run confusion-matrix evidence are durable, all metrics validate, and no configured consumer requires the fitted artifact. The fitted instance is still used for prediction and metrics. PCA and AutoML artifacts are unaffected. Use `--keep-trained-models` (or `stacking.keep_trained_models: true`) to retain completed classifiers; `--discard-completed-models` restores the default. Historical model recovery, skip-train reuse, baseline explainability, explicit artifact requirements, unknown modes, and incomplete evidence retain the model.

To retire already exported classifier binaries, stop **all** training, explainability, inference, and artifact readers/writers for that dataset, including older script versions and other checkouts. The session lock coordinates only this version in this checkout. Preview first, then apply only after reviewing every candidate:

```bash
python stacking.py --dataset-path ./Datasets/CICDDoS2019/01-12/ \
  --disable-model-recovery --disable-explainability \
  --discard-completed-models --prune-completed-models preview

python stacking.py --dataset-path ./Datasets/CICDDoS2019/01-12/ \
  --disable-model-recovery --disable-explainability \
  --discard-completed-models --prune-completed-models apply
```

Pruning is fail-closed: it preserves results, caches, backups, matrices, PCA, and AutoML artifacts, and deletes only uniquely referenced, hash-verified classifier binaries with matching primary/backup rows and complete evidence. A receipt is retained before deletion. Artifact-dependent analysis after pruning may require retraining.

## Results

The current documented snapshot (December 14, 2026) uses five primary CICDDoS2019 `01-12` combined-files multi-class result caches, with 13 labels: BENIGN, DrDoS_DNS, DrDoS_LDAP, DrDoS_MSSQL, DrDoS_NTP, DrDoS_NetBIOS, DrDoS_SNMP, DrDoS_SSDP, DrDoS_UDP, Syn, TFTP, UDP-lag, and WebDDoS. All 484 recorded observations are individual-classifier evaluations; none are stacking meta-classifier or AutoML evaluations.

| Criterion | Run | Feature Set | Classifier | Hyperparameters | Augmentation | Weighted F1 | Accuracy | Macro F1 |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| Highest weighted F1 | 2 | RFE Features | LSTM | Default | 0% | 0.898812 | 0.908844 | — |
| Highest accuracy | 1 | RFE Features | LSTM | Default | 25% | 0.896183 | 0.910113 | 0.748012 |
| Highest recorded macro F1 | 4 | GA Features | LSTM | Default | 0% | 0.891091 | 0.901061 | 0.786277 |
| Highest optimized weighted F1 | 3 | Full Features | Random Forest | Optimized | 0% | 0.876161 | 0.889397 | 0.741196 |

The two headline metrics belong to different configurations: Run 2 with original data has the highest recorded weighted F1; Run 1 with 25% training augmentation has the highest recorded accuracy. Missing macro F1 is shown as a dash.

| Run | Original only | 25% | 50% | Recorded | Eligible* | Pending* | Coverage* |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 99 | 68 | 11 | 178 | 495 | 317 | 35.96% |
| 2 | 95 | 0 | 0 | 95 | 495 | 400 | 19.19% |
| 3 | 99 | 0 | 0 | 99 | 495 | 396 | 20.00% |
| 4 | 99 | 0 | 0 | 99 | 495 | 396 | 20.00% |
| 5 | 13 | 0 | 0 | 13 | 495 | 482 | 2.63% |
| Total | 405 | 68 | 11 | 484 | 2475 | 1991 | 19.56% |

\* The December 14 recovery log confirms 273 recovered and 717 pending of 990 eligible in Runs 1 and 2 (27.58%). The denominator of 495 per run for Runs 3–5 is a projection using the same reference plan and exclusions; their own recovery plans were not reconciled. None of the five runs has completed the entire experimental grid. No 75% or 100% augmented results are recorded.

For the original-only default LSTM + RFE configuration, five available observations yield mean weighted F1 0.896013 and mean accuracy 0.907816. These are descriptive statistics, not independent-test inference. Training augmentation has mixed results: the first run contains 68 observations at 25% and 11 at 50%; no general performance improvement is established.

Preparation of the [LATAM DDoS IoT Dataset](https://ieee-dataport.org/documents/latam-ddos-iot-dataset) is underway. Feature-selection, partial hyperparameter-search and synthetic-generation artifacts are available, but downstream classifier-grid results have not yet been recorded for LATAM in this snapshot.

See [RESULTS.md](RESULTS.md) for the source cache identities, full ranked tables, coverage, augmentation comparisons, repeated-run statistics, historical selector artifacts, LATAM preparation results, and reproducibility limitations.

### Data augmentation comparison dashboard

Choose **Data Augmentation Comparison** in the dashboard sidebar to compare original-only Stacking runs with augmented training. Select a dataset and use **Refresh result inventory** to pick up completed cache observations. The grid pairs canonical primary CSV records within the same run, evaluation context, ordered features and estimator configuration. The pairing audit lists conflicts and unmatched candidates. Recorded counts and labels cannot prove identical split membership or fitted PCA bases. Interpret differences as descriptive observations.

**Metrics / Columns** starts with Weighted F1 and Accuracy. Reorder groups with the arrow buttons or clear them to inspect identities alone. The browser remembers your metric order. **Ratios** controls the candidate columns. Each header sorts all matching rows before pagination, with missing values last. Hiding the sort column restores descending baseline Weighted F1, then the first visible baseline, then ascending run if no metrics remain. **Reset filters & sort** restores the default view. **Download filtered CSV** includes all matching pages in the displayed order. Deltas are absolute differences. Lower error rates and shorter times are green, sample counts are neutral, and timing comparisons depend on hardware and phase boundaries.

### Methodology comparison dashboard

Run `make dashboards`, then choose **Methodology Comparison** in the existing dashboard navigation. Select one verified Stacking observation report or one active cache family, a run scope, and an evaluation context. The page compares observed configurations within runs, provides separate weighted F1, accuracy, and derived combined-score rankings, and exports the complete four-table analysis as a ZIP. The combined score defaults to `(weighted F1 + accuracy) / 2`.

**Coverage and audit** reconciles a stable producer-published plan with the selected source when a compatible plan exists. Its denominator counts eligible planned identities for the plan's declared run; planner-skipped identities are shown separately, and other runs have unknown expected totals until their own plans are available. Filters absent from the plan cannot support a filtered expected-task percentage. **Source discrepancy** compares a manifest-verified observation report with a stable active cache family from the same result root. It reports exact matches, changed native fields, and rows present in only one source without merging either source. A newer cache-only observation does not invalidate a historical report. The repeated-run view remains descriptive unless strict matched pairs, distinct persisted split and test identities, stable environments, and an explicit independent-run declaration support optional paired intervals and Holm-adjusted tests.

The page also offers same-run 2×2 interaction cells, observed absolute and paired-delta heatmaps, feature-count and runtime trade-offs, selected-feature overlap where original feature lists exist, and complete CSV/escaped-LaTeX publication bundles. Scores and deltas retain native precision; any tail trimming is shown separately as sensitivity analysis. Missing cells remain unavailable rather than zero, and PCA components are not treated as selected original features. Exported tables omit credential-named metadata and private absolute paths while retaining numeric scores.

The comparison evidence control separates strict, metadata-limited historical, and confounded records. A shared test sample count alone does not establish an identical test population. Configuration differences are descriptive and must not be interpreted as causal effects. Cache-only inputs are read without regenerating producer reports; a verified `Statistics/Observations.csv` with its manifest is preferred when present. Missing planned experiments are not inferred unless an authoritative plan is available.

## How to Cite?

If you use DDoS-Detector in a paper, please cite Breno Farias da Silva. Use the [software citation](CITATION.cff) or the BibTeX entry below and report the release or commit you used.

```bibtex
@misc{softwareDDoS-Detector:2025,
  title = {{DDoS-Detector}: An End-to-End Machine Learning Framework for {DDoS} Attack Detection and Reproducible Research},
  author = {da Silva, Breno Farias},
  year = {2025},
  howpublished = {\url{https://github.com/BrenoFariasdaSilva/DDoS-Detector}},
  note = {Open-source software}
}
```

For published results, cite the version DOI and the source papers listed on that record. Include comparison datasets. See [CAIDA reporting](docs/zenodo.md#report-caida-use-after-publication) for the manual follow-up.

The [BibTeX file](main.bib) contains the same software citation. Report the exact release or commit, environment and configuration separately. Cite the data provider and any verified result record by version. [Result provenance](RESULTS.md) and [packaging instructions](docs/zenodo.md) describe different evidence.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for commit standards and pull request guidance.

## Collaborators

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/BrenoFariasdaSilva" title="Breno Farias da Silva (Founder)">
        <img src="https://github.com/BrenoFariasdaSilva.png" width="100px;" alt="Breno Farias da Silva (Founder)"/><br>
        <sub><b>Breno Farias da Silva</b></sub>
      </a>
    </td>
  </tr>
</table>

## License

### Apache License 2.0

The source is distributed under the [Apache License 2.0](LICENSE). When distributing derivative works, include the applicable attribution from [NOTICE](NOTICE) in one of the forms permitted by section 4(d). Follow the other redistribution conditions in section 4, including providing the license and marking modified files. The request for a formal citation in papers is voluntary. Check third-party software, data and research artifact terms separately.
