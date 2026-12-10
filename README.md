<div align="center">

# [DDoS-Detector.](https://github.com/BrenoFariasdaSilva/DDoS-Detector) <img src=".assets/Images/ddos-detector.svg" width="28" height="28" alt="">

</div>

<div align="center">

**DDoS-Detector** is an open-source, high-performance Python research framework for large-scale, reproducible DDoS detection and multi-class network attack classification, developed as part of master's research at the Federal University of Technology – Paraná (UTFPR).

It integrates end-to-end dataset engineering, cross-dataset compatibility analysis, feature selection and dimensionality reduction (GA, RFE, PCA and Extra Trees), conditional WGAN-GP data augmentation, automated hyperparameter optimization, 16 supported individual machine and deep learning classifiers, stacking ensembles, Optuna-powered AutoML, and explainable AI (XAI).

Designed for computationally demanding research, the framework incorporates adaptive parallel execution, CPU/GPU resource management, disk-backed data processing, memory-efficient training, persistent caching, checkpoint recovery, configurable experiments, statistical reporting across repeated runs, real-time progress monitoring, ETA estimation, and Telegram notifications.

In a 13-class CICDDoS2019 benchmark involving approximately **48.7 million network-flow records** and 99 evaluated configurations, the leading documented individual-classifier configuration achieved an **89.4754% F1-score** and **90.7271% accuracy** using LSTM with RFE-selected features and default hyperparameters.

Detailed experimental results: [RESULTS.md](RESULTS.md).

---

</div>

<div align="center">

![Lines Of Code](https://raw.githubusercontent.com/BrenoFariasdaSilva/DDoS-Detector/image-data/badge.svg)
![GitHub Code Size in Bytes](https://img.shields.io/github/languages/code-size/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Commits](https://img.shields.io/github/commit-activity/t/BrenoFariasdaSilva/DDoS-Detector/main)
![GitHub Last Commit](https://img.shields.io/github/last-commit/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Forks](https://img.shields.io/github/forks/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Language Count](https://img.shields.io/github/languages/count/BrenoFariasdaSilva/DDoS-Detector)
![GitHub License](https://img.shields.io/github/license/BrenoFariasdaSilva/DDoS-Detector)
![GitHub Stars](https://img.shields.io/github/stars/BrenoFariasdaSilva/DDoS-Detector)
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
![Domain](https://img.shields.io/badge/Domain-DDoS%20Detection-b21d41)
![Feature Selection](https://img.shields.io/badge/Feature%20Selection-PCA%20%7C%20RFE%20%7C%20GA%20%7C%20Extra%20Trees-237b7c)
![Classifiers](https://img.shields.io/badge/Classifiers-16%20Individual%20%2B%20Stacking-0984e3)
![AutoML](https://img.shields.io/badge/AutoML-Optuna-e67e22)
![Augmentation](https://img.shields.io/badge/Augmentation-WGAN--GP-6c5ce7)
![Explainability](https://img.shields.io/badge/Explainability-SHAP%20%7C%20LIME-8e44ad)
![RepoBeats Statistics](https://repobeats.axiom.co/api/embed/deca67a753c6ad283c2b87e95f2b676767739706.svg "Repobeats analytics image")

</div>

## Table of Contents

- [DDoS-Detector. ](#ddos-detector-)
  - [Table of Contents](#table-of-contents)
  - [Introduction](#introduction)
  - [Architecture](#architecture)
    - [Methodology-to-Code Workflow](#methodology-to-code-workflow)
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
    - [Runtime controls and provenance](#runtime-controls-and-provenance)
    - [Completed model retention](#completed-model-retention)
  - [Results](#results)
  - [How to Cite?](#how-to-cite)
  - [Contributing](#contributing)
  - [Collaborators](#collaborators)
  - [License](#license)
    - [Apache License 2.0](#apache-license-20)

## Introduction

DDoS-Detector is a modular Python framework for evaluating DDoS detection pipelines on flow-based datasets such as CICDDoS2019 and CIC-IDS-2017. It focuses on reproducible experiments: CSV outputs include metrics, feature-set identity, runtime fields, and hardware metadata where supported by the executing module.

Configuration is centralized in `config.yaml`, with script defaults and CLI flags as fallbacks or overrides. `config.yaml.example` mirrors the same structure for portable setup.

## Architecture

This diagram maps the paper's dataset-configurable methodology to the current code. Solid arrows follow the original-data experiment path; dashed arrows show optional tools, artifact handoffs, or software extensions. The separate dashed box contains implemented capabilities excluded from the paper's evaluated 99-configuration snapshot. Repository inputs and evaluation modes can exceed the paper's ARFF/CSV/TXT/Parquet contract.

### Methodology-to-Code Workflow

```mermaid
flowchart LR
    cfg["Configuration and launch<br/>config.yaml / config.yaml.example<br/>CLI / Makefile"]
    files["Flow dataset(s)<br/>ARFF / CSV / TXT / Parquet"]
    convert["Optional format conversion<br/>dataset_converter.py"]
    diagnose["Optional schema, label and compatibility reports<br/>dataset_descriptor.py"]
    load["Load and inspect schema / labels<br/>stacking.py: load_dataset, process_single_file"]
    clean["Clean and partition<br/>stacking.py: preprocess_dataframe,<br/>prepare_evaluation_data_splits, scale_and_split"]
    train["Original training partition"]
    test["Held-out original test partition"]

    subgraph features["Feature Representation / Selection"]
        full["Full: retain numeric predictors<br/>stacking.py: assemble_feature_sets"]
        pca["PCA: latent components<br/>pca.py sweep CSV; stacking.py fits / loads PCA"]
        ga["GA: selected predictors<br/>genetic_algorithm.py CSV; stacking.py loads mask"]
        et["Extra Trees: selected predictors<br/>extratrees.py CSV; stacking.py loads ranking"]
        rfe["RFE: selected predictors<br/>rfe.py CSV; stacking.py loads mask"]
        explicit["Repository extension: explicit feature list<br/>stacking.py: assemble_feature_sets"]
    end

    feature_csv["Selector result CSVs<br/>Feature_Analysis/"]
    assemble["Training and test feature matrices<br/>stacking.py: assemble_feature_sets"]
    search["10-fold training CV for selector sweeps and manual parameter grids<br/>pca.py / genetic_algorithm.py / extratrees.py / rfe.py<br/>hyperparameters_optimization.py"]
    hp_csv["Optimized parameter CSV<br/>Classifiers_Hyperparameters/"]
    models["Classifier configuration<br/>stacking.py: get_models, default / loaded optimized params<br/>RF, XGBoost, LR, KNN, NC, GB, LightGBM, MLP"]
    neural["Dedicated neural estimators<br/>ft_transformer.py / tabular_resnet.py / resnet18.py<br/>autoencoder.py / lstm.py"]
    seq["Partition-local sequence windows for LSTM<br/>stacking.py / utils/lstm_sequences.py"]
    fit["Final fit on original training partition<br/>stacking.py: evaluate_individual_classifier"]
    eval["Predict and score on held-out test partition<br/>stacking.py: evaluate_individual_classifier"]
    persist["Models, fitted transforms, result/cache CSVs<br/>metrics, reports, matrices, timing, hardware,<br/>configuration and provenance: stacking.py<br/>utils/stacking/run_metrics.py"]

    subgraph ext["Implemented extensions - not evaluated in the paper snapshot"]
        wgan["WGAN-GP generation from supplied CSV<br/>wgangp.py"]
        augmented["Optional augmented-test evaluation<br/>stacking.py"]
        stacker["Out-of-fold StackingClassifier<br/>stacking.py / utils/stacking/planning.py"]
        automl["Optuna model and stacking search<br/>stacking.py"]
        shap["SHAP explanations<br/>stacking.py / utils/stacking/shap.py"]
    end
    more["Repository-only capabilities<br/>SVM classifier; PCAP / stats conversion;<br/>LIME and other explanations"]
    main["Separate evaluator<br/>main.py"]

    cfg -.-> load
    cfg -.-> models
    files --> load --> clean
    files -.-> convert -.-> load
    files -.-> diagnose
    clean --> train
    clean --> test
    train --> full
    train --> pca
    train --> ga
    train --> et
    train --> rfe
    cfg -.-> explicit
    pca -.-> feature_csv
    ga -.-> feature_csv
    et -.-> feature_csv
    rfe -.-> feature_csv
    feature_csv -.-> assemble
    full --> assemble
    pca --> assemble
    ga --> assemble
    et --> assemble
    rfe --> assemble
    explicit -.-> assemble
    train -.-> search
    search -.-> feature_csv
    search -.-> hp_csv -.-> models
    assemble --> models
    models --> fit
    neural --> models
    assemble --> seq --> fit
    test --> eval
    fit --> eval --> persist
    persist -.-> models
    files -.-> wgan -.-> augmented
    fit -.-> augmented
    assemble -.-> stacker
    assemble -.-> automl
    eval -.-> shap
    files -.-> main
    cfg -.-> more

    classDef core fill:#e8f2ee,stroke:#456b5c,color:#172b23
    classDef artifact fill:#edf0f6,stroke:#56647a,color:#1e293b
    classDef extension fill:#f6f1e8,stroke:#876c42,stroke-dasharray:5 5,color:#352b1c
    classDef repo fill:#f2edf6,stroke:#705d7b,color:#2e2434
    class files,load,clean,train,test,full,pca,ga,et,rfe,assemble,search,models,neural,seq,fit,eval core
    class cfg,convert,diagnose,feature_csv,hp_csv,persist artifact
    class wgan,augmented,stacker,automl,shap extension
    class explicit,more,main repo
    style ext fill:#fbf9f4,stroke:#876c42,stroke-dasharray:5 5
```

**Reading the arrows:** Solid arrows are the conceptual original-data path, not direct Python imports. Dashed arrows are optional execution paths, artifact handoffs, or configuration inputs. The standalone feature scripts write selector results under `Feature_Analysis/`; `stacking.py` reads GA/RFE/Extra Trees feature names and the PCA component count, then fits or reuses its *own* PCA transformer on the training partition. It applies each representation to the matching test matrix without fitting the scaler or PCA on that held-out partition. An explicit feature list is supported by the repository, outside the five paper representations. By default, trained artifacts are stored under dataset-local `Stacking/Models/`, run caches and per-run report bundles under `Stacking/Cache_Results/`, and result CSVs under `Feature_Analysis/` or the configured stacking output directory.

The 10-fold CV in this diagram belongs to standalone selection and manual hyperparameter search (the latter supports multiple independently selected feature representations); the ordinary `stacking.py` individual-classifier grid performs a final fit and held-out evaluation, despite storing a `cv_method` description. Its optional `StackingClassifier` has its own 10-fold out-of-fold training, and AutoML uses configurable CV (five folds by default). Selector CSVs are separate studies: for example, the PCA component chooser can rank rows by `test_f1_score`, so the code does **not** prove a fully nested, training-only model-selection procedure. The active `hyperparameters_optimization.py` search fits scaler/PCA inside each fold, and LSTM fits them on optimizer rows before window construction; externally selected feature subsets may still introduce selection bias. `stacking.py` also removes zero-variance columns before the split and drops nonnumeric predictors rather than encoding them; its label encoder, scaler, and PCA fit are training-partition scoped.

The paper's dashed block describes **training-only** WGAN-GP augmentation. The current `wgangp.py` trains on the supplied CSV, without making its own train/test split; pass it a pre-isolated training CSV to enforce that boundary. The optional `stacking.py` integration evaluates original-trained models on generated samples as an augmented **test** path, rather than adding generated rows to the original training partition. Neither path contributed to the 99 original-only configurations in [RESULTS.md](RESULTS.md). The same exclusion applies to stacking, AutoML, and SHAP; SVM and explicit features are other repository capabilities outside that snapshot.

`dataset_descriptor.py` is an optional diagnostic tool, and `main.py` is a separate evaluator; neither is called by the `stacking.py` paper-trace path. The configured dataset paths are examples, not a CICDDoS2019 requirement. Reusing a trained model or feature mask on another dataset requires matching predictor and label semantics; configurable ingestion alone does not establish cross-dataset transfer.

Ancillary modules: `training_progress.py` and `classifier_eta.py` report progress and estimates; `utils/stacking/planning.py` builds experiment plans; `utils/stacking/run_metrics.py` aggregates run caches; `utils/stacking/shap.py` implements SHAP helpers. `Makefile` launches scripts independently.

## Features/Capabilities

- **Dataset engineering:** Convert ARFF, CSV, Parquet, TXT, PCAP and stats inputs; generate dataset profiles, class distributions, feature statistics, t-SNE plots and compatibility reports.
- **Feature selection:** Full features, PCA, RFE, Genetic Algorithm (GA), Extra Trees and explicit feature lists.
- **Hyperparameter optimization (HPO):** Feature-set-aware grid search and default-versus-optimized classifier evaluation. See [HPO configuration](config.yaml.example).
- **AutoML and stacking:** Optuna-based model and ensemble search; out-of-fold stacking with a default Random Forest meta-estimator and SVM excluded from base estimators.
- **Data augmentation:** Conditional WGAN-GP generation, checkpoint recovery and optional augmented-test evaluation. [Experimental performance modes](utils/wgangp_experimental.py) are isolated from production.
- **Experiment execution:** `separate_files`, `combined_files` and `both` execution modes; repeated runs, configurable experiment filters, historical runtime sorting and parallel worker controls.
- **Performance and memory:** CPU/GPU resource management, disk-backed arrays, execution-local dataset reuse, low-memory mode and automatic OOM recovery.
- **Caching and recovery:** Persistent experiment results, checkpoint-based GA recovery, parallel feature-mask evaluation and opt-in hybrid CPU scheduling; the remainder-aware GA candidate requires validation before production use.
- **Explainable AI (XAI):** SHAP, LIME, permutation and feature importance, PDP, ICE and surrogate models.
- **Monitoring and notifications:** Progress tracking, ETA estimation, sound alerts, Telegram notifications and validated stacking runtime controls. See [HPO Telegram notification implementation](utils/hpo_notifications.py).
- **Statistical reporting:** Cache-wide experiment comparisons, across-run statistics and a report-only CLI. See [stacking cache statistics](utils/stacking/statistics_analysis.py).
- **Dashboards:** Independent, read-only Streamlit interface for exploring experiment artifacts without starting training or inference. See [dashboard entry point](Dashboards/app.py).

### Supported Classifiers

| Category | Models |
| --- | --- |
| Conventional ML (10) | Random Forest, SVM, XGBoost, Logistic Regression, KNN, Nearest Centroid, Gradient Boosting, LightGBM, Extra Trees, Decision Tree |
| Neural/deep learning (6) | MLP, FT-Transformer, Tabular ResNet, ResNet18, AutoEncoder, LSTM |
| Ensemble | scikit-learn `StackingClassifier` |

All 16 base classifiers are shared by stacking and HPO through `classifiers/`. HPO defaults to nine classifiers; the other seven are opt-in. Extra Trees and Decision Tree are also opt-in for individual stacking evaluation. See [shared classifier configuration](config.yaml.example) and [LSTM sequence protocol](utils/lstm_sequences.py).

For guarded KNN inference tuning and target-workload validation, see [exact KNN inference implementation](classifiers/_knn_prediction.py) and [benchmark](Scripts/benchmark_knn_exact.py).

## Setup

This section provides instructions for installing Git, Python, Pip, Make, then to clone the repository (if not done yet) and all required project dependencies. 

### Git

`git` is a distributed version control system that is widely used for tracking changes in source code during software development. In this project, `git` is used to download and manage the analyzed repositories, as well as to clone the project and its submodules. To install `git`, follow the instructions below based on your operating system:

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

Now that git is installed, it's time to clone this repository with all required submodules, use:

``` bash
git clone --recurse-submodules https://github.com/BrenoFariasdaSilva/DDoS-Detector.git
```

If you clone without submodules (not recommended):

``` bash
git clone https://github.com/BrenoFariasdaSilva/DDoS-Detector
cd DDoS-Detector
```

To initialize submodules manually:

``` bash
git submodule init
git submodule update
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

   This command creates the project virtual environment in `venv/`, installs the pinned Python dependencies in that environment, and automatically provisions and checks Chromium for table-image exports. Core experiment Make targets use this dependency setup; no separate `playwright install chromium` command is required.

   **Automatic table-image setup (Linux, macOS and Windows):** the shared renderer uses the active virtual environment's interpreter and stores Playwright-managed browser binaries in `venv/playwright-browsers/`. A real headless screenshot verifies the installed revision before an experiment starts. If it is missing or incompatible, the setup installs the matching Chromium version. Concurrent experiments serialize browser installation with a file lock. On Linux, missing system libraries are installed when the process has root or non-interactive sudo access. No password prompt is attempted by detached jobs.

   When a browser download or system-library installation is restricted, a working system Chromium/Chrome/Edge is tried; otherwise the verified browser-free PNG renderer preserves the displayed table values, headers and row striping (CSS-specific styling may differ). If a browser stops working during a run, the exporter automatically switches to the browser-free renderer. The PNG is validated and atomically replaces its destination only after successful rendering. CSV/model generation and experiment settings are unchanged.

   Direct invocations such as `venv/bin/python pca.py` (Windows: `venv\Scripts\python.exe pca.py`) also check rendering before computation; imported exporters check lazily. For supported operating systems and browser networking requirements, see [Playwright's browser documentation](https://playwright.dev/python/docs/browsers). Browser setup cannot bypass network restrictions, administrator policy, insufficient disk space or unsupported operating systems. Other project dependencies retain their existing platform requirements.

   The rendering setup can be independently verified using `venv/bin/python -m utils.table_images` (Windows: `venv\Scripts\python.exe -m utils.table_images`). Regression tests run with `venv/bin/python -m unittest discover -s tests -p test_table_images.py -v`. The portability workflow checks managed Chromium installation and PNG exports in clean Linux, macOS and Windows virtual environments.

Development checks use the existing core environment without reinstalling scientific dependencies or provisioning a browser:

```bash
make dev-dependencies
make check-build
venv/bin/python -m pytest -ra -W error
```

`check-build` compiles every Git-tracked Python file, then runs Ruff, Flake8, Black, Mypy and `pip check`. Before changing any file, `make fix-style` checks whether formatting would modify `genetic_algorithm.py`, `utils/ga_execution.py` or `utils/ga_performance.py`; their source bytes participate in GA cache/checkpoint identities, so such changes require a cache migration and the target refuses to proceed. When that preflight passes, it formats the same tracked files and applies only import splitting and whitespace fixes; other diagnostics require review. It propagates failures and does not expand tabs inside strings. On Windows, use `venv\Scripts\python.exe` for direct Python commands.

The dashboard has a separate environment under `~/.venvs/ddos-results-dashboard/`; `make dashboards` prepares its runtime requirements and launches Streamlit. For dashboard validation, use that environment's Python to install the test dependencies and Chromium:

The local dashboard starts at `http://127.0.0.1:8517/DDoS-Detector/`. If that port is occupied, it tries the next port in sequence and prints the selected URL. The server binds only to `127.0.0.1`. Use `DASHBOARD_PORT`, `DASHBOARD_BASE_URL_PATH`, `DASHBOARD_AUTO_PORT=false`, and `DASHBOARD_MAX_PORT_ATTEMPTS` to configure launch behavior. For example:

```bash
make dashboards DASHBOARD_PORT=9000 DASHBOARD_BASE_URL_PATH=DDoS-Research
make dashboards DASHBOARD_HEADLESS=true
make dashboards DASHBOARD_PORT=8501 DASHBOARD_BASE_URL_PATH= DASHBOARD_AUTO_PORT=false
```

The sidebar appearance choice is stored per browser profile and origin alongside dashboard and dataset choices. A new port has a separate browser storage origin, so preferences from port 8501 or a previous fallback port must be selected again on first visit.
The native dataframe header uses one dark blue color in both appearances because Streamlit renders that header in a canvas; table cells follow the selected appearance. The sidebar selector controls the dashboard appearance, and the native Streamlit appearance menu is hidden to avoid conflicting choices.

```bash
python -m pip install -c requirements.txt -r requirements-dashboard.txt -r requirements-dev.txt
python -m playwright install chromium
```

The constraints keep shared scientific and rendering dependencies on the repository's pinned versions. Run headless, figure, table, smoke and browser checks as `python -W error -m Dashboards.headless_check`, `Dashboards.figure_check`, `Dashboards.table_check`, `Dashboards.smoke_check` and `Dashboards.browser_check --output <temporary-directory>` respectively. These checks use temporary fixtures rather than training workloads.

To inspect existing experiment results in the browser without copying them, run `python -m Dashboards.browser_check --results-root Datasets --output <temporary-directory-outside-repository>`. Browser screenshots and logs contain result metadata; keep the output outside the repository.

Download supported benchmark datasets:

```bash
make download_datasets
```

`download_datasets.sh` currently downloads CICDDoS2019 (`CSV-01-12.zip`, `CSV-03-11.zip`) into `Datasets/CICDDoS2019` and CIC-IDS-2017 labelled flows into `Datasets/CICIDS2017`, using `wget` and `unzip`.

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

Make targets verified against the current `Makefile`:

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

Direct runs of `main.py`, `dataset_converter.py`, `dataset_descriptor.py`, `genetic_algorithm.py`, `hyperparameters_optimization.py`, `extratrees.py`, `pca.py`, `rfe.py`, and `wgangp.py` use a lightweight parent process on POSIX systems. It retries only a typed Python/PyTorch allocation failure or a SIGKILL with fresh Linux cgroup OOM evidence; ordinary failures and user cancellation do not retry. `stacking.py` retains its worker-level OOM skip and restart rules through the shared recovery helpers. Windows runs directly because the supervisor requires POSIX process-group cleanup; on systems without cgroup v2 evidence, a bare SIGKILL cannot be classified as OOM.

`execution.oom_recovery` in `config.yaml` sets the shared default: enabled, at most three restarts, 10 seconds before the first retry, doubled on each retry, capped at 300 seconds. Each script can override those fields under its own `<script>.oom_recovery` mapping. Direct-script CLI options take precedence: `--no-auto-restart-on-oom`, `--auto-restart-on-oom`, `--oom-max-restart-attempts`, `--oom-restart-delay`, `--oom-restart-backoff-factor`, and `--oom-restart-max-delay`. For example, `make rfe ARGS="--oom-max-restart-attempts 1 --oom-restart-delay 5"`; set `execution.oom_recovery.enabled: false` or pass `--no-auto-restart-on-oom` to disable automatic recovery. Stacking also accepts its existing `stacking.auto_restart_on_oom` and `stacking.oom_max_restart_attempts` settings.

Recovery replays the same script, arguments, working directory, and configuration. It reuses only verified, matching persisted work: completed evaluations or dataset files in `main.py`, conversion and descriptor artifacts per source file, HPO trials, Extra Trees experiments, PCA components, RFE folds and models, GA generations and fitness cache entries, and WGAN paired training checkpoints or accepted generation blocks. WGAN training resumes at a saved epoch (an unfinished epoch or step can repeat); generation resumes its journaled unique blocks, while unfinished quality work can repeat. GA `--no-resume`, WGAN `--from_scratch` for training, and disabled WGAN unique-generation journaling turn off supervision for the affected mode. Existing GA cache identities remain compatible; source/configuration mismatches and incomplete artifacts are rejected rather than reused.

`[OOM RECOVERY]` JSON log records show the execution ID, evidence, process status, retry attempt, delay, and final outcome. A `recovered` event means a retry completed; `retry_exhausted` and `unrecoverable_failure` identify failed runs. Script logs and detached Make logs append across supervised attempts. When Telegram is enabled and configured, lifecycle notices use the existing outbound queue without starting another polling listener.

Useful `stacking.py` CLI controls include `--combined-files`, `--separate-files`, `--both`, `--feature-sets full,pca,rfe,ga,extra_trees`, `--enable-hyperparameters`, `--disable-hyperparameters`, `--enable-automl`, `--disable-automl`, `--enable-stacking`, `--disable-stacking`, `--experiment-runs`, `--rerun-cached-experiments`, `--skip-combination`, `--only-combination`, and `--disable-explainability`.

Large compatible sequential augmented Random Forest fits can store completed trees in a self-contained ZIP64 artifact while retaining the existing `.joblib` filename. These artifacts are intentionally not direct `joblib.load` files; production consumers must use `utils.stacking.disk_forest.load_classifier_bundle`, which also remains compatible with legacy joblib bundles. Set `stacking.memory_management.disk_forest_min_train_nbytes` to a negative value to disable this storage mode.

### Runtime controls and provenance

- **Pending order:** Use one of `--sort-pending-by-f1`, `--sort-pending-by-accuracy`, `--sort-pending-by-metrics` (F1, then accuracy), or `--sort-pending-by-elapsed-time`. Metric ordering uses comparable cached rows from the current run only, with elapsed time as a tie-breaker; unranked tasks come last. It does not change model selection, cache eligibility or experiment groups, and ensembles remain last. `--no-sort-pending-by-metrics` disables metric ordering; see `stacking.pending_sort` in `config.yaml.example`. Metric ordering is incompatible with `--rerun-cached-experiments`.
- **Logs and ETA:** Logs use America/Sao_Paulo timestamps and durable progress snapshots for noninteractive streams. ETA uses observed completed units or compatible historical timing; unknown estimates remain unavailable. `ETA Pending Run Experiments` estimates serial work at task start, not parallel wall-clock completion. Previous-run duration excludes the active numbered run. Use `tail -F` for detached logs; do not interrupt an active fit just to update logging.
- **Hardware provenance:** Report host labels use `CPU | Cores: N | RAM: X GB | OS: system release` (physical cores where detectable; host RAM in GiB). Experiment-row `Hardware`/`hardware` describes the execution host; report-level labels (including `Report_Hardware`) describe the report writer, not every contributing experiment. Recovered rows retain recorded hardware or remain unknown; HPO records the winning trial's host. WGAN-GP preserves structured GPU/device metadata and records generation hardware in provenance. Conversion metadata records its host separately; raw datasets, numerical confusion matrices and feature-usage matrices retain their schemas.
- **Compatibility:** Existing entry-point signatures, serialized estimator paths, cache identities and caller-owned recovery/locking policies matter for resumed experiments. Shared helpers do not imply identical policy across producers. Validate pinned dependencies and representative CPU/GPU runs before changing performance settings or restarting a worker; use a separate checkout for validation while experiments are active.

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

Major results below use only the CICDDoS2019 `01-12` combined-files multi-class Run 1 stacking cache, with 13 labels: BENIGN, DrDoS_DNS, DrDoS_LDAP, DrDoS_MSSQL, DrDoS_NTP, DrDoS_NetBIOS, DrDoS_SNMP, DrDoS_SSDP, DrDoS_UDP, Syn, TFTP, UDP-lag, and WebDDoS.

| Rank | Feature Set | Classifier | Hyperparameters | F1-Score | Accuracy | Precision | Recall | FPR | FNR | Features | Runtime (s) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | RFE Features | LSTM | Default | 0.894754 | 0.907271 | 0.909585 | 0.907271 | 0.007285 | 0.092729 | 10 | 9,909 |
| 2 | GA Features | LSTM | Default | 0.890487 | 0.899561 | 0.902714 | 0.899561 | 0.007567 | 0.100439 | 20 | 584 |
| 3 | Extra Trees Features | LSTM | Default | 0.882844 | 0.891874 | 0.895705 | 0.891874 | 0.008303 | 0.108126 | 20 | 14,407 |
| 4 | Full Features | Random Forest | Default | 0.876252 | 0.881026 | 0.876501 | 0.881026 | 0.009991 | 0.118974 | 70 | 8,879 |
| 5 | Full Features | Random Forest | Optimized | 0.875035 | 0.888302 | 0.888312 | 0.888302 | 0.009790 | 0.111698 | 70 | 2,890 |

Best F1-Score and best Accuracy are the same Run 1 configuration: **LSTM with RFE Features and Default Hyperparameters**. The strongest optimized-hyperparameter row is **Random Forest with Full Features**, with **0.875035 F1-Score** and **0.888302 Accuracy**.

See [RESULTS.md](RESULTS.md) for feature-selection artifacts, detailed top-results tables, and reproducibility context.

## How to Cite?

If you use DDoS-Detector in your research, cite:

```bibtex
@misc{softwareDDoS-Detector:2025,
  title = {A Framework for DDoS Attack Detection Using Hyperparameter Optimization, WGAN-GP-Based Data Augmentation, Feature Extraction via Genetic Algorithms, RFE, PCA, Extra Trees, Ensemble Classifiers, and Multi-Dataset Evaluation},
  author = {Breno Farias da Silva},
  year = {2025},
  howpublished = {https://github.com/BrenoFariasdaSilva/DDoS-Detector},
  note = {Accessed on October 6, 2026}
}
```

`main.bib` also contains a BibTeX entry for this project.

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

## Methodology comparison dashboard

Run `make dashboards`, then choose **Methodology Comparison** in the existing dashboard navigation. Select one verified Stacking observation report or one active cache family, a run scope, and an evaluation context. The page compares observed configurations within runs, provides separate weighted F1, accuracy, and derived combined-score rankings, and exports the complete four-table analysis as a ZIP. The combined score defaults to `(weighted F1 + accuracy) / 2`.

**Coverage and audit** reconciles a stable producer-published plan with the selected source when a compatible plan exists. Its denominator counts eligible planned identities for the plan's declared run; planner-skipped identities are shown separately, and other runs have unknown expected totals until their own plans are available. Filters absent from the plan cannot support a filtered expected-task percentage. **Source discrepancy** compares a manifest-verified observation report with a stable active cache family from the same result root. It reports exact matches, changed native fields, and rows present in only one source without merging either source. A newer cache-only observation does not invalidate a historical report. The repeated-run view remains descriptive unless strict matched pairs, distinct persisted split and test identities, stable environments, and an explicit independent-run declaration support optional paired intervals and Holm-adjusted tests.

The page also offers same-run 2×2 interaction cells, observed absolute and paired-delta heatmaps, feature-count and runtime trade-offs, selected-feature overlap where original feature lists exist, and complete CSV/escaped-LaTeX publication bundles. Scores and deltas retain native precision; any tail trimming is shown separately as sensitivity analysis. Missing cells remain unavailable rather than zero, and PCA components are not treated as selected original features. Exported tables omit credential-named metadata and private absolute paths while retaining numeric scores.

The comparison evidence control separates strict, metadata-limited historical, and confounded records. A shared test sample count alone does not establish an identical test population. Configuration differences are descriptive and must not be interpreted as causal effects. Cache-only inputs are read without regenerating producer reports; a verified `Statistics/Observations.csv` with its manifest is preferred when present. Missing planned experiments are not inferred unless an authoritative plan is available.

## License

### Apache License 2.0

This project is licensed under the [Apache License 2.0](LICENSE). This license permits use, modification, distribution, and sublicense of the code for both private and commercial purposes, provided that the original copyright notice and a disclaimer of warranty are included in all copies or substantial portions of the software. It also requires a clear attribution back to the original author(s) of the repository. For more details, see the [LICENSE](LICENSE) file in this repository.
