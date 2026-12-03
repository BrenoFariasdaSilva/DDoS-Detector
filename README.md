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
    - [Execution-local combined dataset reuse](#execution-local-combined-dataset-reuse)
    - [Stacking cache statistics](#stacking-cache-statistics)
    - [Genetic Algorithm parallelism and recovery](#genetic-algorithm-parallelism-and-recovery)
      - [Hybrid CPU scheduling (opt-in)](#hybrid-cpu-scheduling-opt-in)
      - [Experimental remainder-aware GA performance mode](#experimental-remainder-aware-ga-performance-mode)
      - [Recovering the preceding parallel-GA release after this source update](#recovering-the-preceding-parallel-ga-release-after-this-source-update)
    - [WGAN-GP isolated performance experiments](#wgan-gp-isolated-performance-experiments)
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

- Dataset conversion: `dataset_converter.py` recursively converts ARFF, CSV, Parquet, TXT, PCAP, and stats inputs to ARFF, CSV, Parquet, or TXT outputs under `Converted/`.
- Dataset description: `dataset_descriptor.py` writes dataset summaries under `Dataset_Description/`, optional preprocessing summaries, class distributions, feature statistics, t-SNE plots, and cross-dataset compatibility reports.
- Feature selection: Full Features, PCA Components, RFE Features, GA Features, Extra Trees Features, and explicit feature lists are supported by `stacking.py`; standalone feature-selection scripts export their own CSV artifacts.
- Hyperparameter optimization: `hyperparameters_optimization.py` performs manual grid search over full features or independently selected representations and writes `Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv` by default; `stacking.py` can load optimized parameters for default-versus-optimized evaluation.
- AutoML: `stacking.py` uses Optuna for model search and stacking-configuration search. This is hyperparameter/model selection, not a general AutoML system for arbitrary pipelines.
- Stacking: `stacking.py` can evaluate individual classifiers and `StackingClassifier`; the default stacking meta-estimator is Random Forest, excluding SVM from base estimators.
- Execution modes: `stacking.py` supports `separate_files`, `combined_files`, and `both`. Combined-files mode merges directory CSVs and treats each attack label as a distinct multi-class target.
- Cache/resume: stacking cache rows are keyed by execution mode, data source, experiment mode, augmentation ratio, attack set, feature set, classifier, hyperparameter mode, and experiment run. Repeated runs and cached reruns are exposed through CLI flags.
- Runtime controls: stacking supports skip/only combination rules, optional pending-sort by prior elapsed time, feature-set worker controls, low-memory mode, memory watcher diagnostics, and automatic OOM restart with exact skip rules.
- Explainability: `stacking.py` includes SHAP, LIME, permutation importance, feature importance, PDP, ICE, and surrogate-model toggles under the `explainability` config section.
- Data augmentation: `wgangp.py` implements conditional WGAN-GP generation for tabular flow features, with checkpoints, generated CSV output, and optional augmented-test evaluation in `stacking.py`.
- Notifications: scripts integrate optional sound and Telegram notifications; `stacking.py` also starts an inbound Telegram listener for validated runtime control messages when configured. Standalone HPO reports recovery, durable trial milestones, final model publication and terminal outcomes via the shared outbound queue; see [HPO Telegram notifications](docs/hpo-telegram.md).

### Supported Classifiers

`stacking.py` can instantiate these classifiers from current source/configuration:

- Conventional ML: Random Forest, SVM, XGBoost, Logistic Regression, KNN, Nearest Centroid, Gradient Boosting, LightGBM, Extra Trees, Decision Tree.
- Neural/deep tabular models: MLP (Neural Net), FT-Transformer, Tabular ResNet, ResNet18, AutoEncoder, LSTM.
- Ensemble: scikit-learn `StackingClassifier`.

Both `stacking.py` and `hyperparameters_optimization.py` support all 16 base classifier families through `classifiers/`. The existing default HPO schedule contains nine classifiers; the other seven, including sequence-aware LSTM, are opt-in through `--models` or YAML. Extra Trees and Decision Tree are also opt-in for individual stacking evaluation. See [shared classifier configuration and LSTM protocol](docs/shared-classifiers.md).

### Execution-local combined dataset reuse

The default `stacking.memory_management.reuse_combined_preprocessing: true` avoids repeated CSV parsing in the sequential combined-files classifier grid when model recovery, model reuse, explainability, AutoML, cached-rerun mode and feature-set workers are disabled and spilling is enabled. Specialized modes continue to use their existing data lifecycles. Set the option to `false` to restore per-group original data preparation.

- The original cleaned population is snapshotted once in a private, uncompressed joblib file. The synthetic candidate population is loaded lazily once for all experiment runs. Large synthetic populations use the existing disk-backed candidate source; smaller ones remain in memory.
- The original split, scaler and label encoder are prepared once per run using its established seed. Each group opens private copy-on-write numeric mappings. LSTM row metadata is included only if the run plan requires it.
- For a disk-backed synthetic source, full augmented matrices and selected encoded labels are prepared once per active ratio and run. The preceding ratio is removed on transition; the run snapshot is removed at run completion. Feature-specific transformations and classifier training remain separate.
- Snapshots live under the existing process-owned `FeatureSource_*` spill directory (normally `Stacking/Array_Cache`, or configured `spill_directory`). They are removed at session close and are not a durable restart cache. Existing stale-directory ownership checks apply after abnormal termination.
- Keep original and synthetic source files unchanged during a run. Ordered source path, inode, size and modification/change timestamps are checked before/after creation and at group boundaries. No cross-execution dataset cache is trusted. The result cache, backups, model retention, PCA provenance and resume acceptance rules remain unchanged.
- Disk storage increases during execution; check available space on the spill filesystem, including space for one original snapshot, one candidate population, one run split, one active augmented matrix pair, transient feature arrays and model artifacts. Initial CSV preprocessing/concatenation still requires memory. Memory mapping reduces anonymous allocations but does not impose a hard RSS or swap limit.

The existing `stacking-full` command is unchanged. For regression testing, run `OMP_NUM_THREADS=1 venv/bin/python -m unittest discover -s tests -p 'test_stacking_combined_data_reuse.py' -v`.

### Stacking cache statistics

Cache-wide stacking comparisons, including a report-only CLI, are documented in
[Stacking cache statistics](docs/stacking-cache-statistics.md).

### Genetic Algorithm parallelism and recovery

`--cpu-processes N` controls concurrent feature-mask evaluations, independently of
`--verbose`. Each worker uses one Random Forest job and one native numerical-library
thread when `N > 1`. With `--cpu-processes 1`, `--n-jobs` controls RF tree training
parallelism. The worker count is fixed for a sweep (the resource monitor can suggest
counts for subsequent sweeps); it is capped by the available logical CPUs and largest
population. Start conservatively and monitor physical memory: model allocations remain
private to each worker. The training arrays are shared through read-only memory maps.
For example, `--cpu-processes 6 --n-jobs 1 --verbose --no-monitor` evaluates up to six
unique masks simultaneously without changing the fixed 100-tree estimator, CV splits,
fitness objectives or evolutionary operators.

With resume and caching enabled, `ga_progress/fitness-*.sqlite3` commits each completed
unique mask, including all CV metrics. Cache identities include dataset content, ordered
features, prepared training data, CV/early-stop settings and software versions/source.
Results are assigned in original mask order even when workers complete out of order.
Each generation (including generation zero and the early-stop generation) is atomically
checkpointed with population fitness, Hall of Fame, histories and Python/NumPy RNG
states. Completed run checkpoints remain on disk. Compatible recovery may change worker
counts or verbosity; changing scientific settings or source/dependency versions creates
new checkpoint identities. Legacy checkpoint and split-cache files are intentionally
not reused: they lack sufficient identity/state metadata. No legacy files are deleted.
`--no-resume` disables durable mask and generation/run recovery, and the caching config
controls the persistent fitness cache. Do not edit the source CSV or upgrade the
software while a sweep runs. The existing unseeded initial evolutionary randomness is
unchanged; resume restores the actual prior state rather than choosing a new seed.

The temporary `ga-worker-*` directory contains shared training arrays and is normally
removed on orderly pool shutdown. A hard kill can leave it behind; remove such a
scratch directory only after all workers using it have exited. Do not delete the SQLite
fitness cache or compatible checkpoint files when resuming. Runtime estimates depend on
unique uncached masks, resource contention and the dataset; no specific speedup or
bitwise agreement across different library/hardware versions is guaranteed.


#### Hybrid CPU scheduling (opt-in)

Use `--cpu-processes 10 --hybrid-cpu-budget 10 --n-jobs 1 --no-monitor`
for a sweep with up to ten mask processes and a total budget of ten RF training
jobs. The budget and worker count are capped by the process CPU affinity (or
CPU count on platforms without affinity support). Uncached unique masks are
counted after cache lookup. At the start of a batch and after each durable
completion, the coordinator publishes the number of active-mask slots. Each
worker reads this number at the next estimator construction, including between
CV folds, and uses `floor(budget / active_slots)` jobs. For ten, five, three,
two or one remaining active mask(s) this is one, two, three, five or ten jobs
per fit, respectively. Integer remainders are deliberately left unallocated;
a fit already in progress is not interrupted or resized. This bounds aggregate
RF training jobs without changing mask order, CV folds, estimator seed, tree
count, early stopping or serial probability accumulation. It is not a hard cap
on all operating-system threads or memory. The original fixed mode remains the
default if no hybrid budget is supplied. Coordinator-only final evaluation
and export continue to use the configured `--n-jobs` behavior.

**Dynamic RF job redistribution (10-job budget)**

<p align="center">
  <img src=".assets/Images/ga-hybrid-rf-job-redistribution.svg" alt="Hybrid GA job allocation: as active mask slots decrease from ten to one, RF jobs per fit increase from one to ten; gray slots are unallocated." width="1100" />
</p>

Each colored group represents one active feature-mask slot. Outlined gray slots
are unallocated jobs in the current budget. The diagram shows the target
allocation for the next estimator fit, not measured CPU utilization or an
instantaneous change to fits already running.

| Active mask slots | RF jobs per fit | Allocated RF jobs | Unallocated jobs |
| ---: | ---: | ---: | ---: |
| 10 | 1 | 10 / 10 | 0 |
| 9 | 1 | 9 / 10 | 1 |
| 8 | 1 | 8 / 10 | 2 |
| 7 | 1 | 7 / 10 | 3 |
| 6 | 1 | 6 / 10 | 4 |
| 5 | 2 | 10 / 10 | 0 |
| 4 | 2 | 8 / 10 | 2 |
| 3 | 3 | 9 / 10 | 1 |
| 2 | 5 | 10 / 10 | 0 |
| 1 | 10 | 10 / 10 | 0 |

For example, with three active mask slots, each can use three RF jobs at its
next CV fold, allocating nine of the ten available jobs. When only one remains,
its next fit can use all ten. Cached masks require no new fit and do not occupy
a slot. With more than ten uncached masks, extra masks wait for a worker.

Batch summaries now include `new_unique` and `batch_seconds`; completed-run
summaries include generations and `session_seconds` (time in the current
invocation, not cumulative time before a restart). These supplement the
existing per-mask and checkpoint-recovery messages.

#### Experimental remainder-aware GA performance mode

The existing hybrid mode above remains the default. The candidate is explicitly
opt-in using `--ga-performance-candidate --cpu-processes 12 --n-jobs 1
--hybrid-cpu-budget 16 --no-monitor`. Do not restart a live sweep with new source
until its recovery and exact numerical equivalence have been verified on the
production dependency versions and dataset. Budget 20 is a benchmark candidate,
not a new recommendation or default.

```mermaid
flowchart TD
    A[Coordinator: deduplicate and check durable cache] --> B[Reserve CPU jobs per uncached mask]
    B --> C[Spawn worker: read-only training and split mappings]
    C --> D[Serial CV folds: RF fit with current reservation]
    D --> E[Bounded ordered tree probability prediction]
    E --> F[Return exact fitness in original mask order]
    F --> G[Coordinator persists fitness and releases reservation]
    G --> B
    G --> H[After batch: coordinator-only final RF fit]
```

For six active uncached masks and budget 16 the initial reservation is
`3 + 3 + 3 + 3 + 2 + 2`. The coordinator owns allocations and may increase a
remaining mask's quota at the next estimator construction, never decrease a
running fit's allocation. No new worker is admitted without available jobs.
The CPU quota also considers Linux cgroup-v2 limits, where readable. The RF
uses joblib's threading backend and one native thread per worker. A bounded
prediction wave retains the historical float64 additions in original tree
order, including historical class alignment; it falls back to serial for
unsupported estimators or when its conservative buffer estimate is too high.
This is not a hard bound on total resident memory or OS threads. CV folds stay
serial: concurrent folds have not been proven to preserve failure ordering and
memory safety. Final RF fitting can borrow idle jobs without changing the
serialized `n_jobs` or final prediction path.

The sweep creates fresh read-only CV index mappings and verifies their label,
shape, dtype and array hashes before reuse. The source identity includes the
new helper module; candidate fitness has a separate namespace. Use
`--migrate-ga-hybrid-from` only with an explicitly validated stopped snapshot
of the exact approved hybrid baseline `971e168a1bac213a5c0130ac174ad17166850290`.
The migration validates its manifest, array-derived identities, SQLite rows,
checkpoint schemas and checksums before copying under the sweep lock. Existing
progress is not overwritten. An unmatched recovery directory now fails closed
instead of silently starting a new identity; use a separate results directory
for a deliberately new experiment.

`Scripts/benchmark_ga_execution.py` benchmarks fixed masks on prepared training
arrays, in temporary directories with no production cache access. Use identical
masks, data, early-stop settings, venv and resource conditions on the original
hybrid checkout and candidate checkout; compare budget 16/16/20. The reported
synthetic primitive profile (`Scripts/profile_ga_primitives.py`) is not a
production throughput result. `Scripts/upgrade_latam_ga_performance.sh` and its
companion Python file offer read-only preflight and online backup; an upgrade
requires full-array equal-fitness benchmark reports, a passed full test suite,
and explicit approval. They stage source outside the live checkout and never
install dependencies or signal WGAN-GP. Do not use the previous pre-hybrid
upgrade script for this candidate.

#### Recovering the preceding parallel-GA release after this source update

A one-time `--migrate-ga-v2-from /absolute/path/to/stopped-backup` accepts only
source snapshots matching the approved pre-hybrid GA release (archive commit
`724215b35e0a58cc982d5ed926d6cdccd31861f6`). The directory must contain
`genetic_algorithm.py`, `utils/ga_execution.py`, `ga_progress/` with SQLite
online-backup copies and atomic checkpoints, and optionally `preprocessed/`
with the exact old split cache. Run it with unchanged scientific settings,
original CSV path/content, Python and scientific package versions. The old
namespace is recomputed from these inputs, including the prepared array hashes.
An exact existing old split cache is reused if available; otherwise the split
must reproduce the identity. Migration copies only matching fitness and run
state files to the new source-specific namespace under the exclusive sweep
lock, checks database integrity and fitness entries, and refuses conflicting
or missing recovery data. Original files are retained. A completion marker
makes repeat attempts safe and prevents overwriting newer progress. After the
first successful migration, ordinary restarts may omit the migration argument
while retaining the same updated source and scientific settings. For safety,
use the migration argument only with this tested update, not future source
changes. Never use recovery pickles from an untrusted source.

For the specific LATAM delta host, `Scripts/upgrade_latam_ga_hybrid.sh` can be
copied before updating the repository. `--backup-only` creates a live snapshot
without stopping GA; `--upgrade COORDINATOR_PID` verifies the exact old/new
source revisions, checks the isolated GA process group, takes live and stopped
backups, fast-forwards the server, tests the existing venv without installing
packages, and launches the ten-worker hybrid run with migration. It refuses
unexpected upstream changes, duplicate GA processes, ambiguous PIDs, missing
recovery identities or unsuccessful shutdown. It does not signal WGAN-GP.
Wait for a generation boundary if practical to reduce lost in-flight work;
completed and committed masks do not need to be recomputed. These are local
backups on delta, not protection against loss of the entire disk.

### WGAN-GP isolated performance experiments

The V6.5.51 production path remains the default. The experimental performance
candidates are available only through the isolated comparison harness; they are
not production CLI/configuration options and must not be used to publish or
migrate production artifacts. See [WGAN-GP performance experiments](docs/WGANGP-performance-experiments.md)
for the comparison commands, limits, and release gates.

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

You must have Python 3, Pip, and the `venv` module installed.

#### Linux

``` bash
sudo apt install python3 python3-pip python3-venv -y
```

#### macOS

``` bash
brew install python3
```

#### Windows

If you do not have Chocolatey installed, you can install it by running the following command in an **elevated PowerShell (Run as Administrator)**:

```powershell
Set-ExecutionPolicy Bypass -Scope Process -Force; [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.ServicePointManager]::SecurityProtocol -bor 3072; iex ((New-Object System.Net.WebClient).DownloadString('https://community.chocolatey.org/install.ps1'))
```

Once Chocolatey is installed, you can install Python using:

``` bash
choco install python3
```

Or download the installer from the official website [here](https://www.python.org/downloads/windows/) and follow the installation instructions provided there. Make sure to check the option "Add Python to PATH" during installation ans restart your terminal/computer.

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

   This command creates the project virtual environment in `venv/`, installs the pinned Python dependencies in that environment, and automatically provisions and checks Chromium for table-image exports. Every existing Make execution target uses this dependency setup; no separate `playwright install chromium` command is required.

   **Automatic table-image setup (Linux, macOS and Windows):** the shared renderer uses the active virtual environment's interpreter and stores Playwright-managed browser binaries in `venv/playwright-browsers/`. A real headless screenshot verifies the installed revision before an experiment starts. If it is missing or incompatible, the setup installs the matching Chromium version. Concurrent experiments serialize browser installation with a file lock. On Linux, missing system libraries are installed when the process has root or non-interactive sudo access. No password prompt is attempted by detached jobs.

   When a browser download or system-library installation is restricted, a working system Chromium/Chrome/Edge is tried; otherwise the verified browser-free PNG renderer preserves the displayed table values, headers and row striping (CSS-specific styling may differ). If a browser stops working during a run, the exporter automatically switches to the browser-free renderer. The PNG is validated and atomically replaces its destination only after successful rendering. CSV/model generation and experiment settings are unchanged.

   Direct invocations such as `venv/bin/python pca.py` (Windows: `venv\Scripts\python.exe pca.py`) also check rendering before computation; imported exporters check lazily. For supported operating systems and browser networking requirements, see [Playwright's browser documentation](https://playwright.dev/python/docs/browsers). Browser setup cannot bypass network restrictions, administrator policy, insufficient disk space or unsupported operating systems. Other project dependencies retain their existing platform requirements.

   The rendering setup can be independently verified using `venv/bin/python -m utils.table_images` (Windows: `venv\Scripts\python.exe -m utils.table_images`). Regression tests run with `venv/bin/python -m unittest discover -s tests -p test_table_images.py -v`. The portability workflow checks managed Chromium installation and PNG exports in clean Linux, macOS and Windows virtual environments.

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

Useful `stacking.py` CLI controls include `--combined-files`, `--separate-files`, `--both`, `--feature-sets full,pca,rfe,ga,extra_trees`, `--enable-hyperparameters`, `--disable-hyperparameters`, `--enable-automl`, `--disable-automl`, `--enable-stacking`, `--disable-stacking`, `--experiment-runs`, `--rerun-cached-experiments`, `--skip-combination`, `--only-combination`, and `--disable-explainability`.

Large compatible sequential augmented Random Forest fits can store completed trees in a self-contained ZIP64 artifact while retaining the existing `.joblib` filename. These artifacts are intentionally not direct `joblib.load` files; production consumers must use `utils.stacking.disk_forest.load_classifier_bundle`, which also remains compatible with legacy joblib bundles. Set `stacking.memory_management.disk_forest_min_train_nbytes` to a negative value to disable this storage mode.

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

## License

### Apache License 2.0

This project is licensed under the [Apache License 2.0](LICENSE).
