<div align="center">

# [DDoS-Detector - Results.](https://github.com/BrenoFariasdaSilva/DDoS-Detector)

</div>

This document summarizes the experiment artifacts inspected on **December 14, 2026**. The primary benchmark contains 484 distinct recorded individual-classifier configurations across five numbered CICDDoS2019 `01-12` combined-files runs. The grid is incomplete. Results from single-file, binary, one-vs-rest, feature-selection, hyperparameter-search, and ensemble experiments are not pooled into the headline multi-class ranking.

For a fresh inventory, [inspect CICDDoS2019 and LATAM DDoS IoT](docs/ablation/README.md#inspect-cicddos2019-and-latam-ddos-iot)
without retraining. The command reads your current result directories.
The measurements below remain tied to the dated snapshot.

For current evidence, run `make ablation` and `make ablation-verify`.
Follow each dataset's `ablation/current.json` to its immutable generation.
Read `Run_Coverage` and `Missing_Experiments` before interpreting
`Effects`. A missing comparison supplies no estimate. A positive signed
difference favors the candidate only for higher-is-better metrics. Verify
the matching grade and evaluation population for each pair.

The combined report records compatibility and eligibility separately.
Check `CD18_Compatibility` and `Scientific_Eligibility` before comparing
datasets. Repeated runs within one source do not increase the count of
independent sources. The [performance measurements](docs/ablation/benchmarks.md)
describe analysis costs on a later inventory and leave the historical
classifier rankings below unchanged.

## Table of Contents

- [CICDDoS2019 Dataset Results](#cicddos2019-results)
  - [Evaluation Context](#evaluation-context)
  - [Feature-Selection Results](#feature-selection-results)
  - [Multi-Class Stacking Results Across Five Runs](#multi-class-stacking-results-across-five-runs)
  - [Hyperparameter Optimization Artifact](#hyperparameter-optimization-artifact)
  - [Current Code-Backed Interpretation](#current-code-backed-interpretation)
  - [Reproducibility Notes](#reproducibility-notes)
- [LATAM DDoS IoT Dataset — Preparation Results](#latam-ddos-iot-preparation-results)

<a id="cicddos2019-results"></a>

## CICDDoS2019 Dataset Results

### Evaluation Context

The primary evidence is the dataset-local Stacking cache family:

```text
Stacking/Cache_Results/Cache-Datasets_CICDDoS2019_01_12-Stacking_Classifiers_Results_Run_N.csv
N = 1, 2, 3, 4, 5
```

The primary CSVs were counted once per run. Backup CSVs, exported final tables, dashboard events and aggregate reports were excluded from the observation count. Each recorded configuration is identified by run, execution/experiment mode, augmentation ratio, feature representation, classifier and hyperparameter mode. All 484 records are unique at this scope and match eligible configuration identities in the available Run 1 plan when compared without the run number. This is a snapshot of recorded results, not a fresh execution or independent verification of predictions.

| Run | Primary rows | SHA-256 of inspected primary CSV |
| ---: | ---: | --- |
| 1 | 178 | `5a23c4c21a6d2348a80bc9eea04ff2bc1f193ce3786eb5de7711b91b3942c2d9` |
| 2 | 95 | `cb3db007edabe13de8a1ab22f1c603b6573997c0639f7a2d0b962071a2f9770d` |
| 3 | 99 | `6daa712b8fcdc9e54eb74bff32499eaf1f35d69580010eb3dad6a40d307800d3` |
| 4 | 99 | `e5d61a9634859089308f55755f4905f82ef1cee29c9ed9aa71bea0db3d2e1db5` |
| 5 | 13 | `6fa5d763f158586a3734e07a21b9b9a0bcdc78967a251f2374f519bb0e836577` |

The snapshot uses the fixed 40-column cache schema (version 2), as defined in [cache_schema.py](utils/stacking/cache_schema.py):

```text
experiment_id, experiment_run, experiment_mode, execution_mode, data_source,
dataset, attack_types_combined, augmentation_ratio, feature_selection_enabled,
hyperparameters_enabled, data_augmentation_enabled, hyperparameter_mode,
feature_set, classifier_type, model_name, model, exported_model_filename,
n_features, n_samples_train, n_samples_test, accuracy, weighted_precision,
weighted_recall, weighted_f1_score, macro_f1_score, per_class_f1_scores, fpr,
fnr, elapsed_time_s, preprocessing_time_s, feature_selection_time_s,
hyperparameter_optimization_time_s, training_time_s, inference_time_s,
cv_method, rfe_ranking, hyperparameters, features_list, Hardware,
cache_schema_version
```

| Field | Value |
| --- | --- |
| Dataset identity | `Datasets/CICDDoS2019/01-12/` |
| Execution mode | `combined_files` |
| Experiment modes | `original_only` (405 rows); `original_training_augmented_training` (79 rows) |
| Data sources | `Original Combined Files`, `TrainingAugmented@25%_CombinedFiles`, `TrainingAugmented@50%_CombinedFiles` |
| Class labels | BENIGN, DrDoS_DNS, DrDoS_LDAP, DrDoS_MSSQL, DrDoS_NTP, DrDoS_NetBIOS, DrDoS_SNMP, DrDoS_SSDP, DrDoS_UDP, Syn, TFTP, UDP-lag, WebDDoS |
| Original training samples | 38,959,900 for most rows; 38,959,823 for LSTM |
| Original test samples | 9,739,976 for most rows; 9,739,899 for LSTM |
| Recorded training samples at 25% | 48,699,875 for most rows; 48,699,791 for LSTM |
| Recorded training samples at 50% | 58,439,850 (11 non-LSTM rows) |
| Feature representations | Full (68), PCA (48 components), GA (20), RFE (10), Extra Trees (20) |
| Classifier rows | 484 `Individual`; no SVM, stacking meta-classifier or AutoML rows in this snapshot |
| Hyperparameter modes | 326 default; 158 optimized |
| Macro and per-class F1 availability | 415 observations have recorded macro and per-class F1; 69 do not |

Reported weighted precision, recall, and F1 use class support as weights; macro F1 is the unweighted mean across classes. Multi-class FPR and FNR use support-weighted one-vs-rest aggregation in the [evaluation code](utils/stacking/evaluation_metrics.py), not the FPR/FNR of a binary benign-versus-attack detector. A dash denotes an unrecorded value, not zero. Scores are displayed to six decimal places in the tables; rankings and summary statistics use the original stored precision.

#### Experiment coverage

The available Run 1 producer plan and December 14 execution log describe 550 canonical configurations per run: five representations, 14 default and eight optimized classifier configurations per representation, and five augmentation ratios (0%, 25%, 50%, 75%, 100%). The active skip expression excluded 55 per run, leaving 495 eligible (99 per ratio). It excluded all SVM configurations, Random Forest with Extra Trees, Gradient Boosting with PCA, and LSTM with Full or PCA; optimized variants of the five deep-learning classifiers were not present in the canonical grid. Exclusions are scheduling decisions, not failed classifier scores.

| Run | 0% | 25% | 50% | 75% | 100% | Recorded | Pending* | Coverage* | Denominator status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 99 | 68 | 11 | 0 | 0 | 178 | 317 | 35.96% | Log-reconciled |
| 2 | 95 | 0 | 0 | 0 | 0 | 95 | 400 | 19.19% | Log-reconciled |
| 3 | 99 | 0 | 0 | 0 | 0 | 99 | 396 | 20.00% | Projected against Run 1 plan |
| 4 | 99 | 0 | 0 | 0 | 0 | 99 | 396 | 20.00% | Projected against Run 1 plan |
| 5 | 13 | 0 | 0 | 0 | 0 | 13 | 482 | 2.63% | Projected against Run 1 plan |
| Total | 405 | 68 | 11 | 0 | 0 | 484 | 1991 | 19.56% | Mixed evidence; projected total |

\* Pending counts and coverage percentages for Runs 1–2 were reconciled by the December 14 log: 273 recovered, 717 pending, 990 eligible (27.58%; 1,100 canonical, 110 skipped). The attempt completed no new evaluation: the coordinator refused Run 1 for memory capacity and cancelled Run 2. For Runs 3–5, only the primary cache and the Run 1 plan were available; the 495 denominator is a **projection** assuming the same grid and exclusions, not a separately reconciled producer plan. Under that assumption, the aggregate is 2,750 canonical, 275 excluded, 2,475 eligible, 484 recorded (19.56%), and 1,991 pending.

Original-only coverage is 405/495 (81.82%) across the five runs under that assumption; augmented coverage is 79/1,980 (3.99%). Runs 1, 3 and 4 contain all 99 original-only identities in the reference plan; Run 2 lacks four XGBoost configurations (GA and RFE default, PCA default and optimized). Run 5 contains 13 default RFE configurations. There are no recorded 75% or 100% augmented evaluations.

Substantial training costs, shared university computing resources and interrupted jobs limit experiment completion. The recovery log predates the memory-admission correction; it does not show that the corrected scheduler completed a production-scale fit.

### Feature-Selection Results

Historical selector artifacts retained from the previous documentation snapshot (not newly audited in the December 14 cache snapshot):

```text
Feature_Analysis/Genetic_Algorithm/Genetic_Algorithm_Results.csv
Feature_Analysis/RFE/RFE_Run_Results.csv
Feature_Analysis/PCA/PCA_Results.csv
Feature_Analysis/Extra_Trees/Extra_Trees_Results.csv
```

#### Feature-Selection Summary

| Method | Result Identity | Selected Representation | Test F1-Score | Test Accuracy | Test Precision | Test Recall | Test FPR | Test FNR | Runtime Fields |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Full | No reduction in `stacking.py` | 68 features in the current combined-files cache | Reported in stacking table | Reported in stacking table | Reported in stacking table | Reported in stacking table | Reported in stacking table | Reported in stacking table | Per recorded classifier |
| PCA | Best available sweep rows tie on rounded F1 | 8, 16, 24, 32, 48, 64 components | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.0104 to 0.0253 | 0.0000 | Feature extraction 3.38-4.14s; training 767.85-3340.42s; testing 78.69-81.34s |
| RFE | Single exported RFE result | 10 selected features | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.0014 | 0.0000 | Training 360s; testing 6s |
| Genetic Algorithm | Single exported best row | 20 selected features; 67-feature union across runs | 0.999997963 | 0.999997964 | 0.999997964 | 0.999997964 | 0.000000 | 0.002980626 | Feature extraction 1.54s; training 224.93s; testing 1.28s |
| Extra Trees | Ranked Extra-Trees-20 result | 20 selected features | 0.999997963 | 0.999997964 | 0.999997964 | 0.999997964 | 0.002978590 | 0.000002036 | Feature extraction 160s; training 160s; testing 3s; elapsed 3764s |

The retained feature-analysis metrics above are selector/evaluator artifacts for `DrDoS_DNS.csv`; they are not used as multi-class headline classifier results. They do not imply that the selected masks or PCA components were independently fitted for every current run.

#### Genetic Algorithm

Source row: `tool = Genetic Algorithm`, `run_index = best`, `model = RandomForestClassifier`, `cv_method = StratifiedKFold(n_splits=10)`, `train_test_split = 80%/20%`, `scaling = StandardScaler`.

Selected features:

```text
source port, destination port, total backward packets,
total length of bwd packets, fwd packet length mean,
bwd packet length max, bwd packet length min, flow iat min,
fwd iat total, bwd iat total, bwd iat mean, bwd iat std,
bwd packets/s, rst flag count, ack flag count, subflow bwd bytes,
init_win_bytes_backward, idle mean, idle max, inbound
```

#### RFE

Source row: `tool = RFE`, `model = Random Forest`, `cv_method = StratifiedKFold(n_splits=10)`, `train_test_split = test_size=0.2`, `scaling = standard`.

Selected features:

```text
Source Port, Destination Port, Protocol, Total Backward Packets,
Flow Bytes/s, Bwd Header Length, Bwd Packets/s, Subflow Bwd Packets,
Init_Win_bytes_forward, Inbound
```

The RFE CSV also stores a 70-entry ranking list. Top ranking entries include Source Port, Destination Port, Flow Bytes/s, Bwd Packets/s, Subflow Bwd Packets, Init_Win_bytes_forward, Inbound, Protocol, and Bwd Header Length.

#### PCA

Source rows: `tool = PCA`, `model = Random Forest`, `cv_method = StratifiedKFold(n_splits=10)`, `train_test_split = 80/20 split`, `scaling = StandardScaler`.

| Components | Explained Variance | CV F1-Score | Test F1-Score | Test FPR | Test FNR | Training Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.6227 | 0.9999 | 0.9999 | 0.0253 | 0.0000 | 767.85 |
| 16 | 0.8159 | 0.9999 | 0.9999 | 0.0163 | 0.0000 | 1501.27 |
| 24 | 0.9266 | 0.9999 | 0.9999 | 0.0149 | 0.0000 | 1638.52 |
| 32 | 0.9854 | 0.9999 | 0.9999 | 0.0119 | 0.0000 | 2039.12 |
| 48 | 0.9999 | 0.9999 | 0.9999 | 0.0104 | 0.0000 | 2688.14 |
| 64 | 0.9999 | 0.9999 | 0.9999 | 0.0134 | 0.0000 | 3340.42 |

`stacking.py` selects the best PCA component count from `PCA_Results.csv` and applies a PCA transformer for the `PCA Components` feature set.

#### Extra Trees

Source row: `tool = Extra Trees`, `run_index = ranked`, `model = ExtraTreesClassifier`, `cv_method = StratifiedKFold(n_splits=10)`, `train_test_split = 80%/20%`, `scaling = none`, `n_estimators = 200`, `random_state = 42`, `n_jobs = 1`.

The file contains 70 ranked eligible features; 20 are selected.

| Rank | Feature | Importance |
| ---: | --- | ---: |
| 1 | Inbound | 0.206429 |
| 2 | Source Port | 0.137152 |
| 3 | Protocol | 0.078087 |
| 4 | URG Flag Count | 0.076847 |
| 5 | min_seg_size_forward | 0.041661 |
| 6 | Destination Port | 0.035838 |
| 7 | Down/Up Ratio | 0.033814 |
| 8 | Fwd Packet Length Min | 0.026007 |
| 9 | Min Packet Length | 0.020519 |
| 10 | Init_Win_bytes_forward | 0.019823 |

All selected Extra Trees features:

```text
Inbound, Source Port, Protocol, URG Flag Count, min_seg_size_forward,
Destination Port, Down/Up Ratio, Fwd Packet Length Min, Min Packet Length,
Init_Win_bytes_forward, CWE Flag Count, Bwd Packet Length Min,
ACK Flag Count, Fwd PSH Flags, Subflow Bwd Packets,
Avg Bwd Segment Size, Fwd Packet Length Mean, RST Flag Count,
Avg Fwd Segment Size, Bwd Packet Length Max
```

<a id="multi-class-stacking-run-1-results"></a>

### Multi-Class Stacking Results Across Five Runs

#### Leading configurations

The maximum weighted F1 and maximum accuracy are different observations. The highest weighted F1 is **0.898812** (89.8812%), achieved by default LSTM with RFE in Run 2 without augmentation. Its own accuracy is 0.908844. The maximum accuracy is **0.910113** (91.0113%), achieved by default LSTM with RFE at 25% augmentation in Run 1; its own weighted F1 is 0.896183.

| Criterion | Run | Feature Set | Classifier | Hyperparameters | Aug. | Weighted F1 | Accuracy | Macro F1 | Weighted Precision | Weighted Recall | FPR | FNR | Features | Elapsed (s) |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Highest weighted F1 | 2 | RFE Features | LSTM | Default | 0% | 0.898812 | 0.908844 | — | 0.908394 | 0.908844 | 0.007189 | 0.091156 | 10 | 1,257 |
| Highest accuracy | 1 | RFE Features | LSTM | Default | 25% | 0.896183 | 0.910113 | 0.748012 | 0.912316 | 0.910113 | 0.007307 | 0.089887 | 10 | 2,005 |
| Highest recorded macro F1 | 4 | GA Features | LSTM | Default | 0% | 0.891091 | 0.901061 | 0.786277 | 0.904560 | 0.901061 | 0.007394 | 0.098939 | 20 | 1,277 |
| Highest optimized weighted F1 | 3 | Full Features | Random Forest | Optimized | 0% | 0.876161 | 0.889397 | 0.741196 | 0.889968 | 0.889397 | 0.009622 | 0.110603 | 68 | 3,015 |

The previous documented original-only Run 1 maximum was 0.894754 weighted F1 and 0.907271 accuracy (LSTM, RFE, default). The current maxima improve those values by approximately 0.4058 and 0.2842 percentage points, respectively. The records are not a matched between-version benchmark or evidence of superiority over the literature. The best observed macro F1 is 0.786277, with default LSTM and GA in Run 4; 69 records have no macro F1 value. The optimized-hyperparameter leader by weighted F1 is Random Forest with Full Features in Run 3 without augmentation (0.876161 F1 and 0.889397 accuracy).

<a id="top-multi-class-results-by-f1-score"></a>

#### Top Multi-Class Results By Weighted F1-Score

| Rank | Run | Feature Set | Classifier | Hyperparameters | Aug. | Weighted F1 | Accuracy | Macro F1 | Weighted Precision | Weighted Recall | FPR | FNR | Features | Elapsed (s) |
| ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | RFE Features | LSTM | Default | 0% | 0.898812 | 0.908844 | — | 0.908394 | 0.908844 | 0.007189 | 0.091156 | 10 | 1,257 |
| 2 | 1 | GA Features | LSTM | Default | 25% | 0.896412 | 0.907722 | 0.780988 | 0.911023 | 0.907722 | 0.006983 | 0.092278 | 20 | 2,378 |
| 3 | 3 | RFE Features | LSTM | Default | 0% | 0.896323 | 0.907680 | 0.759692 | 0.908737 | 0.907680 | 0.007095 | 0.092320 | 10 | 2,982 |
| 4 | 1 | RFE Features | LSTM | Default | 25% | 0.896183 | 0.910113 | 0.748012 | 0.912316 | 0.910113 | 0.007307 | 0.089887 | 10 | 2,005 |
| 5 | 5 | RFE Features | LSTM | Default | 0% | 0.896182 | 0.908332 | 0.748600 | 0.908984 | 0.908332 | 0.007324 | 0.091668 | 10 | 1,906 |
| 6 | 1 | RFE Features | LSTM | Default | 0% | 0.894754 | 0.907271 | 0.738128 | 0.909585 | 0.907271 | 0.007285 | 0.092729 | 10 | 9,952 |
| 7 | 4 | RFE Features | LSTM | Default | 0% | 0.893993 | 0.906953 | 0.743676 | 0.909016 | 0.906953 | 0.007419 | 0.093047 | 10 | 758 |
| 8 | 4 | GA Features | LSTM | Default | 0% | 0.891091 | 0.901061 | 0.786277 | 0.904560 | 0.901061 | 0.007394 | 0.098939 | 20 | 1,277 |
| 9 | 1 | GA Features | LSTM | Default | 0% | 0.890487 | 0.899561 | — | 0.902714 | 0.899561 | 0.007567 | 0.100439 | 20 | 584 |
| 10 | 3 | GA Features | LSTM | Default | 0% | 0.888480 | 0.899091 | 0.775498 | 0.905886 | 0.899091 | 0.007382 | 0.100909 | 20 | 650 |

#### Best Result By Feature Set And Hyperparameter Mode

The best recorded row in each representation/hyperparameter group, selected by weighted F1 over all available runs and ratios:

| Run | Feature Set | Classifier | Hyperparameters | Aug. | Weighted F1 | Accuracy | Macro F1 | Weighted Precision | Weighted Recall | FPR | FNR | Features | Elapsed (s) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | RFE Features | LSTM | Default | 0% | 0.898812 | 0.908844 | — | 0.908394 | 0.908844 | 0.007189 | 0.091156 | 10 | 1,257 |
| 1 | GA Features | LSTM | Default | 25% | 0.896412 | 0.907722 | 0.780988 | 0.911023 | 0.907722 | 0.006983 | 0.092278 | 20 | 2,378 |
| 2 | Extra Trees Features | LSTM | Default | 0% | 0.882885 | 0.892640 | — | 0.897303 | 0.892640 | 0.008229 | 0.107360 | 20 | 1,275 |
| 3 | Full Features | Random Forest | Default | 0% | 0.877751 | 0.882253 | 0.746964 | 0.877833 | 0.882253 | 0.009823 | 0.117747 | 68 | 9,992 |
| 3 | Full Features | Random Forest | Optimized | 0% | 0.876161 | 0.889397 | 0.741196 | 0.889968 | 0.889397 | 0.009622 | 0.110603 | 68 | 3,015 |
| 2 | PCA Components | Random Forest | Default | 0% | 0.865013 | 0.870429 | — | 0.864288 | 0.870429 | 0.011262 | 0.129571 | 48 | 120,954 |
| 2 | PCA Components | KNN | Optimized | 0% | 0.858529 | 0.864072 | — | 0.857992 | 0.864072 | 0.013478 | 0.135928 | 48 | 34,382 |
| 4 | GA Features | Random Forest | Optimized | 0% | 0.852688 | 0.874693 | 0.686524 | 0.877756 | 0.874693 | 0.011226 | 0.125307 | 20 | 2,644 |
| 2 | RFE Features | Random Forest | Optimized | 0% | 0.838256 | 0.864052 | 0.652615 | 0.867926 | 0.864052 | 0.012646 | 0.135948 | 10 | 3,241 |
| 4 | Extra Trees Features | LightGBM | Optimized | 0% | 0.820187 | 0.842049 | 0.638701 | 0.853900 | 0.842049 | 0.015028 | 0.157951 | 20 | 1,575 |

#### Best Result By Classifier

The best recorded row for each observed classifier, selected by weighted F1:

| Run | Feature Set | Classifier | Hyperparameters | Aug. | Weighted F1 | Accuracy | Macro F1 | Weighted Precision | Weighted Recall | FPR | FNR | Features | Elapsed (s) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | RFE Features | LSTM | Default | 0% | 0.898812 | 0.908844 | — | 0.908394 | 0.908844 | 0.007189 | 0.091156 | 10 | 1,257 |
| 3 | Full Features | Random Forest | Default | 0% | 0.877751 | 0.882253 | 0.746964 | 0.877833 | 0.882253 | 0.009823 | 0.117747 | 68 | 9,992 |
| 2 | Full Features | XGBoost | Optimized | 0% | 0.874839 | 0.888183 | 0.751348 | 0.888850 | 0.888183 | 0.009847 | 0.111817 | 68 | 8,847 |
| 3 | Full Features | LightGBM | Optimized | 0% | 0.868664 | 0.885625 | 0.716266 | 0.887449 | 0.885625 | 0.010544 | 0.114375 | 68 | 3,417 |
| 3 | Full Features | Gradient Boosting | Default | 0% | 0.868544 | 0.884649 | 0.704634 | 0.884924 | 0.884649 | 0.009928 | 0.115351 | 68 | 160,900 |
| 2 | Full Features | KNN | Optimized | 0% | 0.858530 | 0.864073 | 0.732952 | 0.857994 | 0.864073 | 0.013478 | 0.135927 | 68 | 41,232 |
| 1 | Full Features | MLP (Neural Net) | Default | 0% | 0.852958 | 0.867243 | 0.695104 | 0.866822 | 0.867243 | 0.012304 | 0.132757 | 68 | 1,803 |
| 1 | PCA Components | Tabular ResNet | Default | 25% | 0.845517 | 0.871479 | 0.682347 | 0.871007 | 0.871479 | 0.011974 | 0.128521 | 48 | 510 |
| 1 | Full Features | FT-Transformer | Default | 50% | 0.843904 | 0.872091 | 0.679524 | 0.871582 | 0.872091 | 0.011620 | 0.127909 | 68 | 8,446 |
| 3 | Full Features | AutoEncoder | Default | 0% | 0.836826 | 0.866886 | 0.670304 | 0.869672 | 0.866886 | 0.013118 | 0.133114 | 68 | 510 |
| 1 | PCA Components | Logistic Regression | Default | 25% | 0.714665 | 0.748262 | 0.575227 | 0.716407 | 0.748262 | 0.064444 | 0.251738 | 48 | 7,175 |
| 4 | PCA Components | ResNet18 | Default | 0% | 0.679300 | 0.684465 | 0.609929 | 0.811087 | 0.684465 | 0.031308 | 0.315535 | 48 | 1,582 |
| 3 | GA Features | Nearest Centroid | Optimized | 0% | 0.632570 | 0.627695 | 0.469321 | 0.656510 | 0.627695 | 0.040564 | 0.372305 | 20 | 17 |

These rankings mix unequal run and augmentation coverage. They describe the available rows, not a controlled ranking of classifier, representation or optimization effects over the complete grid.

#### Repeated original-only LSTM with RFE

One configuration already has results in all five numbered runs: LSTM with ten RFE-selected attributes, default hyperparameters and 0% augmentation.

| Run | Weighted F1 | Accuracy | Macro F1 | FPR | FNR | Elapsed (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.894754 | 0.907271 | 0.738128 | 0.007285 | 0.092729 | 9,952 |
| 2 | 0.898812 | 0.908844 | — | 0.007189 | 0.091156 | 1,257 |
| 3 | 0.896323 | 0.907680 | 0.759692 | 0.007095 | 0.092320 | 2,982 |
| 4 | 0.893993 | 0.906953 | 0.743676 | 0.007419 | 0.093047 | 758 |
| 5 | 0.896182 | 0.908332 | 0.748600 | 0.007324 | 0.091668 | 1,906 |

| Metric | n | Mean | Sample SD | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weighted F1 | 5 | 0.896013 | 0.001845 | 0.893993 | 0.898812 |
| Accuracy | 5 | 0.907816 | 0.000772 | 0.906953 | 0.908844 |
| Macro F1 | 4 | 0.747524 | 0.009171 | 0.738128 | 0.759692 |

The table reports descriptive sample statistics on the [0, 1] score scale, with available-case aggregation for macro F1. It does not establish independent test populations, identical selected attributes or statistically significant differences. The lower macro F1 relative to weighted F1 motivates class-level analysis.

#### Training augmentation comparisons

All available 25% and 50% observations come from Run 1. The ratios describe synthetic additions relative to original training rows, not percentages of the final training set. Stacking adds selected synthetic rows to training and evaluates against original held-out data. The WGAN-GP generator itself must receive appropriately isolated training data; these historical cache records alone cannot establish generator-training provenance, split membership, or the fitted PCA basis.

| Aug. | Rows | Highest weighted F1 configuration | Weighted F1 | Highest accuracy configuration | Accuracy |
| --- | ---: | --- | ---: | --- | ---: |
| 0% | 405 | Run 2; RFE Features; LSTM; Default; 0% | 0.898812 | Run 2; RFE Features; LSTM; Default; 0% | 0.908844 |
| 25% | 68 | Run 1; GA Features; LSTM; Default; 25% | 0.896412 | Run 1; RFE Features; LSTM; Default; 25% | 0.910113 |
| 50% | 11 | Run 1; Full Features; Random Forest; Default; 50% | 0.876272 | Run 1; Full Features; XGBoost; Default; 50% | 0.885530 |

At 25%, the following within-Run-1 comparisons match feature representation, classifier, hyperparameter mode, number of attributes and recorded test sample count. Positive values favor augmentation. Deltas are **percentage points** (pp), not relative percent changes.

| Representation | Pairs | Mean Δ weighted F1 (pp) | Mean Δ accuracy (pp) | F1 improved | F1 declined | Equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Features | 19 | +0.589 | +0.582 | 4 | 13 | 2 |
| PCA Components | 11 | -0.552 | -0.707 | 3 | 7 | 1 |
| GA Features | 13 | +4.238 | +4.475 | 7 | 5 | 1 |
| RFE Features | 13 | -2.940 | -3.244 | 4 | 9 | 0 |
| Extra Trees Features | 12 | -7.135 | -6.019 | 4 | 7 | 1 |
| Total | 68 | -0.936 | -0.779 | 22 | 41 | 5 |

| Ratio | Pairs | Mean Δ weighted F1 (pp) | Mean Δ accuracy (pp) | F1 improved | F1 declined | Equal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 68 | -0.936 | -0.779 | 22 | 41 | 5 |
| 50% | 11 | +0.771 | +0.863 | 4 | 6 | 1 |

The positive mean for GA is strongly influenced by a single default Gradient Boosting observation with original weighted F1 near 0.000178; that baseline warrants investigation rather than attribution of the mean gain to augmentation. LSTM with GA improved from 0.890487 to 0.896412 (+0.5925 pp using stored precision); LSTM with RFE improved from 0.894754 to 0.896183 (+0.1429 pp). At 50% all 11 pairs use Full Features.

A narrower comparison also requires exact recorded `features_list`, `hyperparameters`, `attack_types_combined`, and `cv_method` equality:

| Ratio | Matching recorded fields | Mean Δ weighted F1 (pp) |
| --- | ---: | ---: |
| 25% | 44 | -1.416 |
| 50% | 7 | -0.956 |

Even this subset is metadata-limited, not proof of identical splits, seeds, estimator internals or synthetic provenance. The direction of the 50% mean depends on the matching rule; it is too early to recommend an augmentation ratio or claim an overall benefit. Use the [Data Augmentation Comparison dashboard](DASHBOARDS.md#data-augmentation-comparison) for the current audited pairing rules and conflict/unmatched-record review.

#### Observed computational cost

The longest recorded elapsed time is 300,362 s (~83.43 h), for optimized Gradient Boosting with Full Features in original-only Run 1. Default Gradient Boosting with Full Features at 25% in Run 1 took 184,401 s (~51.22 h). These are historical `elapsed_time_s` values, not isolated fitting time or a forecast for pending experiments. Resource contention, hardware, preprocessing, estimator-specific work, and phase boundaries can vary across records.

### Hyperparameter Optimization Artifact

The external hyperparameter-optimization artifact recorded in the earlier documentation snapshot was (historical context, not newly audited here):

```text
Classifiers_Hyperparameters/Hyperparameter_Optimization_Results.csv
```

It contains 8 rows for GA-selected features (`n_features = 29`) and these optimized model identities: Random Forest, XGBoost, KNN, Gradient Boosting, LightGBM, MLP (Neural Net), Logistic Regression, and Nearest Centroid. SVM is supported by the code/config but was not present in this inspected result file.

| Model | Best CV F1-Score | Accuracy | Precision | Recall | False Positive Rate | False Negative Rate | Runtime (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 25.52 |
| XGBoost | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0006 | 0.0006 | 10.16 |
| KNN | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 9720.66 |
| Gradient Boosting | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 961.16 |
| LightGBM | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 5.33 |
| MLP (Neural Net) | 0.9999 | 0.9999 | 0.9999 | 0.9999 | 0.0347 | 0.0347 | 194.18 |
| Logistic Regression | 0.9997 | 0.9998 | 0.9997 | 0.9998 | 0.1169 | 0.1169 | 14.09 |
| Nearest Centroid | 0.9997 | 0.9997 | 0.9997 | 0.9997 | 0.0722 | 0.0722 | 3.28 |

These historical search results are not included in the current multi-class classifier ranking.

### Current Code-Backed Interpretation

- `stacking.py` supports both separate-file evaluation and combined-files multi-class evaluation. The five inspected CICDDoS2019 caches are combined-files multi-class only.
- The optional `StackingClassifier` and AutoML are supported, but all 484 observations here have `classifier_type = Individual`. The module name is not evidence that a meta-classifier was evaluated.
- `stacking.py` supports Full, PCA, RFE, GA, Extra Trees, and explicit feature sets. Feature modes are included only when enabled and backed by usable artifacts, except Full and explicit features.
- Default hyperparameters use applicable source/config defaults; optimized configurations use matched external search artifacts where available. Compare stored estimator settings, not labels alone.
- The current Stacking augmentation mode adds selected synthetic rows to training, not to the held-out test set. The separate generator must be given an isolated training source to establish a training-only generation protocol. Historical result records alone do not establish that isolation.
- The ordinary individual-classifier grid fits on training data and evaluates on the original holdout. The recorded `cv_method` does not imply that every classification row represents a fresh full cross-validation evaluation. Standalone feature selection, hyperparameter search and optional stacking/AutoML have separate validation procedures.
- Hyperparameter/selector artifacts and historical test-set-based PCA component selection can affect selection bias. Confirm selector, generator and search provenance before making nested-validation or cross-dataset generalization claims.

### Reproducibility Notes

- README.md and this file report the same dated primary-cache snapshot and distinguish highest weighted F1 from highest accuracy.
- Use the five primary cache files under the dataset output directory, not backup copies or final/aggregate CSVs. The source identities and digests above identify the snapshot; no private absolute paths are necessary.
- The Run 1 plan and December 14 log substantiate the current recovery/skip counts for Runs 1 and 2; obtain compatible per-run plans or a new recovery inspection before claiming exact completion for Runs 3–5.
- Sort by stored weighted F1 descending, then accuracy descending; display six decimal places and preserve missing values. Do not impute unavailable macro or per-class F1.
- The current and historical selector and HPO artifacts, and the LATAM preparation records, describe different scopes. Do not pool binary, single-file, one-vs-rest, selector, search, or preparatory scores into the multi-class benchmark.
- Compare identical scientific settings and verify the actual training/test partitions, feature selections, synthetic generator inputs and software/hardware conditions before statistical inference. See the [Methodology Comparison dashboard](DASHBOARDS.md#methodology-comparison) for richer evidence-qualified analysis.

<a id="latam-ddos-iot-preparation-results"></a>

## LATAM DDoS IoT Dataset — Preparation Results

The [LATAM DDoS IoT Dataset](https://ieee-dataport.org/documents/latam-ddos-iot-dataset) is being prepared for a separate evaluation. The available artifacts describe `balanced_dataset_ddos.csv` with 2,369,649 records, 15 predictors, and two labels (0 and 1). They are **preparatory artifacts**, not completed downstream Stacking experiments; their binary scores are not directly comparable to the 13-class CICDDoS2019 benchmark.

| Preparation step | Recorded result | Status |
| --- | --- | --- |
| PCA | 8 components: explained variance 0.999812; held-out F1 0.996999. 15 components: held-out F1 0.996716. | Selector artifacts available |
| RFE | 10 attributes; CV F1 0.998281; held-out F1 0.998222. | Selector artifact available |
| Extra Trees | 10 of 15 attributes; CV F1 0.996374; held-out F1 0.996343. | Ranked selector artifact available |
| Genetic Algorithm | Five search histories; latest recorded internal best F1 values range from 0.998767 to 0.998818. | Search histories, not completed downstream evaluations |
| Hyperparameter optimization | 197/324 cached Random Forest configurations (60.80%); best 10-fold CV F1 0.998919. | Partial Random Forest search; other model completion not established |
| WGAN-GP | 2,369,649 synthetic rows (100% of original row count); 60 epochs, batch size 256, 5 critic iterations, gradient penalty 10, latent dimension 100. | Generation reported complete; validation report accepted, with 0 invalid values and no rejected classes |
| Final classifier evaluation | No Stacking grid result in the supplied LATAM artifacts. | Pending |

The WGAN-GP result records 86,646 s of training and 794 s of generation. The reported quality checks do not prove downstream utility or that the generator had access only to a training partition. Source artifacts: dataset-local `Feature_Analysis/` selector CSVs and GA histories, `Hyperparameter_Optimization/Cache_HPO_v1/` (trial records and grid identity), and `Data_Augmentation/data_augmentation_results.csv` with the generated-sample quality/provenance JSON files.

See [Local Zenodo result bundles](docs/zenodo.md) for packaging and verified restoration.
