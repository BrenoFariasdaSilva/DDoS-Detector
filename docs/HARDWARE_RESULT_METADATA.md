# Hardware provenance in result reports

The common host label is defined in `utils/run_metadata.py` and follows the
existing stacking convention: `CPU | Cores: N | RAM: X GB | OS: system release`.
Cores are the host physical core count where detectable; RAM is total host
memory in GiB (the historical label remains `GB`). These are host capacities,
not measured utilization or necessarily the resources assigned to a process.
The existing WGAN-GP structured hardware payload retains GPU and device data.

| Producer | Output contract |
| --- | --- |
| `stacking.py` | Existing `Hardware` retained; new experiment rows capture their execution host; legacy cache rows are not attributed to the resume host. Best-model classification exports retain their source hardware. |
| Stacking AutoML / explainability | AutoML search report gets `Report_Hardware` (report writer host); combined importance report gets `Hardware`. |
| `main.py` | Generated classification, metric, feature and explainability report tables get `Hardware`. |
| `genetic_algorithm.py` | Consolidated feature results retain native hardware header; new rows capture their host before merging. Multi-run comparison gets `Report_Hardware`; feature summary gets `Hardware`. |
| `pca.py`, `rfe.py` | Consolidated feature results retain native hardware header; new rows capture host before merging. Custom headers missing the field are extended. |
| `extratrees.py` | Existing `hardware` field uses the common host label for new results. |
| `hyperparameters_optimization.py` | Durable trials record their host; the winning trial's host is used for the final result. Legacy winning parameters retain known CSV evidence when available. |
| `wgangp.py` | Existing hardware JSON is retained; generated samples' existing provenance JSON records generation hardware. |
| `dataset_descriptor.py` | Report tables and cross-dataset/preprocessing summaries get `Hardware`. |
| `dataset_converter.py` | Conversion metadata JSON records the conversion host; raw dataset schemas remain unchanged. |

Column spelling is preserved for existing consumers. Unknown historic hardware
stays unknown. No migration infers the host of an old experiment from the current
machine. Report-level metadata is not a claim about the host of every contributing
experiment. Existing result rows and rich WGAN-GP metadata are not reformatted.
Raw converted/augmented datasets, numerical confusion matrices, feature-usage
matrices and cross-run scientific aggregates are not given a new predictor or
matrix dimension. Classifiers that return results in memory rely on their caller
for report provenance. No training, model-selection, hyperparameter grid, or
command-line changes are required.

The uploaded source snapshot contained no actual CSV results. The audit is of
writer code and schemas, not a validation of every deployed result file.

Run `python -m pytest -q -W error tests/test_result_hardware_metadata.py tests/test_hpo_feature_sets.py` for focused regressions.
The installer additionally gates publication on the complete local test suite,
style checks and applicable local workflow commands.
