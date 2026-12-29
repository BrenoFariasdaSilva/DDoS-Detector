# Dataset compatibility

Start with a copy and check it before training. A reader can return a table that
contains no usable predictors or target. These boundaries come from
[converter dispatch and writers](../dataset_converter.py),
[Stacking input dispatch](../utils/stacking/input_formats.py) and
[executable fixtures](../tests/test_dataset_compatibility.py).

| Format | Converter reads | Converter writes | Stacking reader | What to check |
|---|---|---|---|---|
| CSV | Yes | Yes | Yes | Header, comma delimiter, inferred types, leading zeros and missing markers |
| TXT | Yes | Yes | Yes | Tab-separated table with header. Free text requires a separate representation |
| Parquet | Yes | Yes | Yes | Verify logical types, nulls and column order after conversion |
| ARFF | Yes | Yes | Yes | SciPy reader with liac-arff fallback. The writer declares every field STRING, including numeric features |
| PCAP | Yes | No | No | Scapy extracts per-packet layer fields. Supply aggregation, labels and valid predictors separately |
| STATS | Yes | No | No | Delimiter inference, then key/value or line fallback. Inspect headers and row counts manually |
| JSON | No | No | No | Configuration, metadata and result readers do not implement dataset ingestion |

The shipped `config.yaml` lists the first four converter inputs. Built-in converter
defaults also include PCAP and STATS. Select discovery and output formats explicitly
with `--input-file-formats` and `--output-file-formats`. Use comma-separated names.
The converter imports Scapy even for CSV. Verify `python -c "import dataset_converter"`
first. The fixtures used Scapy 2.7.0 and pandas 2.3.0.

The pinned fastparquet 2024.11.0 reader left a simple-file stream open under
strict warning checks. The fixture tracks and closes that stream after decoding.
This test does not establish production file-handle cleanup.

The four writers preserved the three fixture labels in order. CSV, TXT and Parquet
round-tripped a float predictor. ARFF returned strings that the numeric-only
split would exclude. The offline Ethernet frame supplied fields but no label.
With the built-in low-memory setting the two lines `count: 3` and `size: 7`
produced one data row with the first line interpreted as a header. Other settings
can reach a different fallback. Text cleaning splits on commas and strips whitespace,
even for TXT and STATS. Check quoted commas, significant spaces and multiline values.
Mixed columns may be stringified during normalization. Keep the unconverted source.

## Which assumptions travel with the experiment?

| Component | Reusable behavior | Boundary |
|---|---|---|
| [Single-table Stacking](../utils/stacking/preprocessing_pipeline.py) | Stratified split, training-fitted label encoder and scaler | Choose the target with `--target-column` or `dataset.target_column`, or put an unambiguous target **last**. Use at least one numeric predictor excluding sequence metadata and at least two classes. Supply enough examples for both partitions and every requested fold |
| [Combined files](../utils/stacking/dataset_combination.py) | Detect target names with a last-column fallback, align common predictors and concatenate | Matching names need matching units and label definitions. Check for dropped features, collisions and file-derived attack scope |
| [Separate baseline](../main.py) | Configured train/test files, named label handling and dummy encoding | The dataset map includes traffic examples. The baseline drops Flow ID, source and destination IP, Timestamp and Unnamed: 0. Its split policy differs from Stacking |
| [Selectors and tuning](../utils/hpo_features.py) | Ordered feature representations and parameter search | Validate target choice, training rows, split, input order and selector provenance for each artifact |
| [Generation](../wgangp.py) | Configurable label and feature columns | Flow timing, packet length and derived-feature constraints encode network assumptions. Provide isolated training data and design appropriate domain validation |
| [Reports](../Dashboards/catalog.py) | Read existing metric tables and plots | Producer-specific directories and headers matter. Attack grouping does not automatically define a class taxonomy in another field |

Stacking strips and sanitizes column names. Its cleaner replaces infinities, drops
rows missing any field and can remove constant numeric columns before splitting.
In the fixture only rows 0 and 4 survived. The site strings were excluded from the
numeric split and the final outcome labels mapped in sorted order. Check the
remaining schema after cleaning, especially a constant numeric target. A one-column
file failed the minimum width check. For categorical inputs fit encoders on training
data only. Do not drop identifiers until any required grouping or time split is fixed.

Use an explicit source-to-schema mapping outside the experiment for compatible
tables. Changing automatic target precedence, missing-value policy, file-derived
groups or generator constraints can change the cohort, cache identity and scientific
question. Those changes require a versioned protocol and new validation. No global
target override or cross-domain equivalence is assumed here.

Run `python -m pytest -q tests/test_dataset_compatibility.py tests/test_converter_oom_atomicity.py tests/test_converter_config_bootstrap.py tests/test_shared_nonfinite_preprocessing.py tests/test_stacking_split_storage.py`
from the repository root. The tests exercise readers and writers directly. They
do not certify arbitrary input dialects or every directory discovery mode.
