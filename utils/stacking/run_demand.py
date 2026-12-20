"""Per-experiment allocation estimates, in bytes. No rows are loaded here.

Private demand includes run-local mapped matrices while being touched. Immutable
source pages are a separate shared working set. Temporary files and persistent
outputs compete for disk, never for a second reservation of their size in RAM.
These are allocation models, not measurements or guaranteed native-library caps.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
import os
import sys

import numpy as np

from classifiers.catalog import MODULES, STACKING_NAMES

MIB = 1 << 20
POLICY = "stacking-allocations-v3"


@dataclass(frozen=True)
class FitDemand:
    """The two grant boundaries and the peak if executed without a handoff."""

    private_bytes: int
    scratch_bytes: int
    resident_bytes: int
    accelerator_bytes: int
    details: dict
    preparation_bytes: int
    preparation_scratch_bytes: int
    fit_bytes: int
    fit_scratch_bytes: int


@dataclass(frozen=True)
class _Model:
    """Incremental workspace, retained model, and device-resident state."""

    work: dict[str, int]
    retained: int
    device: str = "cpu"
    accelerator: int = 0
    retained_input: int = 0

    @property
    def peak(self) -> int:
        return self.retained + sum(self.work.values())


def _device(request: str) -> str:
    """Match neural estimator auto-selection; avoid constructing a tensor."""
    if request != "auto":
        return request
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _layers(widths: list[int]) -> int:
    return sum((a + 1) * b for a, b in zip(widths, widths[1:]))


def _neural(
    name: str, p: dict, train: int, test: int, width: int, classes: int, item: int, preliminary: bool
) -> _Model:
    """CPU-backed inputs, bounded transfers and float32 optimizer state.

    Budget forward, saved and backward activations during training, and the
    larger prediction batch separately. Mixed precision can retain FP32 master
    weights, so does not earn a blanket reduction.
    """
    work = {"validation_indices_labels": train * 8 * 6}
    blocks = int(p.get("n_blocks", 3))
    inputs = width
    if name == "LSTM":
        length, stride = int(p.get("sequence_length", 8)), int(p.get("sequence_stride", 1))
        # Bound each partition even when a stride wider than a window
        # restarts at several short source groups. Keep the grouping sort
        # and validation permutation budgets independent of feature width.
        if length < 2 or stride < 1:
            raise ValueError("Invalid LSTM sequence length or stride")
        partitions = (train, test)
        windows = [max(0, (n - length) // min(length, stride) + 1) for n in partitions]
        inputs *= length
        work["sequence_indices"] = sum(
            (n + w) * (4 if n <= np.iinfo(np.int32).max else 8) for n, w in zip(partitions, windows, strict=True)
        )
        work["window_labels"] = 8 * sum(windows)
        # The previous float32 training batch survives evaluation of the next assignment.
        work["previous_sequence_batch"] = min(windows[0], int(p.get("batch_size", 1024))) * inputs * 4
        # Metadata copy, group keys, positions, sorted blocks and stable mergesort work arrays.
        work["sequence_grouping"] = max(partitions) * 160
        # The scanner keeps label, comparison and selected-start temporaries for one chunk.
        work["mixed_label_scan"] = 32 * min(max(windows) * length, max(1 << 20, length))
        work["validation_indices_labels"] = windows[0] * 160
        work["batch_positions"] = (
            max(
                min(windows[0], int(p.get("batch_size", 1024))),
                min(windows[1], int(p.get("prediction_batch_size", 4096))),
            )
            * length
            * 16
        )
        hidden = int(p.get("hidden_size", 128))
        directions = 2 if p.get("bidirectional") else 1
        layers = int(p.get("num_layers", 1))
        weights = 4 * hidden * directions * (width + hidden + 2 + (layers - 1) * (hidden * (1 + directions) + 2))
        head = p.get("classifier_hidden_dims", [64])
        weights += _layers([hidden * directions, *head, classes])
        if p.get("normalization", "layer_norm") == "layer_norm":
            weights += 2 * sum(head)
        # Head projection, normalization, activation and dropout outputs.
        activations = length * hidden * 6 * layers * directions + 4 * sum(head)
    elif name == "FT-Transformer":
        token = int(p.get("token_dim", 32))
        feed = ceil(token * float(p.get("ffn_multiplier", 2)))
        tokens = width + 1
        weights = 2 * tokens * token + blocks * (4 * token**2 + 2 * feed * token + 8 * token) + token * classes
        activations = blocks * (tokens * (6 * token + feed) + 2 * int(p.get("n_heads", 4)) * tokens**2)
    elif name == "ResNet18":
        channels = p.get("stage_widths", [32, 64, 128, 256])
        stem = int(p.get("initial_channels", 32))
        kernel = int(p.get("kernel_size", 3))
        weights = kernel * (stem + 4 * sum(c**2 for c in channels)) + channels[-1] * classes
        activations = width * (stem + 4 * sum(channels))
    elif name == "AutoEncoder":
        latent = int(p.get("latent_dim") or ceil(width * float(p.get("latent_ratio", 0.25))))
        encoder = p.get("encoder_hidden_dims", [128, 64])
        decoder = p.get("decoder_hidden_dims") or encoder[::-1]
        head = p.get("classifier_hidden_dims", [64])
        weights = _layers([width, *encoder, latent, *decoder, width]) + _layers([latent, *head, classes])
        activations = width * 2 + sum(encoder) + sum(decoder) + sum(head) + latent
    else:
        hidden = int(p.get("hidden_width", 128))
        weights = _layers([width, hidden, classes]) + blocks * 2 * hidden**2
        activations = hidden * (1 + 4 * blocks)
    batch = min(train, int(p.get("batch_size", 1024)))
    prediction = min(test, int(p.get("prediction_batch_size", 4096)))
    work["batch_gather_cast"] = max(batch, prediction) * inputs * (item + 4)
    tensors = 4 * (weights * 5 + max(batch * 3, prediction) * (inputs + activations + classes))
    requested = str(p.get("device", "auto")).lower()
    device = requested if preliminary else _device(requested)
    # CPU fallback and MPS unified memory both require host headroom.
    work["training_tensors"] = tensors
    return _Model(work, weights * 4, device=device, accelerator=tensors if device != "cpu" else 0)


def _tree_nodes(train: int, p: dict, depth: int | None) -> int:
    """Data-independent ceiling on binary nodes per tree, including unbounded forests."""
    minimum = p.get("min_samples_leaf", 1)
    leaf = ceil(minimum * train) if isinstance(minimum, float) else int(minimum)
    leaves = max(1, train // max(1, leaf))
    if depth is not None:
        leaves = min(leaves, 1 << min(int(depth), train.bit_length()))
    return 2 * min(leaves, int(p.get("max_leaf_nodes") or leaves)) - 1


def _model(
    name: str, params: dict, config: dict, train: int, test: int, width: int, classes: int, item: int, preliminary: bool
) -> _Model:
    """Estimate a dense estimator's incremental peak over its caller-owned arrays."""
    p = {**config.get("models", {}).get(MODULES.get(name), {}), **params}
    jobs = int(p.get("n_jobs") or config.get("evaluation", {}).get("n_jobs", 1))
    if jobs < 1:
        jobs = os.cpu_count() or 1
    n = train * width
    cells = (train + test) * width
    scores = train * classes
    trees = int(p.get("n_estimators") or 100)
    if name == "Nearest Centroid":
        # sklearn computes (X - centroids_[y_ind]) ** 2 with float64 centroids.
        return _Model({"centroid_gather_and_residuals": n * 16, "labels_mask": train * 17}, 16 * width * classes)
    if name == "Logistic Regression":
        dimensions = classes * (width + 1)
        work = {"float64_order_copy": n * 8, "scores_gradient_probabilities": scores * 24, "targets": train * 16}
        if p.get("solver") == "newton-cholesky":
            work["dense_hessian"] = dimensions**2 * 16
        elif p.get("solver") in ("sag", "saga"):
            work["gradient_memory"] = scores * 8
        else:
            work["lbfgs_history"] = dimensions * 2 * 10 * 8
        return _Model(work, dimensions * 8)
    if name == "KNN":
        from sklearn import get_config

        k = int(p.get("n_neighbors", 5))
        # Brute force distance chunks vs. tree traversal; no dense all-pairs assumption.
        block = max(train * 8, int(get_config()["working_memory"] * MIB))
        distances = min(train * test * 8, block * jobs)
        return _Model(
            {"distance_chunks": distances, "neighbors_votes": test * k * 24},
            n * max(item, 8) + train * 24,
            retained_input=n * item,
        )
    if name == "SVM":
        # libsvm may retain all observations as support vectors. Probability
        # calibration adds another fit on a subset and a second kernel cache.
        probability = bool(p.get("probability", True))
        state = n * 8 + train * (classes * 8 + 4)
        return _Model(
            {
                "float64_order_copy": n * 8,
                "kernel_cache": ceil(float(p.get("cache_size", 200)) * MIB) * (1 + probability),
                "calibration": state if probability else 0,
                "solver_vectors": train * 8 * 12,
            },
            state,
        )
    if name in ("Random Forest", "Extra Trees", "Decision Tree"):
        if name == "Decision Tree":
            trees = 1
        nodes = _tree_nodes(train, p, p.get("max_depth"))
        # sklearn Node is eight aligned 64-bit words incl. missing-value routing.
        state = trees * nodes * (64 + classes * 8)
        cast = cells * 4
        return _Model(
            {
                "float32_order_copy": cast,
                "bootstrap_and_split": min(trees, jobs) * train * 48,
                "target_weights": train * 16,
            },
            state,
        )
    if name == "Gradient Boosting":
        setting = config.get("stacking", {}).get("gradient_boosting_performance", {}).get("training_workers", "auto")
        workers = min(classes, 4 if setting == "auto" else max(1, int(setting)))
        nodes = _tree_nodes(train, p, p.get("max_depth", 3))
        # Mirror classifiers._gradient_training's per-class parallel scratch.
        return _Model(
            {
                "float32_copy": cells * 4,
                "margins_gradients": scores * 16,
                "class_workspace": train * (128 + 96 * workers),
            },
            trees * classes * nodes * 72,
        )
    if name in ("XGBoost", "LightGBM"):
        bins = int(p.get("max_bin") or 256)
        leaves = int(p.get("max_leaves") or p.get("num_leaves") or (64 if name == "XGBoost" else 31))
        depth = int(p.get("max_depth") or (6 if name == "XGBoost" else -1))
        if depth > 0:
            cap = 1 << min(depth, train.bit_length())
            leaves = min(leaves, cap) if name == "LightGBM" or p.get("max_leaves") else cap
        work = {
            "float32_input": n * 4,
            "quantized_rows": n * (2 if bins <= 65536 else 4),
            "gradient_hessian_margins": scores * 16,
            "histograms": width * bins * 16 * (leaves + jobs),
            "row_indices": train * 16,
        }
        target = str(p.get("device") or p.get("device_type") or "cpu")
        device = target if target.startswith("cuda") else "cuda" if target.startswith("gpu") else "cpu"
        state = trees * classes * (2 * leaves - 1) * 64
        return _Model(work, state, device=device, accelerator=sum(work.values()) + state if device != "cpu" else 0)
    if name == "MLP (Neural Net)":
        hidden = p.get("hidden_layer_sizes", (100,))
        widths = [width, *([hidden] if isinstance(hidden, int) else hidden), classes]
        batch = min(train, 200 if p.get("batch_size", "auto") == "auto" else int(p["batch_size"]))
        if p.get("solver") == "lbfgs":
            batch = train
        state = _layers(widths) * 8
        return _Model(
            {
                "one_hot": scores * 8,
                "permutation": train * 8,
                "optimizer_gradient": state * 4,
                "activations": max(batch * 2, test) * sum(widths) * 8,
            },
            state,
        )
    if name in ("LSTM", "FT-Transformer", "ResNet18", "Tabular ResNet", "AutoEncoder"):
        return _neural(name, p, train, test, width, classes, item, preliminary)
    # No permission to assume an arbitrary extension fits. Explicit sentinel,
    # never interpreted as a measured peak or a zero-cost classifier.
    return _Model({"unsupported_estimator": sys.maxsize}, 0)


def _estimate_model(
    task: dict, config: dict, train: int, test: int, width: int, classes: int, item: int, preliminary: bool
) -> _Model:
    name = task.get("classifier_name", "")
    if name != "StackingClassifier":
        return _model(
            name,
            task.get("resource_parameters") or task.get("expected_parameters") or {},
            config,
            train,
            test,
            width,
            classes,
            item,
            preliminary,
        )

    # The fitted base estimators coexist with cloned cross-validation fits.
    # Out-of-fold predictions and the assembled meta matrix overlap.
    members = task.get("ensemble_parameters") or {
        key: {} for key in config.get("stacking", {}).get("enabled_classifiers", STACKING_NAMES)
    }
    models = [
        _model(key, params, config, train, test, width, classes, item, preliminary)
        for key, params in members.items()
        if key != "SVM"
    ]
    if not models:
        return _Model({"unsupported_ensemble": sys.maxsize}, 0)
    # feature_matrix_preparation builds an unpruned 50-tree meta forest.
    meta_state = 50 * (2 * max(1, train) - 1) * (64 + classes * 8)
    jobs = int(config.get("evaluation", {}).get("n_jobs", 1))
    parallelism = jobs if jobs > 0 else (os.cpu_count() or 1)
    workers = min(len(models), parallelism)
    # StackingClassifier dispatches members and also passes n_jobs to
    # cross_val_predict. Ten stratified folds can overlap within each member.
    folds = min(10, parallelism)
    concurrent = sorted((model.peak for model in models), reverse=True)[:workers]
    device = max(models, key=lambda model: model.accelerator).device
    return _Model(
        {
            "fold_copies": workers * folds * train * (width * item + 8),
            "base_fits": folds * sum(concurrent),
            "meta_probabilities": train * classes * len(models) * 8 * 2,
        },
        sum(model.retained for model in models) + meta_state,
        device,
        folds * sum(model.accelerator for model in models)
        + sum(model.retained for model in models if model.accelerator),
    )


@dataclass(frozen=True)
class _ForestArchive:
    """Scratch archive, plus streaming costs for a verified disk-backed fit."""

    scratch: int = 0
    tree: int = 0
    trees: int = 0


def _forest_archive(task: dict, memory: dict, model: _Model, train: int, width: int) -> _ForestArchive:
    """Mirror classifier_execution and random_forest.fit_sequential.

    The sequential wrapper receives float32 even when the original array was
    float64 and the cast itself is resident. StackingClassifier members bypass
    that wrapper entirely. Missing runtime settings cannot justify a RAM credit.
    """
    threshold = int(memory.get("disk_forest_min_train_nbytes", 1 << 30))
    if (
        task.get("classifier_name") != "Random Forest"
        or not task.get("augmentation_ratio")
        or not 0 <= threshold <= train * width * 4
    ):
        return _ForestArchive()
    params = task.get("resource_parameters") or task.get("expected_parameters") or {}
    if (
        params.get("n_jobs", 1) != 1
        or params.get("warm_start")
        or params.get("oob_score")
        or not isinstance(params.get("random_state", 42), (int, np.integer))
        or task.get("dataset", "") is None
    ):
        return _ForestArchive()

    trees = int(params.get("n_estimators") or 100)
    tree = (model.retained + trees - 1) // trees
    # ZIP64 tree members contain a joblib estimator header and the raw
    # nodes/values. Allow 64 KiB per header and directory entry, zlib's
    # compressBound expansion and append_tree's final 1 MiB space check.
    raw = tree + 65536
    archive = trees * (raw + (raw >> 12) + (raw >> 14) + (raw >> 25) + 13) + MIB
    if (
        task.get("dataset")
        and task.get("expected_model") == "RandomForestClassifier"
        and {"n_jobs", "warm_start", "oob_score", "random_state", "n_estimators"} <= params.keys()
    ):
        return _ForestArchive(archive, tree, trees)
    return _ForestArchive(archive)


def _numeric_dtype(label: str) -> np.dtype:
    try:
        dtype = np.dtype(label)
    except (ValueError, TypeError):
        dtype = np.dtype("float64")
    # An unknown or mixed numeric frame may consolidate to doubles.
    return dtype if dtype.kind in "fiu" else np.dtype("float64")


def _scaled(dtype: np.dtype) -> np.dtype:
    return dtype if dtype.kind == "f" else np.dtype("float64")


def estimate_fit(
    task: dict,
    *,
    rows: int,
    width: int,
    classes: int,
    config: dict,
    dtype: str = "float64",
    synthetic_rows: int | None = None,
    synthetic_dtype: str = "float64",
    disk_backed: bool = False,
    column_gather: bool = False,
    synthetic_quota: int | None = None,
    metadata_bytes: int = 0,
    include_metadata: bool = False,
    preliminary: bool = False,
    train_rows: int | None = None,
    test_rows: int | None = None,
    fit_dtype: str | None = None,
    mapped_splits: bool = False,
    candidate_metadata_bytes: int | None = None,
    candidate_row_bytes: int = 0,
    sequence_group: bool = False,
) -> FitDemand:
    """Plan one pending tuple; exact train_rows includes synthetic_quota.

    Before the seeded split and quota selection, cap the requested augmentation
    by staged supply. No extrapolation from CSV counts to eligible observations.
    A metadata-only diagnostic with missing dimensions is explicitly unresolved.
    """
    if min(rows, width, classes, metadata_bytes, candidate_row_bytes) < 0 or (
        synthetic_rows is not None and synthetic_rows < 0
    ):
        raise ValueError("Negative resource dimensions")
    unknown = not (rows and width and classes)
    if unknown and not preliminary:
        raise ValueError("Admission requires original row, feature and class counts")
    ratio = float(task.get("augmentation_ratio") or 0)
    if not 0 <= ratio <= 1:
        raise ValueError("Unsupported augmentation ratio")
    test = int(test_rows if test_rows is not None else task.get("expected_n_samples_test") or ceil(rows * 0.2))
    original = rows - test
    if unknown:
        original = max(0, original, int(task.get("original_train_count") or task.get("expected_n_samples_train") or 0))
        rows = original + test
    selected = int(task.get("expected_n_features") or width)
    if not unknown and (test <= 0 or original <= 0 or not 0 < selected <= width):
        raise ValueError("Inconsistent split or selected feature count")
    # Legacy proportional selection uses Fraction(float); nested selection
    # and policy quotas interpret decimal ratios. Guard both rounding modes.
    requested = max(round(Fraction(str(ratio)) * original), round(Fraction(ratio) * original))
    pool = int(synthetic_rows if synthetic_rows is not None else requested)
    quota = min(requested, pool) if synthetic_quota is None else int(synthetic_quota)
    if train_rows is not None:
        quota = int(train_rows) - original
        if synthetic_quota is not None and quota != synthetic_quota:
            raise ValueError("Inconsistent synthetic training count")
    if not unknown and not 0 <= quota <= min(requested, pool):
        raise ValueError("Synthetic quota exceeds requested rows or staged candidates")
    train = original + quota
    count = train + test
    source, candidates = _numeric_dtype(dtype), _numeric_dtype(synthetic_dtype)
    scaled = _scaled(source)
    merged = np.result_type(scaled, _scaled(candidates)) if quota else scaled
    fit = _numeric_dtype(fit_dtype) if fit_dtype else merged
    mode = task.get("execution_mode", "combined_files")
    combined = mode == "combined_files"
    feature = task.get("feature_set", "Full Features")
    pca = feature == "PCA Components"
    memory = config.get("stacking", {}).get("memory_management", {})
    chunk = max(1, int(memory.get("process_memmap_chunk_rows", 100000)))
    spill = memory.get("spill_full_feature_arrays_after_full_eval", True)
    threshold = int(memory.get("spill_min_array_nbytes", 1 << 30) or 0)
    raw = rows * width * source.itemsize
    base = rows * width * scaled.itemsize
    full = (train * merged.itemsize + test * scaled.itemsize) * width
    selected_bytes = count * selected * fit.itemsize
    # The original numeric snapshot is randomly gathered, so reserve its
    # complete working set once. DiskSyntheticSource gathers sorted row chunks
    # (one straddling page at either edge per row); other pages are reclaimable.
    resident = raw
    if quota:
        candidate_bytes = pool * width * candidates.itemsize
        if disk_backed:
            page = int(os.sysconf("SC_PAGE_SIZE")) if hasattr(os, "sysconf") else 4096
            candidate_bytes = min(candidate_bytes, min(chunk, quota) * (width * candidates.itemsize + 2 * page))
        resident += candidate_bytes

    # Python object labels are reopened in each process. Prefer the owner
    # estimate; otherwise allow one pointer and one short distinct Python
    # string per target. Sequence metadata includes row order and source.
    metadata = metadata_bytes or rows * 72
    # A staged synthetic pool stays open across groups, including those at
    # ratio zero. Candidate string sizes can differ from the original labels.
    metadata_source = "original_metadata_and_pool_allowance" if metadata_bytes else "short_string_allowance"
    if disk_backed and pool > 0 and candidate_metadata_bytes is not None:
        if candidate_metadata_bytes < pool * 2:
            raise ValueError("Staged metadata cannot hold all candidate codes")
        metadata_source = "staged_candidate_dictionary"
        metadata += candidate_metadata_bytes
    else:
        metadata += pool * max(72, candidate_row_bytes, ceil(metadata_bytes / max(1, rows)))
    original_sidecar = rows * 16 if include_metadata else 0
    split_fixed = metadata + original_sidecar + 8 * rows
    sidecar = 16 * count if include_metadata else 0
    labels = 8 * count
    # The augmented sequence sidecar keeps one formatted string per selected row.
    # Disk sources use signed int32 codes. Dense sources prefix the original path.
    synthetic_source = 0
    if sequence_group and quota:
        source_size = sys.getsizeof("synthetic:-2147483648") if disk_backed else max(72, candidate_row_bytes) + 10
        synthetic_source = quota * source_size
    fixed = metadata + sidecar + labels + synthetic_source
    # The reader retains one promoted train/test pair even if dirty mapped
    # pages are reclaimable. Confirm the column layout before eliminating
    # the second full-width matrix. Stratification precedes either gather.
    gather_workspace = min(rows, chunk) * source.itemsize if column_gather else raw
    phases = {
        "split": split_fixed + raw + gather_workspace + rows * 8 * 4 + original_sidecar,
        "scale": split_fixed + raw + original * width * 9 + (base if source.kind != "f" else 0),
    }
    if mapped_splits and combined and column_gather and raw >= threshold and source.name in ("float32", "float64"):
        from utils.stacking.split_storage import SCALER_COLUMNS

        # All training rows per tile. Include centered doubles and a mask,
        # plus the copy and second mask used by nansum for missing values.
        # Transform's finite check may allocate a full-width boolean mask.
        tile = original * min(width, SCALER_COLUMNS) * 18
        phases["scale"] = split_fixed + raw + max(tile, max(original, test) * width)
    if column_gather:
        # sklearn stratifies through sorted positions, permutations, and
        # two Python lists of NumPy indices before converting back to intp.
        phases["stratify"] = split_fixed + rows * (8 * 8 + 32 + 8)
    if quota:
        # Candidate encodings, class positions, sampling permutation, sorted
        # selected indices and labels precede either merge implementation.
        phases["quota_selection"] = fixed + base + pool * (8 * 3 + 1) + quota * 8 * 3
        if disk_backed:
            phases["chunked_merge"] = (
                fixed
                + full
                + quota * 16
                + min(chunk, count) * width * (scaled.itemsize + candidates.itemsize + merged.itemsize)
            )
        else:
            # iloc, ordered numeric subset, scaled subset and concatenate.
            phases["dense_merge"] = (
                fixed
                + base
                + train * width * merged.itemsize
                + quota * width * (candidates.itemsize * 2 + merged.itemsize)
            )
    replay_bytes = 0
    if pca:
        from utils.stacking.pca_replay import RECORD_BYTES

        replay_bytes = RECORD_BYTES
        # sklearn auto selects covariance_eigh for tall thin inputs. Explicit
        # HPO/full SVD or other shapes may need a centered copy and U matrix.
        covariance = width <= 1000 and original >= 10 * width and not config.get("stacking", {}).get("hpo_context")
        solver = width**2 * 8 * 4 if covariance else original * width * scaled.itemsize * 3
        projection = train * selected * fit.itemsize
        # One bounded fingerprint slice plus JSON encoding of the 624-word RNG state.
        phases["pca_replay"] = fixed + full + selected_bytes + MIB + replay_bytes + 624 * 40
        phases["pca"] = (
            fixed
            + full
            + max(solver + original * selected * fit.itemsize, projection * 2 if quota else projection, selected_bytes)
        )
    elif feature != "Full Features":
        phases["subset"] = fixed + full + selected_bytes

    # CombinedRunSplits owns a base split and at most one active ratio.
    # Group-specific spills are charged only when their policy can fire.
    split_disk = base + rows * 8 + (rows * 16 if include_metadata else 0) + MIB if combined else 0
    ratio_disk = full + quota * (16 if include_metadata else 8) + MIB if quota and disk_backed else 0
    source_spill = full if spill and full >= threshold and not (ratio_disk or (combined and not quota)) else 0
    selected_spill = (
        selected_bytes
        if spill and selected_bytes >= threshold and feature not in ("Full Features", "Explicit Features")
        else 0
    )
    preparation_disk = replay_bytes + split_disk + ratio_disk + source_spill + selected_spill
    if source_spill:
        phases["spill_source"] = fixed + full + source_spill
    if selected_spill:
        phases["spill_selected"] = fixed + selected_bytes + selected_spill
    preparation = max(phases.values())
    preparation_peak = max(phases, key=lambda phase: phases[phase])
    model = _estimate_model(task, config, train, test, selected, classes, fit.itemsize, preliminary)
    if unknown:
        model = _Model({"unresolved_dimensions": sys.maxsize}, 0)
    # classifier_execution maps only large augmented Random Forest casts.
    forest_disk = 0
    if (
        task.get("classifier_name") == "Random Forest"
        and quota
        and spill
        and train * selected * fit.itemsize >= threshold
    ):
        forest_disk = count * selected * 4
    archive = _forest_archive(task, memory, model, train, selected)
    if archive.tree:
        # append_tree clears estimators_ before growing the next tree.
        model = _Model({**model.work, "single_tree": archive.tree}, 0)
    # Explicit subsets retain the upstream matrix. The other sole-mode paths
    # close full mappings before yielding selected features for fitting.
    live = fixed + selected_bytes + (full if feature == "Explicit Features" else 0)
    probabilities = test * classes * 8
    metrics = test * (8 * 6 + 1) + classes**2 * 8
    fit_phases = {
        "training": live + model.peak,
        "prediction_metrics": live + model.retained + probabilities * 2 + metrics,
        "persistence": live + model.retained + min(16 * MIB, max(model.retained, selected_bytes)),
    }
    if "sequence_indices" in model.work:
        # Both partitions remain accessible through prediction. Account for
        # CPU gathers and device workspace at inference as well as fitting.
        fit_phases["prediction_metrics"] += sum(
            model.work[k]
            for k in ("sequence_indices", "window_labels", "batch_positions", "batch_gather_cast", "training_tensors")
        )
    if archive.tree:
        cast = model.work["float32_order_copy"]
        # Joblib streams 16 MiB chunks into DEFLATE. DiskForestTrees reads
        # one member at a time. During __setstate__, NumPy arrays overlap
        # the new native tree and the previous sequential job's bound method.
        write_buffer = min(archive.tree, 16 * MIB)
        fit_phases["tree_serialization"] = live + cast + archive.tree + 2 * write_buffer + MIB
        fit_phases["tree_deserialization"] = (
            live + cast + probabilities + (2 + int(archive.trees > 1)) * archive.tree + MIB
        )
        fit_phases["prediction_metrics"] += cast + archive.tree
        fit_phases["persistence"] += cast
    fitting = max(fit_phases.values())
    # One model and companion reports; include headers and an atomic staging
    # copy. Existing files already reduce filesystem free space.
    output = max(archive.scratch, model.retained) + MIB + classes**2 * 64 + width * selected * 8
    # write_disk_forest_bundle copies the owned archive to a sibling temp
    # file on the output filesystem, then renames it without another copy.
    output_reservation = output if archive.tree else 2 * output
    future_fit_disk = forest_disk + archive.scratch + output_reservation
    fit_disk = replay_bytes + split_disk + ratio_disk + selected_spill + future_fit_disk
    if feature in ("Full Features", "Explicit Features"):
        fit_disk += source_spill
    phases.update(fit_phases)
    exact = not ratio or synthetic_quota is not None or train_rows is not None
    confidence = "unknown" if unknown or model.peak >= sys.maxsize else "preliminary" if preliminary else "modeled"
    parameters = task.get("resource_parameters") or task.get("expected_parameters") or {}
    details = {
        "policy": POLICY,
        "confidence": confidence,
        "device": model.device,
        "execution_mode": mode,
        "feature_set": feature,
        "classifier": task.get("classifier_name"),
        "hyperparameters_enabled": task.get("hyperparameters_enabled"),
        "original_resident_bytes": raw,
        "candidate_resident_bytes": resident - raw,
        "estimator_jobs": parameters.get("n_jobs"),
        "estimator_threads": {k: parameters[k] for k in ("torch_threads", "data_loader_workers") if k in parameters},
        "classes": classes or None,
        "rows": rows or None,
        "width": width or None,
        "selected_width": selected or None,
        "train_rows": train or None,
        "test_rows": test or None,
        "original_train_rows": original or None,
        "augmentation_ratio": ratio,
        "synthetic_rows": synthetic_rows,
        "synthetic_quota": quota,
        "quota_source": "observed" if exact else "supply_bound" if synthetic_rows is not None else "requested_bound",
        "dtype": source.name,
        "synthetic_dtype": candidates.name,
        "fit_dtype": fit.name,
        "live_fit_bytes": live,
        # The original and candidate numeric snapshots are not being read
        # during a fit. Its run-local mapped inputs are included in live.
        "fit_resident_bytes": 0,
        "column_gather": column_gather,
        "gather_workspace_bytes": gather_workspace,
        "metadata_bytes": metadata,
        "synthetic_source_bytes": synthetic_source,
        "metadata_source": metadata_source,
        "full_matrix_bytes": full,
        "selected_matrix_bytes": selected_bytes,
        "phase_bytes": phases,
        "peak_phase": max(phases, key=lambda phase: phases[phase]),
        "model_workspace_bytes": model.work,
        "retained_model_bytes": model.retained,
        "retained_input_bytes": model.retained_input,
        "output_bytes": output_reservation,
        "future_fit_disk_bytes": future_fit_disk,
        "forest_archive_bytes": archive.scratch,
        "forest_storage": (
            "disk"
            if archive.tree
            else "uncertain" if archive.scratch else "ram" if task.get("classifier_name") == "Random Forest" else None
        ),
        "persistent_output_bytes": output,
        "forest_cast_disk_bytes": forest_disk,
        "preparation_peak_phase": preparation_peak,
        "fit_peak_phase": max(fit_phases, key=lambda phase: fit_phases[phase]),
        "split_disk_bytes": split_disk,
        "ratio_disk_bytes": ratio_disk,
        "pca_replay_bytes": replay_bytes,
        "source_spill_bytes": source_spill,
        "selected_spill_bytes": selected_spill,
        "spill_disk_bytes": source_spill + selected_spill,
    }
    return FitDemand(
        max(preparation, fitting),
        max(preparation_disk, fit_disk),
        resident,
        model.accelerator,
        details,
        preparation,
        preparation_disk,
        fitting,
        fit_disk,
    )
