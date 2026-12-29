"""Check imported training evidence against the population actually classified."""

from pathlib import Path
from utils import selection_evidence as evidence
from utils.provenance_store import file_digest, stable_digest
from utils.selection_evidence import SelectionConflict


class Imports(dict):
    """Keep pending checks separate from the published ranking diagnostics."""

    def __init__(self, forecast=False):
        super().__init__()
        self.pending = []
        self.forecast = forecast
        self.unresolved: set[str] = set()

    def validate(self, frame, config):
        """Verify original source coordinates including gaps left by cleaning."""
        if not self.pending or frame is None:
            return
        import numpy as np

        train, test = split(frame, config)
        positions = frame.index.to_numpy()
        if "selection_sizes" in frame.attrs:
            offsets = np.cumsum((0,) + frame.attrs["selection_sizes"][:-1])
            indexes = frame["__stacking_lstm_source_file"].map(
                dict(zip(map(str, frame.attrs["combined_inputs"]), offsets))
            )
            positions = indexes.to_numpy() + frame["__stacking_lstm_row_order"].to_numpy()
        actual = evidence.membership(positions[train], positions[test])
        columns = frame.attrs.get("selection_columns", numeric(frame))
        for record in self.pending:
            if any(record.get(key) != value for key, value in actual.items()):
                raise SelectionConflict("Selector train/test membership or row order differs from evaluation")
            if "combined_inputs" in frame.attrs and record["method"] == "extra_trees":
                targets = frame.attrs.get("selection_targets", ())
                if {stable_digest(str(t)) for t in targets} != {record.get("combined_target")} or stable_digest(
                    sorted(columns)
                ) != record.get("combined_predictors"):
                    raise SelectionConflict("Combined selector schema differs from evaluation")
            else:
                expected = evidence.schema(frame.attrs.get("selection_target", frame.columns[-1]), columns)
                if any(record.get(key) != value for key, value in expected.items()):
                    raise SelectionConflict("Selector target or ordered predictors differ from evaluation")


def numeric(frame):
    """Exclude reserved sequence coordinates from predictor identities."""
    return tuple(c for c in frame.iloc[:0, :-1].select_dtypes(include="number") if c != "__stacking_lstm_row_order")


def split(frame, config):
    """Use the classification split before fitting any selection rule."""
    from sklearn.model_selection import train_test_split
    import numpy as np

    return train_test_split(
        np.arange(len(frame)),
        test_size=0.2,
        random_state=config.get("evaluation", {}).get("random_state", 42),
        stratify=frame.iloc[:, -1].to_numpy(),
    )


def training_columns(frame, config):
    """Remove constants only when established on the frozen outer training partition."""
    if frame.empty or "selection_columns" in frame.attrs:
        return frame
    columns = numeric(frame)
    try:
        train, _ = split(frame, config)
    except ValueError:
        # Small or single-class constituent files may still form a valid combined dataset.
        # A standalone classification attempt will fail at the mandatory stratified split.
        return frame
    constants = [c for c in columns if frame[c].take(train).nunique() <= 1]
    if constants:
        frame = frame.drop(columns=constants)
    frame.attrs["selection_columns"] = columns
    return frame


def enabled(config, method):
    """Do not load or require evidence for disabled methods."""
    settings = config.get("stacking", {})
    return settings.get("methods", {}).get("feature_selection", True) and settings.get("feature_sets_config", {}).get(
        "use_" + method, True
    )


def inspect_import(path, method, reference, config, scope, *, sibling=None):
    """Bind a selector to one source or an ordered combined manifest before use."""
    path = Path(path)
    if not evidence.receipt(path).exists() and not evidence.receipt(path).is_symlink():
        if "Training-v1" in path.parts or config.get("provenance", {}).get("policy") == "strict":
            raise SelectionConflict(f"{method} requires training selection evidence at {path}")
        print(f"[WARNING] {method} historical training population unknown (compatibility mode)")
        return
    record = evidence.read(path)
    combined, inputs, imports = scope or (False, None, Imports())
    if method != record.get("method"):
        raise SelectionConflict("Selector type differs from evidence")
    if getattr(imports, "forecast", False):
        imports.unresolved.add(
            {
                "pca": "PCA Components",
                "ga": "GA Features",
                "rfe": "RFE Features",
                "extra_trees": "Extra Trees Features",
            }[method]
        )
        return
    if combined and not inputs:
        raise SelectionConflict("Combined selection requires an ordered source manifest")
    paths = list(map(Path, inputs or ())) if combined else [Path(reference)]
    if sibling is not None:
        if combined:
            raise SelectionConflict("Individual selection cannot establish disjointness in a combined split")
        if config.get("provenance", {}).get("policy") == "strict":
            raise SelectionConflict("Sibling ranking lacks cross-file row identities to prove disjointness")
        print("[WARNING] Sibling transfer only. Cross-file row overlap is unknown")
        paths = [Path(sibling)]
    try:
        hashes = [file_digest(p) for p in paths]
        if sibling is not None and hashes[0] == file_digest(Path(reference)):
            raise SelectionConflict("Identical source content overlaps evaluation")
    except (OSError, ValueError) as error:
        raise SelectionConflict(f"Cannot verify selector population: {error}") from error
    if len(set(hashes)) != len(paths) or record.get("sources") != hashes:
        raise SelectionConflict("Selector input identity or source order differs from evaluation")
    if sibling is None:
        if record.get("seed") != config.get("evaluation", {}).get("random_state", 42):
            raise SelectionConflict("Selector split seed differs from evaluation")
        imports.pending.append(record)
    print(f"[INFO] {method} training source identity checked")


def checked_names(names):
    """Reject duplicate projections rather than changing their dimensions."""
    if not names or any(not name.strip() for name in names):
        raise SelectionConflict("Empty selected feature list or name")
    if len(set(names)) != len(names):
        raise SelectionConflict("Duplicate selected features")
    return names


def check_ensemble_projection(feature_set, config):
    """A selector fit on the entire outer train cannot certify nested predictions."""
    if feature_set not in {"GA Features", "RFE Features", "Extra Trees Features", "PCA Components"}:
        return
    reason = f"{feature_set} is fixed before ensemble folds. Inner predictions condition on this selection"
    if config.get("provenance", {}).get("policy") == "strict":
        raise SelectionConflict(f"{reason}. Use --disable-stacking or restrict the ensemble to full features")
    print(f"[WARNING] {reason}")
