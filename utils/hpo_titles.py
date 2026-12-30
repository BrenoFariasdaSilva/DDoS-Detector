"""Display HPO ownership without adding runtime labels to scientific identities."""

from collections.abc import Iterator
from contextlib import contextmanager

from utils.process_name import PROCESS_TITLE_PREFIX
from utils.stacking.process_titles import process_title, thread_title

SCRIPT = "hyperparameters_optimization.py"
# Linux comm has 15 usable bytes. Keep four for the classifier after DDOS-HPO-W-.
_CODES = {
    "Random Forest": "RF",
    "SVM": "SVM",
    "XGBoost": "XGB",
    "Logistic Regression": "LR",
    "KNN": "KNN",
    "Nearest Centroid": "NC",
    "Gradient Boosting": "GB",
    "LightGBM": "LGBM",
    "MLP (Neural Net)": "MLP",
    "FT-Transformer": "FT",
    "Tabular ResNet": "TRES",
    "ResNet18": "RN18",
    "AutoEncoder": "AE",
    "LSTM": "LSTM",
    "Extra Trees": "ET",
    "Decision Tree": "DT",
}


def prefix(base: str | None) -> str:
    """Keep the requested prefix searchable and supply missing framework and script names."""
    if not base:
        return f"{PROCESS_TITLE_PREFIX}-{SCRIPT}"
    if PROCESS_TITLE_PREFIX not in base:
        base = f"{base} [{PROCESS_TITLE_PREFIX}]"
    return base if SCRIPT in base else f"{base} [{SCRIPT}]"


@contextmanager
def process(base: str | None, role: str, model: str | None = None) -> Iterator[None]:
    """Label a coordinator, supervisor or dedicated study for the lifetime of its work."""
    if model:
        role = f"{role}: {model}"
        code = f"W-{_CODES.get(model, 'UNKN')}"
    else:
        code = {"Coordinator": "COORD", "Boot Supervisor": "BOOT", "OOM Supervisor": "OOM"}[role]
    with process_title(prefix(base), role, short_name=f"DDOS-HPO-{code}"):
        yield


@contextmanager
def thread(base: str | None, role: str, model: str) -> Iterator[None]:
    """Name a framework reader or trial callback without changing its process title."""
    name = f"{prefix(base)} [{role}: {model}]"
    code = _CODES.get(model, "UNKN")
    with thread_title(role, short_name=f"DDOS-HPO-{role[0]}-{code}", python_name=name):
        yield
