"""Distinguish reviewed cross-run compatibility from raw source and checkpoint integrity."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from utils import oom_artifact

ROOT = Path(__file__).resolve().parents[1]
PCA_SELECTOR = "e4489fac1c1dff81a3033d99a57dd982168cd1640d0b6e379005a177e769201c"


def test_reviewed_aliases_require_exact_names_and_bytes() -> None:
    """Pin the reviewed triples and reject cross-file, chained and unknown lookups."""
    mapping = oom_artifact._SCIENTIFIC_SOURCE_COMPATIBILITY
    rows = sorted((name, digest, target) for (name, digest), target in mapping.items())
    assert (
        sha256(json.dumps(rows).encode()).hexdigest()
        == "bd35c55baa4308bc485d8620066ebf3aef951deb6417e0d721a10b78e0ce4641"
    )
    for name, digest, target in rows:
        assert digest != target
        assert oom_artifact.compatible_source_digest(Path(name), digest) == target
        assert (name, target) not in mapping
        assert oom_artifact.compatible_source_digest(Path("other.py"), digest) == digest
        assert oom_artifact.compatible_source_digest(Path(name), "0" * 64) == "0" * 64


@pytest.mark.parametrize(
    ("name", "raw", "identity"),
    [
        (
            "dataset_converter.py",
            "44d0e6895c9d03bc0493a1de12b611dd18f33a977a80425b34fab71ed28b27f4",
            "0d251a2eaef4d364fbfed1866d970c695343297ecb33f79ff5abcfa655c2bc3c",
        ),
        (
            "dataset_descriptor.py",
            "6a5a1f994e2e1026ee4fd20e3582ef3591af514b3540c5a63a0dbfa533bc27e4",
            "60bf64a70e81c3b700a40db7200f3b0296259cd9ba86ab328d92c222e83b10dc",
        ),
        (
            "main.py",
            "0ce315819cdc0e3a1863883f0127b8666e18c535b867139e6336ad4418c6fd78",
            "e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d",
        ),
        ("pca.py", "e9fa1fde268cd9eba35661484c7143d96d22042094bac8e6558607cb9bfa6bd3", PCA_SELECTOR),
        (
            "rfe.py",
            "54064256373be07ff2e2f4a7941f0112bc75e7fc9b903806008ab21baf9254be",
            "02f8c0d87ce34562b0ffb31faec83bf94586876969cf476aa860c614434e4a04",
        ),
    ],
)
def test_current_source_pair(name: str, raw: str, identity: str) -> None:
    """Require explicit review of final file bytes and the corresponding scientific identity."""
    path = ROOT / name
    assert sha256(path.read_bytes()).hexdigest() == oom_artifact.file_sha256(path) == raw
    assert oom_artifact.scientific_source_sha256(path) == identity
    assert oom_artifact.compatible_source_digest(path, raw) == identity


def test_documented_revision_reuses_only_a_verified_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the PCA reader across a test-only docstring alias and rejected revisions."""
    import subprocess
    from unittest.mock import Mock

    import pca

    original = subprocess.check_output(
        [
            "git",
            "--no-replace-objects",
            "--no-lazy-fetch",
            "cat-file",
            "blob",
            "f945d9fdd8a1c1c5a689388b779e09a3dd440840:pca.py",
        ],
        cwd=ROOT,
    )
    assert sha256(original).hexdigest() == PCA_SELECTOR
    signature = b"def _pca_load_checkpoint(n_components):\n"
    contract = b'    """Restore one verified PCA component result or return None on a cache miss."""\n'
    documented = original.replace(signature, signature + contract, 1)
    reviewed = "55227e0660f5c7038fe66c3eeb73d6b3bf2a6bfbe4cf78f6e3b22c82c4c2c41e"
    assert sha256(documented).hexdigest() == reviewed
    source = tmp_path / "input.csv"
    source.write_bytes(b"x,label\n1,0\n2,1\n")
    stat = source.stat()
    monkeypatch.setenv("DDOS_DETECTOR_BOOT_RUN_ID", "fixture")
    monkeypatch.setattr(pca, "PCA_RECOVERY_DIR", tmp_path)
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT", str(source.resolve()))
    monkeypatch.setattr(pca, "PCA_RECOVERY_CSV_PATH", str(source))
    monkeypatch.setattr(pca, "PCA_RECOVERY_INPUT_STAT", (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    monkeypatch.setattr(pca, "cfg", {"seed": 7}, raising=False)
    monkeypatch.setattr(pca, "app_cfg", {})
    monkeypatch.setattr(pca, "CROSS_N_FOLDS", 2)
    monkeypatch.setattr(pca, "CPU_PROCESSES", 1)
    monkeypatch.setattr(pca, "N_JOBS", 1)
    monkeypatch.setattr(pca, "record_validated_recovery", Mock())
    monkeypatch.setattr(oom_artifact, "observe_digest", Mock())

    def select(data: bytes, name: str = "pca.py") -> str:
        """Bind the real identity function to temporary source bytes without executing them."""
        script = tmp_path / name
        script.write_bytes(data)
        monkeypatch.setattr(pca, "__file__", str(script))
        identity = pca._pca_recovery_identity(str(source), [2], False, 1, 7, True, True)
        monkeypatch.setattr(pca, "PCA_RECOVERY_IDENTITY", identity)
        return identity

    before = select(original)
    result = {"n_components": 2, "cv_f1_score": 0.875}
    pca._pca_save_checkpoint(result)
    checkpoint = pca._pca_checkpoint(2)
    assert pca._pca_load_checkpoint(2) == result
    assert select((ROOT / "pca.py").read_bytes()) == before
    assert pca._pca_load_checkpoint(2) == result
    assert select(documented) != before
    assert pca._pca_load_checkpoint(2) is None

    monkeypatch.setitem(oom_artifact._SCIENTIFIC_SOURCE_COMPATIBILITY, ("pca.py", reviewed), PCA_SELECTOR)
    assert select(documented) == before
    assert pca._pca_load_checkpoint(2) == result
    for data, name in [
        (documented, "other.py"),
        (documented + b"\n# unreviewed\n", "pca.py"),
        (documented + b"\nN_JOBS = 2\n", "pca.py"),
    ]:
        assert select(data, name) != before
        assert pca._pca_load_checkpoint(2) is None

    assert select(documented) == before
    checkpoint.write_bytes(checkpoint.read_bytes() + b"!")
    assert pca._pca_load_checkpoint(2) is None
