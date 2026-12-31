"""Verify reviewer packages against independently reviewed source revisions."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from Scripts import reproduction
from utils import reviewer


@pytest.fixture
def package_root(tmp_path: Path) -> Path:
    """Copy only approved inputs into pytest-owned storage for isolated mutation."""
    root = tmp_path / "package"
    source = reproduction.ROOT
    inventory = "Scripts/reviewer.sha256"
    pins = reviewer.approved(source / inventory, reviewer.INVENTORY)
    names = [line.split("  ")[1] for line in pins.decode("ascii").splitlines()]
    for name in [inventory, "Scripts/reviewer.md", *names]:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    assert reviewer.payload(root) == reviewer.payload(source)
    return root


@pytest.mark.parametrize("name", ["demo.py", "Scripts/reviewer.md", "Scripts/reviewer.sha256"])
def test_unreviewed_input_blocks_creation(
    name: str, package_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject even trailing whitespace before publishing any package."""
    monkeypatch.setattr(reproduction, "ROOT", package_root)
    path = package_root / name
    with path.open("ab") as stream:
        stream.write(b"\n")
    archive = tmp_path / "candidate.zip"
    with pytest.raises(ValueError, match="Review required"):
        reproduction.run([reproduction.CREATE, "--reproduction-archive", str(archive), "--disable-provenance"])
    assert not archive.exists()


def test_self_consistent_inventory_cannot_approve_source(package_root: Path) -> None:
    """A matching local checksum cannot authorize a changed module docstring."""
    path = package_root / "demo.py"
    pins = package_root / "Scripts/reviewer.sha256"
    before = sha256(path.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes().replace(b'"""', b'"""Changed ', 1))
    after = sha256(path.read_bytes()).hexdigest()
    assert before != after
    text = pins.read_text(encoding="ascii")
    assert f"{before}  demo.py" in text
    pins.write_text(text.replace(before, after), encoding="ascii")
    with pytest.raises(ValueError, match="Review required"):
        reviewer.payload(package_root)


def test_relabelled_zip_fails_before_extraction(tmp_path: Path) -> None:
    """Reject false source metadata even with matching inner checksums."""
    files = reviewer.payload(reproduction.ROOT)
    metadata = json.loads(files["SOURCE.json"])
    metadata["commit"] = "0" * 40
    files["SOURCE.json"] = (json.dumps(metadata, sort_keys=True) + "\n").encode()
    del files["SHA256SUMS"]
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("ascii")
    archive = tmp_path / "changed.zip"
    archive.write_bytes(reviewer.zip_bytes(files))
    folder = tmp_path / "extracted"
    config = tmp_path / "profile.yaml"
    config.write_text("provenance: {enabled: false}\n", encoding="utf8")
    with pytest.raises(ValueError, match="Review required"):
        reproduction.run(
            [
                reproduction.VERIFY,
                "--config",
                str(config),
                "--reproduction-archive",
                str(archive),
                "--reproduction-extract",
                str(folder),
            ]
        )
    assert not folder.exists()
