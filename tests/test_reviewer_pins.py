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


def _blob(revision: str, name: str) -> bytes:
    """Read a tracked blob from local history without checking out or executing its contents.

    The caller supplies a reviewed commit ID and repository-relative path. Missing
    objects fail the verification with CalledProcessError. No lazy fetch is allowed.
    """
    import subprocess

    return subprocess.check_output(
        ["git", "--no-replace-objects", "--no-lazy-fetch", "cat-file", "blob", f"{revision}:{name}"],
        cwd=reproduction.ROOT,
    )


def _verify_sources(root: Path, revision: str, inventory: str) -> None:
    """Check every listed file against both the trusted inventory and its source commit."""
    pins = reviewer.approved(root / "Scripts/reviewer.sha256", inventory)
    seen = set()
    for line in pins.decode("ascii").splitlines():
        digest, name = line.split("  ")
        assert name not in seen
        seen.add(name)
        assert reviewer.approved(root / name, digest) == _blob(revision, name)
    assert seen


def _verify_rebuild(root: Path, revision: str, inventory: str, expected: str) -> None:
    """Compare two independent builds with the reviewed metadata and full archive digest."""
    files = reviewer.payload(root)
    assert json.loads(files["SOURCE.json"]) == {
        "schema": "reviewer-v1",
        "commit": revision,
        "inventory_sha256": inventory,
    }
    archive = reviewer.zip_bytes(files)
    assert archive == reviewer.zip_bytes(reviewer.payload(root))
    assert sha256(archive).hexdigest() == expected


def test_current_reviewer_snapshot() -> None:
    """Require byte equality with the reviewed source tree and the approved ZIP."""
    revision = "9dc021ed9bd4051a94ea69a87b2664ea224146be"
    inventory = "bb73113f412545b49313c75a563606ec8e847681b1dd11d77e87e490250ba2e6"
    expected = "8152ad031ed295c2d1ad1404745fa3f690f2abd3b732da38c00d312eb9ec4c6f"
    _verify_sources(reproduction.ROOT, revision, inventory)
    _verify_rebuild(reproduction.ROOT, revision, inventory, expected)


@pytest.mark.parametrize(
    ("release", "revision", "inventory", "expected"),
    [
        (
            "9a4925b06a6899a0ca3d6453dbb4f519f6a8dcb1",
            "ff33157b64c7b985a2621a43f7063c8f29effbfd",
            "8bc868f51abb2a7e1a19f599a0284fb5cd6141c7f0caddfa8165b0a7755fe335",
            "5e24584bb8492bcc896f4fdfa2bb6960151f5bc5965b5f1eafdc23f19ed3e759",
        ),
        (
            "35e615903c9f0c36d768819b8e1f91b0efee3ad4",
            "b44a3b016e32c4afc7c5af027978abef45dc3091",
            "a356e335db43a8e54a50407d01f9e9833ca5c3e10cec5df16313e11ad988df6f",
            "f0d6dc110447f1f0fd848d4b83ce25309ae8db36b57b3d1c5af29b2a64fa2abb",
        ),
    ],
)
def test_previous_reviewer_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, release: str, revision: str, inventory: str, expected: str
) -> None:
    """Rebuild each historical package from its frozen pins and verify rejection by the current builder."""
    guide = "4cfc97c1c6133ee0bde1ac922404b821ae7d7b85407b5cc926b0b8f0a04b66ba"
    (tmp_path / "Scripts").mkdir()
    for name in ("Scripts/reviewer.sha256", "Scripts/reviewer.md"):
        (tmp_path / name).write_bytes(_blob(release, name))
    pins = reviewer.approved(tmp_path / "Scripts/reviewer.sha256", inventory)
    for line in pins.decode("ascii").splitlines():
        name = line.split("  ")[1]
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_blob(release, name))
    _verify_sources(tmp_path, revision, inventory)
    with pytest.raises(ValueError, match="Review required"):
        reviewer.payload(tmp_path)
    monkeypatch.setattr(reviewer, "REVISION", revision)
    monkeypatch.setattr(reviewer, "INVENTORY", inventory)
    monkeypatch.setattr(reviewer, "GUIDE", guide)
    _verify_rebuild(tmp_path, revision, inventory, expected)
