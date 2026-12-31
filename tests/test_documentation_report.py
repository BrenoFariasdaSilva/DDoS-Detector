"""Exercise the documentation command on isolated snapshots without running fixture code."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from Scripts import language_inventory
from Scripts.documentation_report import Options, main, options, parser
from Scripts.embedded_inventory import Inventory
from Scripts.language_inventory import LanguageInventory
from Scripts.python_contracts import contracts


def snapshot(source: bytes) -> LanguageInventory:
    """Model one tracked host with the same static contracts and digest as the repository reader."""
    items = tuple(contracts("example.py", source, "checkout"))
    return LanguageInventory(
        "checkout",
        {"example.py": "Python"},
        {},
        [item.site for item in items],
        [],
        [],
        [],
        Inventory((), (), ()),
        items,
        source_digests={"example.py": sha256(source).hexdigest()},
    )


def test_explicit_options(tmp_path: Path) -> None:
    """Preserve false and zero over selected values and ignore unselected files."""
    path = tmp_path / "config.yaml"
    path.write_text("documentation: {format: json, details: true, limit: 5}")
    args = ["--config", str(path)]
    command = parser()
    assert options(command.parse_args([])) == Options()
    assert options(command.parse_args(args)) == Options(format="json", limit=5)
    assert options(command.parse_args([*args, "--limit", "0", "--no-details"])) == Options("json", False, 0)


@pytest.mark.parametrize("section", ["[]", "{limit: false}", "{details: 1}", "{limit: 1, limit: 2}", "{extra: 0}", "["])
def test_invalid_settings(tmp_path: Path, section: str) -> None:
    """Reject malformed, unknown, duplicated and mistyped options even if the CLI overrides them."""
    path = tmp_path / "settings"
    path.write_text("documentation: " + section)
    with pytest.raises(SystemExit) as stop:
        main(["--config", str(path), "--limit", "0"])
    assert stop.value.code == 2


def test_command(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep totals stable across renderings and fail on stale, repeated, empty and unmapped inputs."""
    source = b'"""Record the result."""\nraise RuntimeError'

    def read(root: Path, revision: str | None) -> LanguageInventory:
        """Parse the selected fixture and check that default discovery uses the checkout."""
        assert root == Path.cwd() and revision is None
        return snapshot(source)

    monkeypatch.setattr(language_inventory, "language_inventory", read)
    assert main([]) == 0
    assert "direct_present=1" in capsys.readouterr().out
    source = b'"""Module."""\ndef f(x):\n    """:param old: Previous value."""\n'
    assert main([]) == 1
    assert "unknown parameter old" in capsys.readouterr().out
    source = b'"""Repeated."""\ndef f():\n    """Repeated."""\nvalue = lambda: None'
    args = ["--format", "json"]
    assert main(args) == 1
    output = capsys.readouterr().out
    assert main(args) == 1 and capsys.readouterr().out == output
    report = json.loads(output)
    assert len(report["diagnostics"]) == 3
    assert report["totals"]["flagged"] == 2 and report["totals"]["missing"] == 1
    assert main([*args, "--limit", "1"]) == 1
    limited = json.loads(capsys.readouterr().out)
    assert len(limited["diagnostics"]) == 1 and limited["totals"] == report["totals"]
    assert main([*args, "--no-details"]) == 1
    assert json.loads(capsys.readouterr().out)["diagnostics"] == []
    source = b'"""   """'
    assert main([]) == 1
    assert "blank" in capsys.readouterr().out
    source = b"("
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2
