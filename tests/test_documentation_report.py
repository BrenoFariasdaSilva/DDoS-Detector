"""Exercise the documentation command on isolated snapshots without running fixture code."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from Scripts import language_inventory
from Scripts.browser_inventory import browser_programs
from Scripts.contract_evidence import contract_evidence
from Scripts.documentation_mappings import mapping_line
from Scripts.documentation_regressions import regressions
from Scripts.documentation_totals import Summary, summarize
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


def test_balanced_regressions() -> None:
    """Detect a lost nested contract even when another fix preserves total coverage."""
    old = b'"""Describe this module."""\ndef outer():\n def inner():\n  """Read the record."""'
    new = b'"""Describe this module."""\ndef outer():\n """Run the reader."""\n def inner(): pass'
    before, after = summarize(snapshot(old)), summarize(snapshot(new))
    assert before.totals == after.totals
    (loss,) = regressions(before, after)
    assert (loss.identity.name, loss.line, loss.code) == ("outer.inner", 4, "missing")
    assert not regressions(before, summarize(snapshot(b"\n\n" + old)))
    assert not regressions(before, summarize(snapshot(old.replace(b" def inner", b' """Run."""\n def inner'))))


def test_lexical_replacements() -> None:
    """Reject shrinking inventories and renames independently of newly covered additions."""
    source = b"def f(): pass\ndef f(): pass\n"
    before = summarize(snapshot(source))
    after = summarize(snapshot(b'def f(): pass\ndef g(): """Describe input."""'))
    (removed,) = regressions(before, after)
    assert (removed.identity.name, removed.identity.ordinal, removed.code) == ("f", 2, "removed")
    assert regressions(before, summarize(snapshot(b"def f(): pass"))) == (removed,)
    replaced = summarize(snapshot(source.replace(b"f()", b"_private()")))
    changes = regressions(before, replaced)
    assert [item.code for item in changes] == ["missing", "missing", "removed", "removed"]
    assert changes == regressions(before, replaced._replace(details=replaced.details[::-1]))


def test_new_structural_findings() -> None:
    """Report new placeholders and parameter defects while allowing smaller duplicate groups."""
    before = summarize(snapshot(b'"""Read samples."""'))
    after = summarize(snapshot(b'"""TODO."""\ndef parse(x):\n """Read a row.\n :param y: Sample.\n """'))
    assert {item.code for item in regressions(before, after)} == {"placeholder", "parameters"}
    repeated = b'"""Read samples."""\ndef f(): """Read samples."""\ndef g(): """Read samples."""'
    smaller = repeated.replace(b'def g(): """Read samples.', b'def g(): """Parse values.')
    assert not regressions(summarize(snapshot(repeated)), summarize(snapshot(smaller)))
    (change,) = regressions(summarize(snapshot(smaller)), summarize(snapshot(repeated)))
    assert change.identity.name == "g" and change.code == "duplicate"


def test_indirect_losses() -> None:
    """Keep anonymous ordinals distinct and detect deletion of an indirect mapping."""
    report = snapshot(b"a = lambda: 1\nb = lambda: 2")
    second = next(row for row in contract_evidence(report) if row.identity.ordinal == 2)
    covered = summarize(report, mapping_line(second, "No direct slot.", "Return the second sample."))
    (lost,) = regressions(covered, summarize(report))
    assert lost.code == "missing" and lost.identity == second.identity


def test_projection_order() -> None:
    """Keep repeated projection ranks across digit boundaries and preserve nesting depth."""
    report = snapshot(b"a = lambda: 1\nb = lambda: 2")
    first_site = next(row for row in contract_evidence(report) if row.identity.kind == "Lambda")
    original = summarize(report, mapping_line(first_site, "Expression binding.", "Return one."))

    def relocate(first: int, second: int, nested: str = "") -> Summary:
        """Project anonymous rows into separate programs in one physical host."""
        rows = []
        for row in original.details:
            if row.identity.kind == "Lambda":
                line = (first, second)[row.identity.ordinal - 1]
                key = row.identity._replace(program=f"example.py:{line}:4{nested}@{line}", ordinal=1)
                row = row._replace(identity=key, line=line)
            rows.append(row)
        return original._replace(details=tuple(rows))

    before = relocate(9, 10)
    assert not regressions(before, relocate(10, 11))
    changes = regressions(before, relocate(10, 11, ":1:5"))
    assert sorted(change.code for change in changes) == ["missing", "removed", "removed"]


def test_invalid_comparison_inputs() -> None:
    """Fail closed on empty, inconsistent, duplicate or unsupported program identities."""
    base = summarize(snapshot(b"def f(): pass"))
    left, right = base.details
    for invalid in (
        base._replace(details=()),
        base._replace(languages={}),
        base._replace(details=(left, left)),
        base._replace(details=(left, right._replace(identity=right.identity._replace(program="other.py")))),
    ):
        with pytest.raises(ValueError):
            regressions(base, invalid)


def test_inserted_occurrences() -> None:
    """Prevent an inserted declaration from inheriting the displaced definition's gap."""
    before = summarize(snapshot(b"def f(x): return x"))
    added = b'def f(x,y): return y\ndef f(x):\n """Return x unchanged."""\n return x'
    after = summarize(snapshot(added))
    (gap,) = regressions(before, after)
    assert (gap.code, gap.identity.ordinal) == ("missing", 1)
    complete = added.replace(b" return y", b' """Return the second input."""')
    assert not regressions(before, summarize(snapshot(complete)))

    original = snapshot(b"old = lambda: 1")
    expanded = snapshot(b"new = lambda: 2\nold = lambda: 1")
    second = next(row for row in contract_evidence(expanded) if row.identity.ordinal == 2)
    covered = summarize(expanded, mapping_line(second, "Anonymous binding.", "Return the original sample."))
    (gap,) = regressions(summarize(original), covered)
    assert (gap.code, gap.identity.ordinal) == ("ambiguous", 1)


def test_inserted_browser_callback() -> None:
    """Reject a new leading browser callback when only the displaced callback has a mapping."""

    def browser(source: bytes) -> LanguageInventory:
        """Attach parsed callback sites without invoking the browser."""
        programs = browser_programs("example.py", source.decode())
        return snapshot(source)._replace(embedded=Inventory((), tuple(programs), ()))

    first = b'page.evaluate("() => 1")'
    before = summarize(browser(first))
    expanded = browser(b'page.evaluate("() => 2")\n' + first)
    second = next(row for row in contract_evidence(expanded) if row.identity.program.endswith(":2.js"))
    after = summarize(expanded, mapping_line(second, "Browser callback.", "Return the first value."))
    (gap,) = regressions(before, after)
    assert gap.code == "ambiguous" and gap.identity.program.endswith(":1.js")


@pytest.mark.parametrize("prefix", ["fence", "regression", "2:RUN"])
def test_inserted_program(prefix: str) -> None:
    """Keep reader sequence numbers out of the decision to inherit unresolved gaps."""

    def project(report: LanguageInventory) -> Summary:
        """Model an ordered pair of projections where only the last one is documented."""
        rows = contract_evidence(report)
        mapping = mapping_line(rows[1], "Anonymous binding.", "Return the later value.") if len(rows) == 3 else ""
        result = summarize(report, mapping)
        details = []
        for row in result.details:
            if row.identity.kind == "Lambda":
                key = row.identity._replace(program=f"example.py:{prefix}:{row.identity.ordinal}@0", ordinal=1)
                row = row._replace(identity=key)
            details.append(row)
        return result._replace(details=tuple(details))

    old = project(snapshot(b"x=lambda:1"))
    new = project(snapshot(b"y=lambda:2\nx=lambda:1"))
    (gap,) = regressions(old, new)
    assert gap.code == "ambiguous"


def test_comparison_settings(tmp_path: Path) -> None:
    """Validate all comparison inputs and allow explicit CLI values over a selected profile."""
    config = tmp_path / "profile"
    config.write_text("documentation: {base: '" + "a" * 40 + "', base_mappings: old, limit: 4}")
    command = parser()
    selected = options(command.parse_args(["--config", str(config), "--base", "b" * 40, "--limit", "0"]))
    assert selected == Options(base="b" * 40, base_mappings="old")
    for args in (["--base-mappings", "old"], ["--base", "HEAD"], ["--base", "a" * 40, "--base-mappings", " "]):
        with pytest.raises(SystemExit) as stop:
            main(args)
        assert stop.value.code == 2
    config.write_text("documentation: {base: false}")
    with pytest.raises(ValueError):
        options(command.parse_args(["--config", str(config), "--base", "b" * 40]))


def test_comparison_output(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Keep statuses independent of display limits and use separate mapping files at each revision."""
    from Scripts import documentation_history, documentation_report

    base, tip, common = "a" * 40, "b" * 40, "c" * 40
    previous = summarize(snapshot(b"def f(): pass"))._replace(revision=common)
    current = previous._replace(revision=tip)
    calls = []

    def resolve(root: Path, target: str, revision: str | None) -> str:
        """Require the two requested tips and select their distinct common ancestor."""
        assert root == Path.cwd() and target == base and revision == tip
        return common

    def read(revision: str | None, mappings: str | None) -> Summary:
        """Record mapping selection and supply the matching verified fixture summary."""
        calls.append((revision, mappings))
        return previous if revision == common else current

    monkeypatch.setattr(documentation_history, "merge_base", resolve)
    monkeypatch.setattr(documentation_report, "_snapshot", read)
    args = ["--revision", tip, "--base", base, "--mappings", "new", "--base-mappings", "old"]
    assert main(args) == 0
    assert calls == [(common, "old"), (tip, "new")]
    assert "regressions=0" in capsys.readouterr().out
    current = summarize(snapshot(b"def _new(): pass"))._replace(revision=tip)
    assert main(args) == 1
    text = capsys.readouterr().out
    assert "regressions=2" in text and "removed" in text and "_new" in text
    args.extend(["--format", "json", "--limit", "1"])
    assert main(args) == 1
    result = capsys.readouterr().out
    assert main(args) == 1 and capsys.readouterr().out == result
    data = json.loads(result)
    assert data["merge_base"] == common and data["revision"] == tip
    assert data["regressions"] == 2 and len(data["diagnostics"]) == 1
    assert main([*args, "--no-details"]) == 1
    assert json.loads(capsys.readouterr().out) == dict(data, diagnostics=[])
    assert main([*args, "--limit", "0"]) == 1
    assert len(json.loads(capsys.readouterr().out)["diagnostics"]) == 2
    current = current._replace(details=())
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 2
