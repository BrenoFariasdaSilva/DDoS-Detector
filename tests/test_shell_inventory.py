"""Exercise static shell inventory with synthetic scripts and nested commands."""

import pytest

from Scripts.shell_inventory import shell_sites


def test_function_forms() -> None:
    """Keep lexical scope and source order without treating comment text as code."""
    source = """# fake() { echo no; }
function sample {
  inner() { :; }
  function inner() { :; }
}
echo 'quoted() { :; }'
"""
    sites = shell_sites("sample.sh", source)
    assert [(s.path, s.name, s.ordinal, s.line, s.column) for s in sites] == [
        ("sample.sh", "sample", 1, 2, 0),
        ("sample.sh", "sample.inner", 1, 3, 2),
        ("sample.sh", "sample.inner", 2, 4, 2),
    ]


@pytest.mark.parametrize("source", [" ", "unfinished() {", "python - <<'END'\nprint(1)\n"])
def test_invalid_shell(source: str) -> None:
    """Reject whitespace and incomplete syntax with a path diagnostic."""
    with pytest.raises(ValueError, match="broken.sh"):
        shell_sites("broken.sh", source)


def test_interpreter_arguments() -> None:
    """Separate interpreter literals from downloader switches and pip constraints."""
    source = """wget -c "$URL"
python -m pip install -c requirements.txt
run() { env X=y /bin/bash -ec 'inner() { :; }'; }
"$py" -c "import example"
exec node -e 'function draw() {}'
"""
    sites = shell_sites("example.sh", source, aliases={"$py": "python"})
    assert [(s.name, s.kind, s.source) for s in sites] == [
        ("run", "function", None),
        ("run.<shell>", "shell", "inner() { :; }"),
        ("<python>", "python", "import example"),
        ("<javascript>", "javascript", "function draw() {}"),
    ]


@pytest.mark.parametrize("source", ['bash -c "$code"', "python -c", 'eval "$command"', '"$tool" -c code'])
def test_unknown_programs(source: str) -> None:
    """Prevent silently accepting computed script arguments."""
    with pytest.raises(ValueError, match="example.sh:1"):
        shell_sites("example.sh", source)


def test_quoted_heredoc() -> None:
    """Keep quoted program text and offsets for downstream language readers."""
    source = """python -W error - "$scratch" <<'PY'
def calc():
    return "$literal"
PY
bash <<"SH"
inner() { :; }
SH
"""
    first, second = shell_sites("workflow.sh", source)
    assert (first.line, first.column, first.kind) == (2, 0, "python")
    assert first.source == 'def calc():\n    return "$literal"\n'
    assert (second.line, second.kind, second.source) == (6, "shell", "inner() { :; }\n")
    assert second.source is not None
    assert shell_sites("nested.sh", second.source)[0].name == "inner"


@pytest.mark.parametrize(
    "source",
    [
        "python <<PY\n$payload\nPY\n",
        "python <<'PY'\n\nPY\n",
        "cat <<'PY' | python\nx\nPY\n",
        "bash <<< $code",
        "cat script | bash",
        '"$unknown" - <<\'END\'\nfoo\nEND\n',
    ],
)
def test_unresolved_redirects(source: str) -> None:
    """Refuse implicit input transformations and unknown program languages."""
    with pytest.raises(ValueError, match="sample.sh"):
        shell_sites("sample.sh", source)


@pytest.mark.parametrize(
    "source",
    [
        'python -c"$text"',
        'env -i bash -c "$text"',
        'python -c "a"\\\n"b"',
        'bash -ce "$text"',
        'node --eval="$text"',
        'sh < "$script"',
        'source <(generate)',
        'python -c "$input" | cat',
        'bash "$flag" "$payload"',
    ],
)
def test_unresolved_spellings(source: str) -> None:
    """Block wrappers, redirections and option spellings that can hide code."""
    with pytest.raises(ValueError, match="sample.sh:1"):
        shell_sites("sample.sh", source)


def test_heredoc_whitespace() -> None:
    """Preserve indentation and initial blank lines even when Python would reject them."""
    (site,) = shell_sites("cmd.sh", "python <<'PY'\n\n   def f(): pass\nPY\n")
    assert (site.source, site.line, site.column) == ("\n   def f(): pass\n", 2, 0)


@pytest.mark.parametrize("wrapper", ["/usr/bin/env", "env -u VAR", "env --unset=VAR"])
def test_environment_wrappers(wrapper: str) -> None:
    """Find literal code after path-qualified wrappers and environment controls."""
    (site,) = shell_sites("cmd.sh", f"{wrapper} python -c 'def f(): pass'")
    assert site.source == "def f(): pass"


@pytest.mark.parametrize(
    "command",
    [
        "bash -o pipefail -c",
        "bash -O extglob -c",
        "python --check-hash-based-pycs always -c",
        "node --require fs -e",
        "node --input-type module -e",
    ],
)
def test_option_operands(command: str) -> None:
    """Distinguish a consumed option operand from the interpreter's script path."""
    with pytest.raises(ValueError, match="sample.sh:1"):
        shell_sites("sample.sh", command + ' "$payload"')
    (site,) = shell_sites("sample.sh", command + " 'literal'")
    assert site.source == "literal"
    assert shell_sites("sample.sh", 'node app.js -e "$payload"') == []
