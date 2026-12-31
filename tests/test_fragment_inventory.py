"""Exercise exact host selection and reviewed fixture boundaries."""

from hashlib import sha256

import pytest

from Scripts.fragment_inventory import Hole, Review, fragment_at, reviewed_declarations


def test_adjacent() -> None:
    """Keep interpolation syntax and original CRLF bytes despite string folding."""
    expression = """'start'  # one
  f'{danger()!r}end'""".replace("\n", "\r\n")
    host = f"é=({expression})"
    fragment = fragment_at("host.py", host, 1, 4)
    assert fragment.key.digest == sha256(expression.encode()).hexdigest()
    assert fragment.parts == ("start", Hole("{danger()!r}"), "end")


@pytest.mark.parametrize("expression", ["name", "42", "b'bytes'", "f'{value:02}'"])
def test_reject_input(expression: str) -> None:
    """Require ordinary text literals or supported interpolation syntax."""
    with pytest.raises(ValueError, match="host.py:1:0"):
        fragment_at("host.py", expression, 1, 0)


def test_reviewed_operands() -> None:
    """Preserve nested declarations while replacing only approved data operands."""
    host = """f'''
    def outer():
        def inner():
            return {danger()!r}
        return inner
    '''"""
    fragment = fragment_at("host.py", host, 1, 0)
    review = Review(fragment.key, (Hole("{danger()!r}"),), "dedent")
    sites = reviewed_declarations("host.py", host, "rev", review)
    assert [site.name for site in sites] == ["<module>", "outer", "outer.inner"]
    assert sites[-1].path == "host.py:1:0"
    with pytest.raises(ValueError, match="stale"):
        reviewed_declarations("other.py", host, "rev", review)
    with pytest.raises(ValueError, match="stale"):
        reviewed_declarations("host.py", host.replace("inner", "other"), "rev", review)
    with pytest.raises(ValueError, match="incomplete"):
        reviewed_declarations("host.py", host, "rev", Review(fragment.key))


@pytest.mark.parametrize("source", ["def {value}(): pass", "x = '{value}'", "{value} = 1", "prefix{value}"])
def test_unsafe_roles(source: str) -> None:
    """Do not replace binding names, string contents or partial identifiers."""
    host = 'f"' + source + '"'
    review = Review(fragment_at("host.py", host, 1, 0).key, (Hole("{value}"),))
    with pytest.raises(ValueError, match="operands"):
        reviewed_declarations("host.py", host, "rev", review)


def test_nested_shell() -> None:
    """Inspect exactly one literal Python input to the reviewed test interpreter."""
    script = """#!/bin/sh
exec "$TEST_PYTHON" -c 'f = lambda: 1' "$@"
"""
    host = repr(script)
    review = Review(fragment_at("host.py", host, 1, 0).key, mode="shell")
    sites = reviewed_declarations("host.py", host, "rev", review)
    assert [site.kind for site in sites] == ["Module", "Lambda"]


@pytest.mark.parametrize("script", ["echo ok", "python -c 'pass'; python -c 'pass'", "python -c \"$dynamic\""])
def test_ambiguous_shell(script: str) -> None:
    """Reject missing, multiple and expanding shell inputs."""
    host = repr(script)
    review = Review(fragment_at("host.py", host, 1, 0).key, mode="shell")
    with pytest.raises(ValueError, match="host.py:1:0"):
        reviewed_declarations("host.py", host, "rev", review)


def test_replacement() -> None:
    """Parse a checked partial replacement only with its explicit completion rule."""
    host = repr('if __name__ == "__main__":\n    send = lambda: None\n    """\n    This is the standard boilerplate')
    key = fragment_at("host.py", host, 1, 0).key
    with pytest.raises(SyntaxError):
        reviewed_declarations("host.py", host, "rev", Review(key))
    sites = reviewed_declarations("host.py", host, "rev", Review(key, mode="replacement"))
    assert [site.kind for site in sites] == ["Module", "Lambda"]


@pytest.mark.parametrize(
    "source",
    ["{value}", "{value}()", "class X({value}): pass", "def {value}(): pass\nprint(__fixture_operand_0)"],
)
def test_executable_substitutions(source: str) -> None:
    """Block executable uses and unrelated loads of a colliding placeholder."""
    host = "f" + repr(source)
    review = Review(fragment_at("host.py", host, 1, 0).key, (Hole("{value}"),))
    with pytest.raises(ValueError, match="operands"):
        reviewed_declarations("host.py", host, "rev", review)


@pytest.mark.parametrize("prefix", ["", "#!python\n", "#!python\r\n"])
def test_encoding(prefix: str) -> None:
    """Reject coding directives that would reinterpret the reviewed template bytes."""
    host = repr(prefix + "# coding: unicode_escape\n# \\ndef hidden(): pass\n")
    key = fragment_at("host.py", host, 1, 0).key
    with pytest.raises(ValueError, match="unsupported source encoding"):
        reviewed_declarations("host.py", host, "rev", Review(key))


def test_duplicate_program_names() -> None:
    """Keep repeated bindings separate even under a UTF-8 coding directive."""
    host = repr("# coding: utf-8\ndef check(): pass\ndef check(): pass")
    key = fragment_at("host.py", host, 1, 0).key
    _, first, second = reviewed_declarations("host.py", host, "rev", Review(key))
    assert first.name == second.name == "check"
    assert (first.ordinal, second.ordinal) == (1, 2)


@pytest.mark.parametrize(
    "source",
    [
        "exec({value})",
        "builtins.eval({value})",
        "compile({value}, 'name', 'exec')",
        "code = {value}; exec(code)",
        "unknown({value})",
        "unknown(code={value})",
        "subprocess.run(['python', '-c', {value}])",
    ],
)
def test_code_inputs(source: str) -> None:
    """Reject substitutions in code consumers and unreviewed argument positions."""
    host = "f" + repr(source)
    review = Review(fragment_at("host.py", host, 1, 0).key, (Hole("{value}"),))
    with pytest.raises(ValueError, match="operands"):
        reviewed_declarations("host.py", host, "rev", review)


def test_fixture_arguments() -> None:
    """Verify the supported path, boot and supervision argument positions together."""
    host = """f'''
    root = pathlib.Path({root!r})
    context = {{'argv': [{exe!r}, {script!r}]}}
    record = enroll(context, boot={boot!r})
    if attempt < {limit}:
        oom_supervisor.supervise({args!r}, {cwd!r}, policy)
    '''"""
    key = fragment_at("host.py", host, 1, 0).key
    holes = tuple(
        Hole(value) for value in ("{root!r}", "{exe!r}", "{script!r}", "{boot!r}", "{limit}", "{args!r}", "{cwd!r}")
    )
    (module,) = reviewed_declarations("host.py", host, "rev", Review(key, holes, "dedent"))
    assert module.kind == "Module"


@pytest.mark.parametrize("text", ["", "  ", "\n"])
def test_empty(text: str) -> None:
    """An empty fixture cannot count as a checked program."""
    host = repr(text)
    key = fragment_at("host.py", host, 1, 0).key
    with pytest.raises(ValueError, match="empty fragment"):
        reviewed_declarations("host.py", host, "rev", Review(key))


def test_forwarding_runner() -> None:
    """Read the inline command only when the forwarding tail is exactly as reviewed."""
    inline = 'exec "$REAL_PYTHON" -c "print(1)" "$@"\n'
    tail = 'exec "$REAL_PYTHON" "$@"\n'
    host = repr(inline + tail)
    review = Review(fragment_at("host.py", host, 1, 0).key, mode="shell-forward")
    assert len(reviewed_declarations("host.py", host, "rev", review)) == 1
    changed = repr(inline + tail + "other\n")
    unverified = Review(fragment_at("host.py", changed, 1, 0).key, mode="shell-forward")
    with pytest.raises(ValueError, match="forwarding command"):
        reviewed_declarations("host.py", changed, "rev", unverified)


def test_exit_argument() -> None:
    """Recognize a reviewed exit status without admitting a callable expression."""
    for operand in ("{status}", "{status}()"):
        host = "f" + repr(f"sys.exit({operand})")
        review = Review(fragment_at("host.py", host, 1, 0).key, (Hole("{status}"),))
        if operand.endswith("()"):
            with pytest.raises(ValueError, match="standalone"):
                reviewed_declarations("host.py", host, "rev", review)
        else:
            assert len(reviewed_declarations("host.py", host, "rev", review)) == 1


def test_nested_programs() -> None:
    """Retain separate module identities for literal child programs in Python fixtures."""
    host = repr('run([sys.executable, "-I", "-c", "pass"]); run(["python3", "-cpass"])')
    review = Review(fragment_at("host.py", host, 1, 0).key)
    sites = reviewed_declarations("host.py", host, "rev", review)
    assert [site.kind for site in sites] == ["Module"] * 3
    assert len({site.path for site in sites}) == 3


@pytest.mark.parametrize("tail", ['"-c", variable', '"-c"', '"-Icpass"', '"-c", ""', '*unknown'])
def test_unresolved_child(tail: str) -> None:
    """Refuse dynamic or unsupported nested interpreter inputs."""
    host = repr(f"run([sys.executable, {tail}])")
    review = Review(fragment_at("host.py", host, 1, 0).key)
    with pytest.raises(ValueError, match="nested"):
        reviewed_declarations("host.py", host, "rev", review)


@pytest.mark.parametrize("executable", ["python.exe", r"C:\Program Files\Python\PYTHON.EXE", "python3.12"])
def test_nested_paths(executable: str) -> None:
    """Count literal interpreter paths consistently across Windows and POSIX."""
    host = repr(f'run([{executable!r}, "-c", "pass"])')
    review = Review(fragment_at("host.py", host, 1, 0).key)
    sites = reviewed_declarations("host.py", host, "rev", review)
    assert [site.kind for site in sites] == ["Module", "Module"]


def test_nested_encoding() -> None:
    """Reject child encoding directives before decoding the child AST."""
    host = repr('run(["python.exe", "-c", "# coding: latin1\\npass"])')
    review = Review(fragment_at("host.py", host, 1, 0).key)
    with pytest.raises(ValueError, match="encoding"):
        reviewed_declarations("host.py", host, "rev", review)


def test_nested_alias() -> None:
    """Do not infer a dynamic command's language from an option spelling."""
    host = repr('run([python, "-c", "pass"])')
    review = Review(fragment_at("host.py", host, 1, 0).key)
    with pytest.raises(ValueError, match="unresolved nested interpreter"):
        reviewed_declarations("host.py", host, "rev", review)


def test_worker_exit_status() -> None:
    """Accept a single exit status in a raise statement and reject executable substitutions."""
    for statement in ("raise SystemExit({status})", "SystemExit({status})", "raise SystemExit({status}())"):
        host = "f" + repr(statement)
        review = Review(fragment_at("worker.py", host, 1, 0).key, (Hole("{status}"),))
        if statement == "raise SystemExit({status})":
            (site,) = reviewed_declarations("worker.py", host, "rev", review)
            assert site.kind == "Module"
        else:
            with pytest.raises(ValueError, match="standalone data operands"):
                reviewed_declarations("worker.py", host, "rev", review)
