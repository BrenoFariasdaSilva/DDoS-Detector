"""Check Make source discovery without expanding variables or invoking recipes."""

import pytest

from Scripts.make_inventory import make_sites


def test_conditional_definitions() -> None:
    """Retain both branches, repeated bindings, continuation text and adjacent evidence."""
    source = """ifdef OS
# Run the configured program.
RUN = echo $(1) \\
  $(2)
else
define RUN
echo fallback
endef
endif
"""
    first, second = make_sites("Makefile", source)
    assert (first.name, first.line, first.ordinal) == ("RUN", 3, 1)
    assert first.contract == "Run the configured program."
    assert "$(2)" in first.source
    assert (second.name, second.line, second.ordinal, second.source) == ("RUN", 6, 2, "echo fallback")
    assert second.contract is None


@pytest.mark.parametrize("source", ["", "define X\nx", "endef", "ifdef X", "else", "endif", "define $(name)\nx\nendef"])
def test_invalid_make(source: str) -> None:
    """Block incomplete structures and dynamic declaration names."""
    with pytest.raises(ValueError, match="review.mk"):
        make_sites("review.mk", source)


def test_nested_calls() -> None:
    """Check forward references and keep commands in shell expansions inert."""
    source = """outer = $(call inner,$(shell printf ok))
inner = echo $(1)
run:
\t$(call outer)
"""
    outer, program, inner = make_sites("build.mk", source)
    assert (outer.name, inner.name) == ("outer", "inner")
    assert (program.kind, program.line, program.column, program.source) == ("shell", 1, 21, "printf ok")


@pytest.mark.parametrize(
    "expression", ["$(call missing,x)", "$(call $(name),x)", "$(eval $(new_rule))", "$(call ok,$(value x)"]
)
def test_invalid_expansions(expression: str) -> None:
    """A missing call target or unresolved definition must block discovery."""
    with pytest.raises(ValueError, match="build.mk:2"):
        make_sites("build.mk", "ok = echo ok\nouter = " + expression)


def test_embedded_interpreters() -> None:
    """Preserve Make arguments in program source and ignore pip constraint flags."""
    source = """PYTHON = python
define CHECK
\t"$(PYTHON)" -W error -c "print('$(1)')"
endef
check:
\t@python -m pip install -c requirements.txt
\t@python -c \\
    'def example(): pass'
"""
    _, _, template, literal = make_sites("Makefile", source)
    assert (template.name, template.line, template.source) == ("CHECK.<python>", 3, "print('$(1)')")
    assert template.references == ("1",)
    assert (literal.line, literal.column, literal.source) == (8, 4, "def example(): pass")


@pytest.mark.parametrize("source", ['x:\n\tpython -c "$(UNKNOWN)"', 'x:\n\t$(TOOL) -c "x"'])
def test_program_resolution(source: str) -> None:
    """Reject an unbound program fragment or interpreter before downstream parsing."""
    with pytest.raises(ValueError, match="Makefile"):
        make_sites("Makefile", source)


def test_assignment_and_recipe_contexts() -> None:
    """Separate Make bindings from recipe-local variables and keep token coordinates."""
    source = """RUN = python -c 'print(1)' # $(call ignored)
test: STEP := python -c 'print(2)'
test:
\tX=3 python -c 'print(3)'
next: ; @python -c 'print(4)'
"""
    sites = make_sites("M", source)
    assert [s.name for s in sites if s.kind == "binding"] == ["RUN", "test.STEP"]
    programs = [s for s in sites if s.kind == "python"]
    assert [s.source for s in programs] == [f"print({i})" for i in range(1, 5)]
    for site in programs:
        assert source.splitlines()[site.line - 1][site.column] == "'"


@pytest.mark.parametrize("text", ["$(NAME) = code", "missing separator", "X != echo value", "x:\n\tpython -c '$(1)'"])
def test_unsupported_statements(text: str) -> None:
    """Prevent dynamic assignments or unbound recipe arguments from passing unnoticed."""
    with pytest.raises(ValueError, match="M:"):
        make_sites("M", text)


def test_nested_parentheses() -> None:
    """Retain the entire shell probe for downstream parsing of its nested Python."""
    _, probe = make_sites("M", "X := $(shell python -c 'print(1)')")
    assert probe.source == "python -c 'print(1)'"
    with pytest.raises(ValueError, match="M:"):
        make_sites("M", "x:\n\t$(PYTHON) -c 'pass'")


def test_program_flags_and_columns() -> None:
    """Read quoted switches and expression-printing options without shifting coordinates."""
    source = """export port = x
run:
\tnode -p '() => 1'
\tnode --print '() => 2'
\tpython '-c' 'pass'
"""
    port, *programs = make_sites("M", source)
    assert port.column == 7
    assert [s.source for s in programs] == ["() => 1", "() => 2", "pass"]


@pytest.mark.parametrize("text", ["ifeq ($(call missing),x)\nendif", "run:\n\tpython <<'PY'\n\tpass\n\tPY"])
def test_unsupported_context(text: str) -> None:
    """Reject unresolved conditionals and unsupported multi-recipe program text."""
    with pytest.raises(ValueError, match="M:"):
        make_sites("M", text)


def test_recipe_prefixes_and_options() -> None:
    """Preserve offsets through stacked command prefixes and reject ambiguous flags."""
    (site,) = make_sites("M", "run:\n\t-@python -c 'pass'")
    assert (site.source, site.column) == ("pass", 13)
    with pytest.raises(ValueError, match="M:2"):
        make_sites("M", "run:\n\tpython $(FLAGS) -c 'def example(): pass'")
