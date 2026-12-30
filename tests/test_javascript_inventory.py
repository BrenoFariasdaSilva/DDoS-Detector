"""Verify callable discovery without a browser or evaluation of source text."""

import pytest

from Scripts.javascript_inventory import javascript_sites


def test_bindings() -> None:
    """Retain repeated accessors, nested callbacks and Unicode byte offsets."""
    source = """class Grid {
    get rows() { return []; }
    set rows(value) {}
    #reset() {}
}
const résumé = () => items.map(item => item.id);
async function* chunks() {}
"""
    sites = javascript_sites("sample.js", source)
    assert [(s.name, s.ordinal) for s in sites] == [
        ("Grid", 1),
        ("Grid.rows", 1),
        ("Grid.rows", 2),
        ("Grid.#reset", 1),
        ("résumé", 1),
        ("résumé.<anonymous>", 1),
        ("chunks", 1),
    ]
    assert (sites[4].line, sites[4].column) == (6, len("const résumé = ".encode()))


def test_invalid_javascript() -> None:
    """A partial syntax tree must not supply a passing denominator."""
    with pytest.raises(ValueError, match="broken.js"):
        javascript_sites("broken.js", "function valid() {} function broken(")


def test_adjacent_evidence() -> None:
    """Keep evidence local to one callable and ignore unrelated or empty prose."""
    source = """/** Transform the collection. */
export const transform = () => list.map(/** Return the key. */ value => value.key);
/** */
function empty() {}
/** Detached. */

function other() {}
/** Several bindings. */
let left = function() {}, right = function*() {};
// Ordinary comment.
class Model {
    /** Read the score. */
    score() {}
}
"""
    assert [site.jsdoc for site in javascript_sites("sample.js", source)] == [
        "/** Transform the collection. */",
        "/** Return the key. */",
        None,
        None,
        None,
        None,
        None,
        "/** Read the score. */",
    ]


def test_script_locations() -> None:
    """Use file coordinates and shared occurrence counts across script blocks."""
    source = "ñ<script>function f(){}</script>\n<script type=module>\nfunction f(){}</script>"
    first, second = javascript_sites("sample.html", source)
    assert (first.line, first.column, first.ordinal) == (1, len("ñ<script>".encode()), 1)
    assert (second.line, second.column, second.ordinal) == (3, 0, 2)


@pytest.mark.parametrize(
    "path, source",
    [
        ("empty.js", " "),
        ("unknown.ts", "let x = 2"),
        ("external.html", "<script src='file.js'></script>"),
        ("inline.html", "<a onclick='handler()'>"),
        ("type.html", "<script type='custom'>f()</script>"),
        ("broken.html", "<script>function f() {}"),
        ("partial.html", "<script src='partial.js'"),
        ("short.html", "<script/>"),
        ("broken.svg", "<svg>"),
        ("active.svg", "<svg><script>f()</script></svg>"),
        ("url.svg", "<svg><a href='java&#10;script:f()'/></svg>"),
    ],
)
def test_unsupported_inputs(path: str, source: str) -> None:
    """Require deterministic path diagnostics for unsafe or unrecognized inputs."""
    with pytest.raises(ValueError, match=path):
        javascript_sites(path, source)


def test_assignment_bindings() -> None:
    """Separate event handlers and class fields from nested anonymous callbacks."""
    source = """/** Redraw. */
search.oninput = () => rows.map(row => row.value);
search.oninput = (() => reset());
/** Update. */ const update = (() => reset());
class Grid { /** Render. */ render = () => 1; }
const handlers = { /** Read. */ get: x => x };
"""
    sites = javascript_sites("bindings.js", source)
    assert [(s.name, s.ordinal, s.jsdoc) for s in sites] == [
        ("search.oninput", 1, "/** Redraw. */"),
        ("search.oninput.<anonymous>", 1, None),
        ("search.oninput", 2, None),
        ("update", 1, "/** Update. */"),
        ("Grid", 1, None),
        ("Grid.render", 1, "/** Render. */"),
        ("get", 1, "/** Read. */"),
    ]
