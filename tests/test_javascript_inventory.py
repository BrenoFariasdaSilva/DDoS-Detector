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
