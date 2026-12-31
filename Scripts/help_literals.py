"""Encode offline help as inert GNU Make definitions during development."""

from collections.abc import Iterable
import re


def _variable(target: str) -> str:
    """Use a literal target suffix that cannot close or redirect a Make reference."""
    if type(target) is not str or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", target):
        raise ValueError("invalid page target")
    return "HELP_PAGE_" + target


def _block(target: str, page: str) -> str:
    """Reject definition boundaries, continuations and nonprinting text before encoding."""
    variable = _variable(target)
    if type(page) is not str or not page.strip() or page.endswith("\n"):
        raise ValueError(f"invalid page for {target}")
    for line in page.split("\n"):
        if not line.isprintable() or line.rstrip().endswith("\\"):
            raise ValueError(f"unsafe line for {target}")
        if re.match(r"(?:(?:override|export|private) +)*(?:define|endef)\b", line.lstrip()):
            raise ValueError(f"definition boundary for {target}")
    contract = f"# Contract: Store literal help for {target}. Read only through the Make value function."
    return f"\n{contract}\noverride define {variable}\n{page}\nendef\n"


def encode_pages(pages: Iterable[tuple[str, str]]) -> bytes:
    """Build one sorted UTF-8 region, rejecting empty input and duplicate targets.

    Insert the bytes only at a top-level line boundary in the help branch.
    Read definitions exclusively through page_reference to avoid expansion.
    """
    blocks = {}
    for target, page in pages:
        block = _block(target, page)
        if target in blocks:
            raise ValueError(f"duplicate page for {target}")
        blocks[target] = block
    if not blocks:
        raise ValueError("no help pages")
    return "".join(blocks[name] for name in sorted(blocks)).encode("utf-8")


def page_reference(target: str) -> str:
    """Return a literal output directive without evaluating the definition body."""
    return "$(info $(value " + _variable(target) + "))"


def verify_pages(region: bytes, pages: Iterable[tuple[str, str]]) -> None:
    """Reject byte drift in a generated region, including line ending changes."""
    if type(region) is not bytes or region != encode_pages(pages):
        raise ValueError("stale help pages")
