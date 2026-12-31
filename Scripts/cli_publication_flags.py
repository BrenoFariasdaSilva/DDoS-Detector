"""Read the reviewed publication action declarations without importing the publisher."""

import argparse
import ast
from hashlib import sha256

# Review the complete module before renewing this pin. The equivalent
# parser below relies on the global argparse binding, main's registration
# order, argument defaults and guards before account or report handling.
_SOURCE = "60345c6ce50d26cdfc2833c4a813a115bd2e4b9ded4bce1e888bf2b66b5efe24"


def publication_actions(source: bytes) -> argparse.ArgumentParser:
    """Reproduce only the action selector from reviewed zenodo_publish.py bytes.

    Reject any unreviewed change except checkout line endings. Extract
    literal flag names without compiling or executing any source statements.
    The pinned loop registers one flag per action without aliases, removes
    two leading dashes for its constant and leaves the selector optional.
    Supply full action names only. Abbreviations and non-action options
    belong to the complete parser, outside this projection.
    """
    data = source.replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        raise ValueError("review publication declarations and guards")
    module = ast.parse(data)
    (main,) = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "main"]
    (loop,) = [
        node
        for node in main.body
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "flag"
    ]
    flags = ast.literal_eval(loop.iter)
    parser = argparse.ArgumentParser(prog="zenodo-actions", add_help=False)
    action = parser.add_mutually_exclusive_group()
    for flag in flags:
        action.add_argument(flag, dest="action", action="store_const", const=flag[2:])
    return parser
