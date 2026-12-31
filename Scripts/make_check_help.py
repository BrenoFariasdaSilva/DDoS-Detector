"""Launch help verification with literal Make arguments, without shell evaluation."""

import os
import shlex
import sys

from Scripts.check_help import main
from Scripts.help_options import options


def launch() -> int:
    """Read the exported argument list and reject incomplete quoting before verification."""
    try:
        arguments = shlex.split(os.environ.get("ARGS", ""))
    except ValueError:
        options().parser.error("invalid quoting in ARGS")
    return main([*arguments, *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(launch())
