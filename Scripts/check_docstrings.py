"""Forward literal Make arguments to the read-only documentation regression check."""

import os
import shlex
import sys

from Scripts.documentation_report import main, parser

if __name__ == "__main__":
    try:
        arguments = shlex.split(os.environ.get("ARGS", ""))
    except ValueError:
        parser(check=True).error("invalid quoting in ARGS")
    raise SystemExit(main([*arguments, *sys.argv[1:]], check=True))
