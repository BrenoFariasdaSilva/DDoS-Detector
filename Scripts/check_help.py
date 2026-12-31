"""Check public help coverage from a trusted development checkout."""

import sys

from Scripts.help_options import ENTRY, options, section


def main(argv: list[str]) -> int:
    """Print offline help or run the local check and return its process status."""
    arguments = options()
    if "-h" in argv or "--help" in argv:
        argv = ["--help"]
    args = arguments.parser.parse_args(argv)
    if args.help:
        print(arguments.parser.format_usage().strip())
        print(section(arguments))
        print(
            "Run with Python 3.12 in a trusted checkout with local Git history and GNU Make on POSIX.\n"
            "Inspect tracked working files including edits. Keep them stable during the check.\n"
            "Probe reviewed root help in a temporary fixture. No fetch, setup or project recipes.\n"
            "Writes JSON to stdout for this host only. Redirect it outside the checkout.\n"
            "Exit 0 for a passing policy, 1 for coverage failure, 2 for invalid input or unavailable evidence.\n"
            f"Example: {ENTRY}\n"
            f"Example: {ENTRY} --base 5571a611b6963e2c67962d59d154f91333a0fccd --final"
        )
        return 0

    from Scripts.help_verification import run

    return run(args.base, final=args.final)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
