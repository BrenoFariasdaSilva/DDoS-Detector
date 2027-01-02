"""Handle offline inspection of the fixed browser exercise without importing the dashboard or its workers."""

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Return a fresh help-only parser describing the dashboard fixtures, prerequisites and cleanup."""
    return argparse.ArgumentParser(
        prog="demo_dashboard_check.py",
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Verify demo scores, recovery evidence and real dashboard downloads.\n"
            "Use -h or --help alone for offline inspection. Mixed or repeated help exits with status 2.\n"
            "No operational flags, positional inputs, subcommands or dry run. Ordinary extra arguments\n"
            "are ignored and do not prevent execution. Make forwards no operational ARGS to this script."
        ),
        epilog=(
            "Run from the repository root with GNU Make on PATH and assertions enabled.\n"
            "Use the locked CPython 3.12 demo environment on Linux x86_64 or macOS arm64.\n"
            "Native Windows lacks required POSIX file locking and signal support. Check temporary\n"
            "space, loopback access and the Playwright Chromium installation if startup fails.\n\n"
            "No user YAML overrides. Child Make commands use this interpreter and a temporary\n"
            "--config fixture. An empty mapping selects the tiny CPU demo, synthetic demo-analysis\n"
            "and simulated demo-recovery. Then demo.profile selects wine for a fit and cached replay.\n"
            "These runs write results and provenance under a temporary HOME before browser checks.\n\n"
            "Streamlit serves a disposable catalog on a random 127.0.0.1 port. Headless Chromium\n"
            "checks scores, charts, recovery, invalid reports and CSV and LaTeX downloads, including\n"
            "100 selected source rows and 50,001 original records in a pagination fixture.\n"
            "The test closes the browser, stops its server and checks catalog and state file hashes\n"
            "and modification times. Success prints a summary. Cleanup removes the temporary tree\n"
            "including streamlit.log. No production datasets are required.\n\n"
            "Inspect offline with python -B -m Scripts.demo_dashboard_check --help\n"
            "To run the test, set DEMO to the environment directory from make demo-bootstrap.\n"
            "PLAYWRIGHT_BROWSERS_PATH=\"$DEMO/browsers\" make demo-dashboard-test PYTHON_CMD=\"$DEMO/bin/python\""
        ),
    )


def inspect_args(arguments: list[str]) -> None:
    """Exit with 0 for a lone help flag or 2 for malformed inspection, preserving all ordinary argument lists."""
    for token in arguments:
        name = token.partition("=")[0]
        if name in {"--h", "--he", "--hel", "--help"} or name.startswith("-h"):
            parser = build_parser()
            if arguments not in (["-h"], ["--help"]):
                parser.error("use -h or --help alone")
            parser.parse_args(arguments)
