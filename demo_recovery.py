"""Compare a CPU control, a managed restart and cancellation using private demo workers."""

import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":
    try:
        argv = [*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))]
    except ValueError as error:
        sys.exit(f"Recovery demonstration failed: {error}")
    inspection = any(word.startswith(("-h", "--help")) for word in argv)
    previous_bytecode = sys.dont_write_bytecode
    if inspection:
        sys.dont_write_bytecode = True

try:
    from utils import provenance_options
finally:
    if __name__ == "__main__":
        sys.dont_write_bytecode = previous_bytecode

ROOT = Path(__file__).resolve().parent
_GUIDE = """Use -h or --help alone. No positional arguments. Use full names and quote paths with spaces.
Shell-style words from ARGS follow direct options. Repeat --config, --recovery-output,
--first-profile and --worker-seconds only with equal parsed values. CLI overrides YAML,
then built-in defaults apply.

--config reads UTF-8 YAML instead of config.yaml in the working directory. A missing
default file or null profile uses defaults. Quote spaces. A literal ~ stays unexpanded.
Duplicate keys and unknown fields in demo_recovery or provenance fail.
--recovery-output sets demo_recovery.output (default ~/.local/state/ddos-detector/recovery-demo).
Use a nonblank path outside the checkout. Avoid / and .. components. This path expands ~.
--first-profile sets demo_recovery.first_profile, tiny by default. Run tiny then small
or choose small to reverse them. --worker-seconds sets demo_recovery.worker_seconds,
an integer from 5 to 120 seconds (default 60) per worker. Its hard timer adds two seconds.
Each scenario has a coordinator limit of twice that extended budget plus 15 seconds.

Use --enable-provenance or --disable-provenance for provenance.enabled (boolean, default true).
The switches conflict. Repeating the same switch is allowed. Last directory and policy win.
--provenance-dir sets provenance.directory (null or omitted uses ~/.local/state/ddos-detector/provenance).
Keep enabled recording and recovery paths separate without nesting. --provenance-policy
selects provenance.policy (compatibility by default or strict). Both settings are validated
even when recording is disabled. The policy is not sent to workers.

Use the POSIX demo environment with PyYAML and CPU dependencies. Each run creates a private
exercise-* directory with control, simulated allocation failure and restart, and cancellation
scenarios. Checkpoints and receipts are verified even without optional manifests.
SIGINT or SIGTERM requests a cooperative stop. Partial files may remain. Check permissions,
deadlines and disk space. Success writes verified.json and prints JSON.
Example: python -B -m demo_recovery --first-profile small --worker-seconds 90"""


def build_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Declare recovery controls with an optional stable program name for offline help checks."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_GUIDE,
    )
    parser.add_argument("--config", action="append", help="Choose a YAML profile instead of config.yaml")
    parser.add_argument("--recovery-output", action="append", help="Private parent outside the checkout")
    parser.add_argument(
        "--first-profile", action="append", choices=("tiny", "small"), help="First completed control (tiny)"
    )
    parser.add_argument(
        "--worker-seconds", action="append", type=int, help="Cooperative deadline per worker (5–120, default 60)"
    )
    provenance_options.add_arguments(parser)
    return parser


def options(argv: list[str]) -> tuple[Path, str, int, provenance_options.Settings]:
    """Resolve only recovery controls. Worker invocations use the resolved values."""
    parser = build_parser()
    args = parser.parse_args(argv)
    import yaml

    from utils.demo_profile import ProfileLoader

    for values in (args.config, args.recovery_output, args.first_profile, args.worker_seconds):
        if values and len(set(values)) != 1:
            parser.error("Conflicting repeated arguments")
    source = Path(args.config[0]) if args.config else Path("config.yaml")
    config = {}
    if args.config or source.exists():
        config = yaml.load(source.read_text(encoding="utf8"), Loader=ProfileLoader)
        if config is None:
            config = {}
    if not isinstance(config, dict):
        raise ValueError("Expected a YAML mapping")
    recovery = config.get("demo_recovery", {})
    if not isinstance(recovery, dict) or recovery.keys() - {"output", "first_profile", "worker_seconds"}:
        raise ValueError("Expected demo_recovery.output, first_profile and worker_seconds")
    output = (
        args.recovery_output[0]
        if args.recovery_output
        else recovery.get("output", "~/.local/state/ddos-detector/recovery-demo")
    )
    first = args.first_profile[0] if args.first_profile else recovery.get("first_profile", "tiny")
    seconds = args.worker_seconds[0] if args.worker_seconds else recovery.get("worker_seconds", 60)
    if first not in ("tiny", "small") or type(seconds) is not int or not 5 <= seconds <= 120:
        raise ValueError("Select tiny or small and a worker deadline of 5 to 120 seconds")
    if not isinstance(output, str) or not output.strip() or "\0" in output:
        raise ValueError("Invalid recovery output")
    root = Path(output).expanduser().absolute()
    if ".." in root.parts or root == Path("/") or root.resolve().is_relative_to(ROOT):
        raise ValueError("Select an output parent outside the checkout")
    settings = provenance_options.resolve(config, args)
    if settings.enabled and (
        settings.directory.resolve().is_relative_to(root.resolve())
        or root.resolve().is_relative_to(settings.directory.resolve())
    ):
        raise ValueError("Keep provenance and recovery output separate")
    return root, first, seconds, settings


def scenario(folder: Path, first: str, seconds: int, settings: provenance_options.Settings) -> dict:
    """Keep inherited registries, user settings, services and credentials outside the child."""
    folder.mkdir(mode=0o700)
    environment = dict(
        PATH=os.defpath,
        PYTHONPATH=str(ROOT),
        HOME=str(folder),
        TMPDIR=str(folder),
        PYTHONNOUSERSITE="1",
        CUDA_VISIBLE_DEVICES="",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    expires = time.monotonic() + 2 * (seconds + 2) + 15
    environment["DEMO_COORDINATOR_DEADLINE"] = str(expires)
    flags = (
        ["--enable-provenance", "--provenance-dir", str(settings.directory.absolute())]
        if settings.enabled
        else ["--disable-provenance"]
    )
    command = [
        sys.executable,
        "-P",
        "-B",
        "-W",
        "error",
        "-c",
        (
            "import os,sys,threading,time; "
            "remaining=float(os.environ['DEMO_COORDINATOR_DEADLINE'])-time.monotonic(); "
            "timer=threading.Timer(remaining,os._exit,args=(124,)); timer.daemon=True; timer.start(); "
            "from utils.demo_recovery import coordinate; sys.exit(coordinate(*sys.argv[1:]))"
        ),
        folder.name,
        first,
        str(seconds),
        *flags,
    ]
    cancelled = 0

    def request_stop(signum, _frame):
        """Record the parent signal and notify the private coordinator through its stop marker."""
        nonlocal cancelled
        cancelled = signum
        (folder / "stop").touch(exist_ok=True)

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, request_stop)
        with subprocess.Popen(
            command,
            cwd=folder,
            env=environment,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as process:
            try:
                stdout, stderr = process.communicate(timeout=2 * (seconds + 2) + 20)
            except subprocess.TimeoutExpired:
                (folder / "stop").touch(exist_ok=True)
                process.communicate(timeout=5)
                raise TimeoutError("Supervisor deadline exceeded") from None
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if cancelled:
        raise SystemExit(128 + cancelled)
    if process.returncode:
        raise RuntimeError(f"Recovery simulation failed in {folder.name}: {stderr[-600:]}")
    outcome = json.loads(stdout)
    events = outcome["events"]
    expected = {
        "control": (0, ["completed"]),
        "restart": (0, ["confirmed_oom", "restart_scheduled", "recovered"]),
        "cancel": (130, ["confirmed_oom", "restart_scheduled", "cancelled"]),
    }
    if (outcome["status"], [item["event"] for item in events]) != expected[folder.name]:
        raise ValueError(f"Unexpected simulated lifecycle for {folder.name}")
    if folder.name != "control" and events[0]["evidence"] != "typed_allocation_failure":
        raise ValueError("Expected a simulated allocation marker")
    if outcome["launches"] != ([[], [first]] if folder.name == "restart" else [[]]):
        raise ValueError("Unexpected pre-launch inventory")
    if folder.name != "control" and (events[0]["exit_status"] != 86 or events[1]["next_attempt"] != 1):
        raise ValueError("Unexpected restart budget or worker exit")
    return outcome


def verify(work: Path, first: str, outcomes: dict, enabled: bool) -> dict:
    """Compare original checkpoint bytes and fit counts, excluding operational metadata."""
    from utils import provenance_store as store
    from utils.demo_recovery import SCENARIOS, checkpoint, receipt

    second = "small" if first == "tiny" else "tiny"
    expected = {
        "control": [(0, first, 1), (0, second, 1)],
        "restart": [(0, first, 1), (1, first, 0), (1, second, 1)],
        "cancel": [(0, first, 1)],
    }
    reference: dict[str, dict[str, str]] = {}
    completed: dict[str, set[str]] = {name: set() for name in SCENARIOS}
    repeated = 0
    preserved = set(outcomes["restart"]["launches"][1])
    manifests = set()
    logical = set()
    sessions: dict[int, tuple[str, int]] = {}
    for action, plan in expected.items():
        folder = work / action
        names = {f"attempt-{attempt}-{profile}.json" for attempt, profile, _ in plan}
        if {p.name for p in folder.glob("attempt-*.json")} != names:
            raise ValueError("Unexpected, missing or duplicate attempt")
        if {p.name for p in (folder / "results").iterdir()} != {f"v1-{profile}" for _, profile, _ in plan}:
            raise ValueError("Lost or unexpected result")
        events = outcomes[action]["events"]
        execution = events[0]["execution_id"]
        if execution in logical or any(e["execution_id"] != execution for e in events):
            raise ValueError("Unexpected logical execution")
        logical.add(execution)
        for attempt, profile, fits in plan:
            item = receipt(folder, attempt, profile)
            if attempt and profile in preserved:
                repeated += item["fits"]
            completed[action].add(profile)
            event = events[0] if attempt == 0 else events[-1]
            if (item["profile"], item["attempt"], item["fits"], item["execution"], item["pid"]) != (
                profile,
                attempt,
                fits,
                event["execution_id"],
                event["child_pid"],
            ) or item["session"] != item["pid"]:
                raise ValueError("Unexpected session, retry or redundant fit")
            if event["attempt"] != attempt or sessions.setdefault(item["pid"], (action, attempt)) != (action, attempt):
                raise ValueError("Unexpected physical attempt")
            directory = folder / "results" / f"v1-{profile}"
            current = checkpoint(directory)
            if item["hashes"] != current or reference.setdefault(profile, current) != current:
                raise ValueError("Scientific output changed during recovery")
            if bool(item["manifest"]) != enabled:
                raise ValueError("Provenance setting changed during restart")
            if enabled:
                path = Path(item["manifest"])
                record = store.read(path)
                observed = sorted(
                    (e["role"], e["sha256"], e["size"]) for e in record["evidence"] if e["role"] in {"input", "output"}
                )
                expected_files = sorted(
                    ("input" if name == "fixture.json" else "output", digest, (directory / name).stat().st_size)
                    for name, digest in current.items()
                )
                if (
                    path in manifests
                    or record["producer"] != "demo"
                    or not record.get("start_sha256")
                    or observed != expected_files
                    or record["state"] != ("completed" if fits else "cached")
                    or record["logical_id"] != store.stable_digest(["demo", item["execution"]])
                    or record["cache_hits"] != 1 - fits
                ):
                    raise ValueError("Contradictory or duplicate recovery evidence")
                manifests.add(path)
    return dict(
        profiles=reference,
        manifests=len(manifests),
        completed=len(completed["restart"]),
        preserved=len(preserved & completed["restart"]),
        repeated=repeated,
        pending_at_restart=len(completed["control"] - preserved),
        pending=len(completed["control"] - completed["restart"]),
        cancelled_pending=len(completed["control"] - completed["cancel"]),
        cancelled_restarts=len(outcomes["cancel"]["launches"]) - 1,
        launches={k: len(v["launches"]) for k, v in outcomes.items()},
    )


def run(argv: list[str]) -> dict:
    """Allocate one private exercise. Leave prior runs and recovery directories untouched."""
    root, first, seconds, settings = options(argv)
    from utils import provenance_store as store
    from utils.demo_recovery import SCENARIOS

    with store._directory(root, create=True) as fd:
        work = Path(tempfile.mkdtemp(prefix="exercise-", dir=root))
        owner = work.lstat()
        if not os.path.samestat(os.fstat(fd), root.lstat()):
            raise ValueError("Recovery parent changed")
        outcomes = {action: scenario(work / action, first, seconds, settings) for action in SCENARIOS}
        result = verify(work, first, outcomes, settings.enabled)
        result.update(directory=str(work), first_profile=first, simulation=True, outcomes=outcomes)
        if not os.path.samestat(owner, work.lstat()):
            raise ValueError("Recovery exercise replaced")
        with (work / "verified.json").open("x") as output:
            json.dump(result, output, sort_keys=True)
        return result


if __name__ == "__main__":
    if inspection:
        build_parser("demo_recovery.py").parse_args(argv)
        sys.exit("Request recovery help separately.")
    import yaml

    try:
        print(json.dumps(run(argv), sort_keys=True))
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        sys.exit(f"Recovery demonstration failed: {error}")
