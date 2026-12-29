"""Disposable CPU workers and isolated adapters for the real recovery supervisor."""

import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

from utils import oom_supervisor as supervisor
from utils import provenance_store as store
from utils.oom_policy import RestartPolicy
from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV

FILES = ("fixture.json", "predictions.json", "cache.csv", "cache.bak.csv", "report.json")
SCENARIOS = ("control", "restart", "cancel")


def checkpoint(folder: Path) -> dict[str, str]:
    """Reacquire the actual profile lock and fingerprint only scientific outputs."""
    with store._directory(folder) as directory:
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if set(os.listdir(directory)) != set(FILES):
            raise ValueError("Unexpected recovery inventory")
        hashes = {}
        for name in FILES:
            data = b"".join(store._stream(directory, name, bounded=True))
            hashes[name] = sha256(data).hexdigest()
        if hashes["cache.csv"] != hashes["cache.bak.csv"]:
            raise ValueError("Backup differs from checkpoint")
        return hashes


def receipt(folder: Path, attempt: int, profile: str) -> dict:
    """Read an owned, bounded attempt receipt without following links."""
    with store._directory(folder) as directory:
        return json.loads(b"".join(store._stream(directory, f"attempt-{attempt}-{profile}.json", bounded=True)))


def publish(name: str, record: dict) -> None:
    """Publish and reread a unique receipt before exposing an interruption."""
    from demo import ensure

    with store._directory(Path.cwd()) as directory:
        if name in os.listdir(directory):
            raise ValueError("Repeated physical attempt")
        ensure(directory, name, json.dumps(record, sort_keys=True, allow_nan=False).encode())


def _deadline(_number, _frame):
    raise SystemExit(124)


def worker(scenario: str, first: str, seconds: str, *provenance: str) -> int:
    """Complete one profile before returning a simulated failure or cancellation status."""
    if os.environ.get(supervisor.SUPERVISED_ENV) != "1" or scenario not in SCENARIOS:
        raise ValueError("Expected an isolated supervisor")
    signal.signal(signal.SIGALRM, _deadline)
    signal.alarm(int(seconds))
    import demo
    from sklearn.tree import DecisionTreeClassifier

    attempt = int(os.environ[AUTO_RESTART_ATTEMPT_ENV])
    order = [first, "small" if first == "tiny" else "tiny"]
    if attempt not in (0, 1) or (attempt and scenario != "restart"):
        raise ValueError("Unexpected retry")
    for index, profile in enumerate(order):
        if Path("stop").exists():
            return 130
        with patch.object(DecisionTreeClassifier, "fit", autospec=True, side_effect=DecisionTreeClassifier.fit) as fits:
            result = demo.run(["--demo-profile", profile, "--demo-output", "results", "--resume", *provenance])
        if fits.call_count != result["fits"] or result["pending"]:
            raise ValueError("Fit count differs from the demo receipt")
        folder = Path(result["directory"])
        hashes = checkpoint(folder)
        record = dict(
            profile=profile,
            attempt=attempt,
            execution=os.environ[supervisor.EXECUTION_ID_ENV],
            fits=fits.call_count,
            hashes=hashes,
            manifest=result["manifest"],
            session=os.getsid(0),
            pid=os.getpid(),
        )
        publish(f"attempt-{attempt}-{profile}.json", record)
        if not index and not attempt:
            if scenario in ("restart", "cancel"):
                supervisor.exit_if_memory_exhaustion(MemoryError("simulated after durable checkpoint"))
                raise RuntimeError("Missing supervised marker")
    signal.alarm(0)
    return 0


def coordinate(scenario: str, *args: str) -> int:
    """Use the production retry loop with no kernel probes, service or delivery side effects."""
    if scenario not in SCENARIOS or any(k.startswith("DDOS_DETECTOR_") for k in os.environ):
        raise ValueError("Expected a clean demonstration process")
    events: list[dict] = []
    launches: list[list[str]] = []

    def notice(event: dict) -> None:
        events.append(event)
        if scenario == "cancel" and event["event"] == "restart_scheduled":
            # The worker was already reaped. Exercise the supervisor's own cancellation handler.
            signal.raise_signal(signal.SIGINT)

    def allowed() -> bool:
        deadline = float(os.environ["DEMO_COORDINATOR_DEADLINE"])
        if Path("stop").exists() or time.monotonic() + int(args[1]) + 5 >= deadline:
            return False
        completed = []
        if launches:
            first = args[0]
            prior = Path("results") / f"v1-{first}"
            if scenario != "restart" or len(launches) != 1 or set(Path("results").iterdir()) != {prior}:
                return False
            item = receipt(Path.cwd(), 0, first)
            if item["hashes"] != checkpoint(prior) or item["pid"] != events[0]["child_pid"]:
                return False
            completed.append(first)
        launches.append(completed)
        return True

    command = [
        sys.executable,
        "-P",
        "-B",
        "-W",
        "error",
        "-c",
        # This deadline belongs solely to the disposable leaf, starting before ML imports.
        (
            "import os,sys,threading; "
            "timer=threading.Timer(int(sys.argv[3])+2,os._exit,args=(124,)); timer.daemon=True; timer.start(); "
            "from utils.demo_recovery import worker; sys.exit(worker(*sys.argv[1:]))"
        ),
        scenario,
        *args,
    ]
    # This isolated single-threaded adapter owns leaf workers only. Reap by handle,
    # without signalling any process group. Kernel evidence is deliberately unavailable.
    with (
        patch.object(supervisor, "_terminate_child_group", lambda child: child.wait(timeout=int(args[1]) + 5)),
        patch.object(supervisor, "capture_oom_baseline", lambda: {}),
        patch.object(supervisor, "confirm_primary_oom", lambda *_: {}),
        patch.object(supervisor, "_memory_diagnostics", lambda _: {}),
    ):
        status = supervisor.supervise(
            command,
            str(Path.cwd()),
            RestartPolicy(max_restart_attempts=1, restart_delay_seconds=0),
            script_name="demo_recovery",
            notification_callback=notice,
            launch_allowed=allowed,
        )
    print(json.dumps(dict(status=status, events=events, launches=launches)))
    return 0
