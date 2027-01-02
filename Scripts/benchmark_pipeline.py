"""Measure isolated offline CPU workflows and verify results before aggregating."""

from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

from utils.benchmark_options import Plan, build_parser, options

if __name__ == "__main__":
    try:
        argv = [*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))]
    except ValueError as exc:
        sys.exit(f"Benchmark failed: {exc}")

if __name__ == "__main__" and any(word.startswith(("-h", "--help")) for word in argv):
    from Scripts.help_benchmark import ENTRY

    build_parser(ENTRY).parse_args(argv)
    sys.exit("Request benchmark help separately.")
else:
    import psutil
    import yaml

    from utils import provenance_store as store
    from utils.benchmark_measure import measure
    from utils.demo_recovery import checkpoint
    from utils.provenance import Attempt
    from utils.wgangp_benchmark_resources import available_cpu_budget


def save(path: Path, data: dict) -> None:
    """Write a new record and flush it before starting the next step."""
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def hardware() -> dict:
    """Record useful comparison context without machine or user identifiers."""
    return dict(
        os=platform.system(),
        kernel=platform.release(),
        architecture=platform.machine(),
        cpu=platform.processor(),
        logical_cpus=os.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        cpu_budget=available_cpu_budget(),
        ram_bytes=psutil.virtual_memory().total,
        python=platform.python_version(),
        packages={k: version(k) for k in ("psutil", "numpy", "scikit-learn", "pandas", "threadpoolctl")},
    )


def summary(rows: list[dict], repetitions: int) -> dict:
    """Exclude warmups. Require a balanced set of verified observations."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if not row["warmup"]:
            groups[row["case"]].append(row)
    if not groups or any(
        sorted(r["round"] for r in items) != list(range(1, repetitions + 1)) for items in groups.values()
    ):
        raise ValueError("Incomplete measured rounds")
    result: dict[str, dict] = {}
    for case, items in groups.items():
        result[case] = {}
        for key in (
            "wall_s",
            "cpu_s",
            "peak_sampled_rss_bytes",
            "storage_delta_bytes",
            "fit_s",
            "predict_s",
            "publish_s",
            "training_rows_per_s",
            "archive_fraction",
        ):
            if key == "peak_sampled_rss_bytes" and any(r["rss_quality"] != "sampled" for r in items):
                continue
            if key in items[0]:
                values = [r[key] for r in items]
                result[case][key] = dict(
                    n=len(values),
                    minimum=min(values),
                    median=statistics.median(values),
                    maximum=max(values),
                    sample_sd=statistics.stdev(values) if len(values) > 1 else None,
                )
    return result


class Session:
    """One monotonic budget and one reference per comparable workload."""

    def __init__(self, plan: Plan, root: Path, attempt: Attempt | None = None):
        self.attempt = attempt
        self.plan = plan
        self.root = root
        self.deadline = time.monotonic() + plan.seconds
        self.references: dict[str, dict] = {}
        self.rows: list[dict] = []
        self.python = sys.executable

    def run_case(self, name: str, home: Path, command: list[str]) -> tuple[dict, dict]:
        """Keep partial evidence on failure and never kill a running stage."""
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Benchmark time budget exhausted")
        home.mkdir(exist_ok=True)
        log = self.folder / name
        result, metrics = measure(command, home, log, self.plan.sample_ms)
        row = dict(case=name, round=self.index, warmup=self.index <= 0, **metrics)
        self.persist(log.with_suffix(".timing.json"), row)
        if time.monotonic() > self.deadline:
            raise TimeoutError("Benchmark exceeded its stage-boundary budget")
        return result, row

    def record(self, row: dict, group: str, identity: dict, **extra) -> None:
        """Compare ordered inputs and outputs, including warmups and the serial reference."""
        if not identity or self.references.setdefault(group, identity) != identity:
            raise ValueError(f"Non-comparable output in {row['case']}")
        row.update(identity=identity, **extra)
        self.persist(self.folder / (row["case"] + ".json"), row)
        self.rows.append(row)

    def persist(self, path: Path, data: dict) -> None:
        """Bind the exact private evidence as it becomes available, including partial runs."""
        save(path, data)
        if self.attempt:
            self.attempt.observe(path, "output")

    def launch(self, target: str, *args: str) -> list[str]:
        """Forward literal argv to the same entry points used by Make."""
        if target == "demo-bootstrap":
            return [self.python, "-I", "-B", "Scripts/demo_setup.py", target, *args]
        return [self.python, "-B", "-W", "error", "-m", target.replace("-", "_"), *args]

    def fingerprint(self) -> None:
        """Record actual worker versions before comparing any samples across rounds."""
        code = (
            "import sys,json,platform;from importlib.metadata import version; "
            "print(json.dumps(dict(python=platform.python_version(), packages={k:version(k) for k in sys.argv[1:]})))"
        )
        values = json.loads(
            subprocess.check_output(
                [
                    self.python,
                    "-I",
                    "-B",
                    "-c",
                    code,
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "psutil",
                    "threadpoolctl",
                    "scipy",
                    "PyYAML",
                ],
                env={"PATH": os.defpath, "HOME": str(self.folder)},
                cwd=self.folder,
            )
        )
        if self.references.setdefault("interpreter", values) != values:
            raise ValueError("Interpreter changed between rounds")
        self.persist(self.folder / "interpreter.json", values)

    def worker(self, *args: str) -> list[str]:
        """Run an internal worker in a fresh process."""
        return [self.python, "-B", "-W", "error", "-m", "Scripts.benchmark_worker", *args]

    def pipeline(self) -> None:
        """Compare immutable artifacts across fresh, cached and resumed executions."""
        home = self.folder / "control"
        interrupted = self.folder / "interrupted"
        config = str(self.folder / "profile.json")
        launch = self.launch("demo", "--config", config)
        experiment = home / ".local/state/ddos-detector/demo/v1-tiny"
        partial = interrupted / experiment.relative_to(home)
        for name, work, path, fits in (
            ("first", home, experiment, 1),
            ("warm", home, experiment, 0),
            ("resume", interrupted, partial, 0),
        ):
            if name == "resume":
                result, row = self.run_case("interrupt", work, self.worker("interrupt", config))
                if result.get("boundary") != "predictions.json" or {p.name for p in path.iterdir()} != {
                    "fixture.json",
                    "predictions.json",
                }:
                    raise ValueError("Unexpected partial output")
                initial = {p.name: sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}
                if any(self.references["demo"][k] != v for k, v in initial.items()):
                    raise ValueError("Interruption checkpoint changed")
                self.record(row, "interrupt", initial)
            if name == "first" and path.exists():
                raise ValueError("Expected empty application cache")
            times = {p: p.stat().st_mtime_ns for p in path.iterdir()} if not fits else {}
            result, row = self.run_case(name, work, launch)
            if (
                result["fits"] != fits
                or result["pending"] != 0
                or Path(result["directory"]) != path
                or result["weighted_f1"] != 0.75
                or bool(result["manifest"]) != self.plan.provenance.enabled
            ):
                raise ValueError("Unexpected CPU benchmark result")
            if any(p.stat().st_mtime_ns != mtime for p, mtime in times.items()):
                raise ValueError("Rewritten checkpoint")
            self.record(row, "demo", checkpoint(path), fits=fits, pending=0, weighted_f1=result["weighted_f1"])
        result, row = self.run_case("export", home, self.worker("export", str(experiment / "cache.csv")))
        self.record(row, "export", result.pop("identity"), **result)
        result, row = self.run_case(
            "analysis", self.folder / "analysis-home", self.launch("demo-analysis", "--config", config)
        )
        if result["fixture"] != "synthetic" or result["effects"] != 1 or result["observations"] != 2:
            raise ValueError("Expected the verified analysis fixture")
        self.record(row, "analysis", {k: v for k, v in result.items() if k not in ("snapshot", "report")})

    def scaling(self) -> None:
        """Use one worker as the reference and rotate scheduling order across rounds."""
        for size in self.plan.sizes:
            workers = sorted(self.plan.workers, reverse=self.index % 2 == 0 and bool(self.references.get(str(size))))
            for count in workers:
                key = f"scale-{size}-{count}"
                command = self.worker("scale", str(size), str(count), str(self.plan.trees))
                result, row = self.run_case(key, self.folder / (key + "-home"), command)
                self.record(
                    row, str(size), result.pop("identity"), workers=count, rows=size, trees=self.plan.trees, **result
                )

    def run(self) -> dict:
        """Measure clean installations and optionally use each one for the entire round."""
        for index in range(1 - self.plan.warmups, self.plan.repetitions + 1):
            self.index = index
            self.folder = self.root / f"round-{index}"
            self.folder.mkdir()
            self.python = sys.executable
            evidence = self.plan.provenance
            save(
                self.folder / "profile.json",
                dict(
                    provenance=dict(
                        enabled=evidence.enabled,
                        policy=evidence.policy,
                        directory=str(self.folder / "provenance") if evidence.enabled else None,
                    )
                ),
            )
            with tempfile.TemporaryDirectory(dir=self.folder) as scratch:
                if self.plan.assets:
                    command = self.launch(
                        "demo-bootstrap",
                        "--offline",
                        "--demo-assets",
                        str(self.plan.assets),
                        "--demo-parent",
                        scratch,
                        "--config",
                        str(self.folder / "profile.json"),
                    )
                    report, row = self.run_case("install", Path(scratch), command)
                    installed = Path(report["environment"])
                    if not report["offline"] or installed.parent != Path(scratch):
                        raise ValueError("Invalid offline installation")
                    self.python = str(installed / "bin/python")
                    self.record(row, "install", {"lock": report["lock_sha256"]}, stages=report["seconds"])
                self.fingerprint()
                if self.plan.profile in ("local", "complete", "pipeline"):
                    self.pipeline()
                if self.plan.profile in ("local", "complete", "scaling"):
                    self.scaling()
        if time.monotonic() > self.deadline:
            raise TimeoutError("Benchmark time budget exhausted")
        return summary(self.rows, self.plan.repetitions)


def run(argv: list[str]) -> dict:
    """Retain private raw evidence, including any unsuccessful rounds."""
    plan = options(argv)
    with store._directory(plan.output, create=True) as fd:
        root = Path(tempfile.mkdtemp(prefix="benchmark-", dir=plan.output)).resolve()
        if not os.path.samestat(os.fstat(fd), plan.output.stat()):
            raise ValueError("Output parent changed")
        print(f"Benchmark directory {root}", file=sys.stderr)
        config = asdict(plan)
        del config["output"], config["assets"]
        config["provenance"].pop("directory")
        save(root / "environment.json", dict(schema=1, settings=config, controller=hardware()))
        attempt = (
            Attempt(plan.provenance.directory, "benchmark", Path(__file__), argv, {"benchmark": config})
            if plan.provenance.enabled
            else None
        )
        try:
            if attempt:
                attempt.observe(root / "environment.json", "input")
                attempt.observe(Path(__file__).with_name("benchmark_worker.py"), "input")
            session = Session(plan, root, attempt)
            results = session.run()
            save(root / "summary.json", results)
            if attempt:
                attempt.observe(root / "summary.json", "output")
                attempt.outcome = "completed"
        finally:
            if attempt:
                attempt.finish()
        return dict(directory=str(root), cases=len(results), rounds=plan.repetitions)


if __name__ == "__main__":
    try:
        print(json.dumps(run(argv)))
    except (ValueError, OSError, RuntimeError, yaml.YAMLError) as exc:
        sys.exit(f"Benchmark failed: {exc}")
