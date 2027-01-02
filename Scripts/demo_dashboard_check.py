"""Exercise the actual dashboard on disposable demo outputs, without production inputs."""

if __name__ == "__main__":
    import sys
    from typing import TYPE_CHECKING

    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if TYPE_CHECKING or __package__:
            from Scripts.demo_dashboard_help import inspect_args
        else:
            from demo_dashboard_help import inspect_args

        inspect_args(sys.argv[1:])
    finally:
        sys.dont_write_bytecode = previous


import csv
import io
import json
import os
import shlex
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from Dashboards.launcher import dashboard_url, healthy, streamlit_command
from Dashboards.preferences_check import _scope_count, _select, _wait_storage

COUNT = 50_001


def oversized(root: Path) -> bytes:
    """Create an independent pagination sentinel, never an experimental estimate."""
    version = "b" * 32
    folder = root / "Pagination" / "ablation"
    data = folder / "snapshots" / version
    data.mkdir(parents=True)
    payload = ("case_id,series\n" + "".join(f"item_{i:05},group_{i % 2}\n" for i in range(1, COUNT + 1))).encode()
    digest = sha256(payload).hexdigest()
    (data / "Inventory.csv").write_bytes(payload)
    manifest = dict(
        schema="ablation-v1",
        snapshot=version,
        files={"Inventory.csv": digest},
        tables={"Inventory": dict(rows=COUNT, columns=["case_id", "series"])},
        datasets=[dict(dataset="Pagination", observations=0, source_digest=digest)],
    )
    encoded = json.dumps(manifest, sort_keys=True).encode()
    (data / "manifest.json").write_bytes(encoded)
    pointer = dict(schema="ablation-v1", snapshot=version, digest=sha256(encoded).hexdigest())
    (folder / "current.json").write_text(json.dumps(pointer), encoding="utf8")
    broken = root / "Invalid" / "ablation"
    broken.mkdir(parents=True)
    (broken / "current.json").write_text("{}", encoding="utf8")
    return payload


def prepare(home: Path, root: Path, env: dict[str, str]) -> tuple[dict, dict, dict, dict]:
    """Run Make in a clean home, preserving exact producer bytes in a disposable catalog."""
    config = home / "fixture.yaml"
    config.write_text("{}\n", encoding="utf8")

    def run(target: str) -> dict:
        args = [
            "make",
            "--no-print-directory",
            target,
            f"PYTHON_CMD={sys.executable}",
            f"ARGS=--config {shlex.quote(str(config))}",
        ]
        result = subprocess.run(args, env=env, check=True, stdout=subprocess.PIPE)
        return json.loads(result.stdout)

    cpu, replay, recovery = (run(t) for t in ("demo", "demo-analysis", "demo-recovery"))
    assert cpu["fits"] == 1 and replay["fixture"] == "synthetic" and recovery["simulation"]
    config.write_text("demo: {profile: wine}\n", encoding="utf8")
    wine = run("demo")
    cached = run("demo")
    assert wine["fits"] == 1 and cached["fits"] == cached["pending"] == 0
    assert wine["directory"] == cached["directory"] and wine["weighted_f1"] == cached["weighted_f1"]
    for dataset, name, source in (
        ("Wine", "cache.csv", Path(wine["directory"]) / "cache.csv"),
        ("CPU", "cache.csv", Path(cpu["directory"]) / "cache.csv"),
        ("Recovery", "recovery.json", Path(recovery["directory"]) / "verified.json"),
    ):
        folder = root / dataset / "Stacking"
        folder.mkdir(parents=True)
        shutil.copyfile(source, folder / name)
    shutil.copytree(replay["report"], root / "Analysis" / "ablation")
    return cpu, replay, recovery, wine


@contextmanager
def dashboard(root: Path, env: dict[str, str]):
    """Serve only the disposable copy. Reap only the Streamlit child created here."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    route = secrets.token_hex(16)
    url = dashboard_url(port, route)
    env = dict(
        env,
        DDOS_RESULTS_ROOT=str(root),
        DDOS_EXPLAINABILITY_ROOT=str(root / "xai"),
        DDOS_MEMORY_WATCH_ROOT=str(root / "monitor"),
        PYTHONPATH=str(Path.cwd()),
    )
    log = root.parent / "streamlit.log"
    with log.open("x", encoding="utf8") as output, log.open(encoding="utf8", errors="replace") as reader:
        child = subprocess.Popen(
            streamlit_command(port, route, "true", "none"),
            env=env,
            start_new_session=True,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
        started = False
        try:
            for _ in range(120):
                if child.poll() is not None:
                    raise RuntimeError("Demo dashboard exited at startup")
                started = started or any(
                    f"Uvicorn server started on 127.0.0.1:{port}" in line or f"URL: {url.rstrip('/')}" in line
                    for line in reader
                )
                if started and healthy(url) and child.poll() is None:
                    yield url
                    return
                time.sleep(0.2)
            raise TimeoutError("Demo dashboard startup deadline")
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)


def download(page, label: str) -> bytes:
    """Retrieve the browser download, including Streamlit's serialization."""
    from playwright.sync_api import expect

    button = page.get_by_role("button", name=label, exact=True)
    button.wait_for()
    # A fresh match count can precede replacement of the previous download in Streamlit.
    expect(page.get_by_test_id("stApp")).to_have_attribute("data-test-script-state", "notRunning", timeout=30000)
    with page.expect_download() as item:
        button.click()
    return item.value.path().read_bytes()


def records(data: bytes) -> list[dict]:
    """Preserve literal identifiers and source order."""
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def choose(page, label: str, value: str) -> None:
    """Select a named Streamlit option."""
    control = page.get_by_role("combobox", name=label, exact=True)
    from playwright.sync_api import TimeoutError as BrowserTimeout

    # A rerun or expander animation can dismiss a newly opened list.
    option = page.get_by_role("option", name=value, exact=True)
    for attempt in range(3):
        control.scroll_into_view_if_needed()
        control.click()
        try:
            option.click(timeout=3000)
            return
        except BrowserTimeout:
            if attempt == 2:
                raise
            control.press("Escape")


def bundle(page):
    """Verify both real downloads within the publication archive."""
    from playwright.sync_api import expect

    title = page.get_by_text("Publication exports", exact=True)
    title.wait_for()
    if not page.get_by_role("button", name="Prepare filtered bundle").is_visible():
        title.click()
    expect(page.get_by_role("button", name="Download CSV and LaTeX")).to_have_count(0, timeout=30000)
    page.get_by_role("button", name="Prepare filtered bundle").click()
    with ZipFile(io.BytesIO(download(page, "Download CSV and LaTeX"))) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        data, tex = archive.read("analysis.csv"), archive.read("analysis.tex")
    assert manifest["files"] == {"analysis.csv": sha256(data).hexdigest(), "analysis.tex": sha256(tex).hexdigest()}
    rows = records(data)
    assert manifest["analytical_rows"] == len(rows)
    return manifest["source_context"], rows, tex.decode()


def demos(page, cpu, replay, recovery, wine):
    """Compare browser-visible values against newly generated evidence."""
    from playwright.sync_api import expect

    _select(page, 0, "Data Explorer")
    _select(page, 1, "CPU")
    assert _scope_count(page, "CPU") == 1
    page.get_by_text("CPU/Stacking/cache.csv", exact=True).last.wait_for()
    page.get_by_role("button", name="Download complete loaded cohort CSV").wait_for(timeout=60000)
    (row,) = records(download(page, "Download complete loaded cohort CSV"))
    assert row["dataset"] == "demo-v1-tiny" and int(row["experiment_run"]) == 1
    assert float(row["accuracy"]) == cpu["accuracy"] and float(row["weighted_f1_score"]) == cpu["weighted_f1"]
    _select(page, 1, "Wine")
    assert _scope_count(page, "Wine") == 1
    page.get_by_text("Wine/Stacking/cache.csv", exact=True).last.wait_for()
    (row,) = records(download(page, "Download complete loaded cohort CSV"))
    assert row["dataset"] == "demo-v1-wine" and row["model_name"] == "GaussianNB"
    assert int(row["n_features"]) == 13 and int(row["n_samples_test"]) == wine["test"] == 45
    assert abs(float(row["accuracy"]) - wine["accuracy"]) < 1e-12
    assert abs(float(row["weighted_f1_score"]) - wine["weighted_f1"]) < 1e-12
    _select(page, 1, "Recovery")
    assert _scope_count(page, "Recovery") == 1
    page.get_by_text("JSON metadata", exact=True).click()
    evidence = json.loads(page.get_by_test_id("stCode").locator("code").inner_text())
    assert evidence == recovery and evidence["repeated"] == evidence["pending"] == 0
    _select(page, 0, "Ablation Studies")
    page.get_by_text("No published ablation reports", exact=False).wait_for()
    _select(page, 1, "All datasets")
    page.get_by_text("Evidence and provenance", exact=True).click()
    page.get_by_text("Snapshot " + replay["snapshot"], exact=False).wait_for()
    for name, field in (("Observations", "observations"), ("Effect estimates", "effects"), ("Source files", "files")):
        metric = page.get_by_test_id("stMetric").filter(has_text=name)
        expect(metric.get_by_test_id("stMetricValue")).to_have_text(str(replay[field]))
    page.get_by_text("Evidence and provenance", exact=True).click()
    page.locator(".js-plotly-plot .barlayer .point").first.wait_for()
    context, rows, tex = bundle(page)
    assert context["snapshot"] == replay["snapshot"] and context["table"] == "Effects"
    assert context["scope"] == "filtered_study" and context["report_page"] is None
    (effect,) = rows
    assert effect["grade"] == "B" and effect["metric"] == "accuracy" and float(effect["Mean"]) == 0.125
    assert "0.125" in tex and "accuracy" in tex
    page.get_by_text("CSV and LaTeX include 1 row from the filtered study.", exact=False).wait_for()
    chart = page.locator(".js-plotly-plot").filter(has=page.locator(".barlayer .point"))
    trace = chart.evaluate(
        "e => ({axis:e.layout.xaxis.title.text, x:Array.from(e.data[0].x), y:e.data[0].y, hover:e.data[0].customdata})"
    )
    assert trace["axis"] == "accuracy (native units)" and trace["x"] == [float(effect["Mean"])]
    assert trace["y"] == ["1  Probe  0.0 → 0.37"] and "grade: B" in trace["hover"][0]
    choose(page, "Report", "Invalid/ablation")
    page.get_by_text("Cannot display this report", exact=False).wait_for()
    choose(page, "Report", "Pagination/ablation")


def pagination(page, payload: bytes):
    """Keep the selected report page, grid projection and source inventory distinct."""
    from playwright.sync_api import expect

    page.get_by_text("50,001 matching rows", exact=False).wait_for()
    number = page.get_by_role("spinbutton", name="Page", exact=True)
    number.fill("2")
    number.press("Enter")
    page.get_by_text("Page 2 of 501", exact=False).wait_for()
    context, rows, tex = bundle(page)
    page.get_by_text("CSV and LaTeX include 100 rows from report page 2.", exact=False).wait_for()
    page.get_by_text("Original files are unfiltered.", exact=False).wait_for()
    assert context["table"] == "Inventory"
    assert context["scope"] == "report_page" and context["report_page"] == 2
    assert context["published_source_rows"] == context["matching_source_rows"] == COUNT
    expected = records(payload)
    assert len(expected) == COUNT
    assert rows == [{**row, "Source row": str(i)} for i, row in enumerate(expected[100:200], 101)]
    lines = [line.strip() for line in tex.splitlines() if line.strip().startswith("item")]
    assert lines == [rf"item\_{i:05} & group\_{i % 2} & {i} \\" for i in range(101, 201)]
    page.get_by_role("button", name="Prepare original file").click()
    assert download(page, "Download original") == payload
    page.get_by_text("Table controls", exact=True).last.click()
    choose(page, "Sort entire table by", "case_id")
    page.get_by_text("Descending order", exact=True).last.click()
    choose(page, "Rows per page", "50")
    page.get_by_text("Page 1 of 2", exact=False).wait_for()
    grid = page.get_by_role("spinbutton", name="Table page", exact=True)
    grid.fill("2")
    grid.press("Enter")
    page.get_by_text("Table rows: 100 of 100 | Page 2 of 2", exact=False).wait_for()
    page.get_by_text("Prepare filtered table CSV", exact=True).last.click()
    label = "Download filtered visible columns (all matching rows)"
    assert records(download(page, label)) == rows[::-1]
    search = page.get_by_role("textbox", name="Search table", exact=True).last
    search.fill("item_0012")
    search.press("Enter")
    page.get_by_text("Table rows: 10 of 100", exact=False).wait_for()
    assert records(download(page, label)) == rows[19:29][::-1]
    assert bundle(page)[1] == rows
    query = page.get_by_role("textbox", name="Search the full table")
    query.fill("item_50001")
    query.press("Enter")
    page.get_by_text("1 matching row · Page 1 of 1", exact=False).wait_for()
    expect(number).to_have_attribute("max", "1")
    last, single, _ = bundle(page)
    page.get_by_text("CSV and LaTeX include 1 row from report page 1.", exact=False).wait_for()
    assert last["report_page"] == last["matching_source_rows"] == 1 and last["published_source_rows"] == COUNT
    assert single == [{**expected[-1], "Source row": str(COUNT)}]
    query.fill("absent")
    query.press("Enter")
    page.get_by_text("No eligible evidence", exact=False).wait_for()
    expect(page.get_by_role("button", name="Prepare filtered bundle")).to_have_count(0)
    expect(page.get_by_test_id("stException")).to_have_count(0)


def inventory(root: Path):
    """Detect writes, removals and unexpected additions during a dashboard session."""
    return {p: (p.stat().st_mtime_ns, sha256(p.read_bytes()).digest()) for p in root.rglob("*") if p.is_file()}


def main():
    """Run the isolated integration test with the locked demo interpreter."""
    from playwright.sync_api import sync_playwright

    if not __debug__:
        raise RuntimeError("Enable assertions for browser tests")
    with tempfile.TemporaryDirectory() as scratch:
        home = Path(scratch).resolve()
        root = home / "catalog"
        env = {k: os.environ[k] for k in ("PATH", "LANG", "PLAYWRIGHT_BROWSERS_PATH") if k in os.environ}
        env.update(
            HOME=str(home),
            TMPDIR=str(home),
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        outputs = prepare(home, root, env)
        payload = oversized(root)
        state = home / ".local" / "state" / "ddos-detector"
        before = inventory(root), inventory(state)
        with dashboard(root, env) as url, sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1440, "height": 960})
                page.goto(url)
                _wait_storage(page, "Overview", "All datasets")
                demos(page, *outputs)
                pagination(page, payload)
            finally:
                browser.close()
        assert before == (inventory(root), inventory(state))
        print("Verified CPU, Wine, recovery, replay, 100 selected source rows and 50,001 original records.")


if __name__ == "__main__":
    main()
