"""Exercise the comparison grid in Chromium using isolated canonical caches."""

import csv
from pathlib import Path
import re

from Dashboards.preferences_check import _select, _wait_storage
from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION

_PAGE = "Data Augmentation Comparison"
_PROBES = ("Probe 2", "Probe 10", "Probe 3", "Probe 9")


def _write_cache(root: Path, *, expanded: bool = False) -> None:
    """Recreate the reference coverage with synthetic measurements and nonconsecutive runs."""
    cache = root / "Example/Stacking/Cache_Results"
    for offset, run in enumerate((1, 9, 10, 2, 3)):
        path = cache / f"Cache-Example-Stacking_Classifiers_Results_Run_{run}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CACHE_COLUMNS)
            writer.writeheader()
            for index in range(offset, 398, 5):
                ratios = [0]
                if index != 3:
                    if index < 60:
                        ratios.append(25)
                    if index < 12:
                        ratios.append(50)
                    if expanded and index < 2:
                        ratios.extend((75, 100))
                for percent in ratios:
                    writer.writerow(_record(index, run, percent))


def _record(index: int, run: int, percent: int) -> dict:
    """Keep the first four identities easy to recognize in sort and missing-value checks."""
    probe = index < len(_PROBES)
    f1 = (0.90, 0.85, 0.88, 0.89)[index] if probe else 0.8 - index / 1000
    if percent == 25:
        f1 += 1e-9 if index == 0 else 0.01
    if percent == 50:
        f1 += (0.03, -0.05, -0.01)[index % 3]
    return dict(
        experiment_id=f"fixture-{index}-{percent}",
        experiment_run=run,
        execution_mode="combined_files",
        experiment_mode="original_training_augmented_training" if percent else "original_only",
        dataset="Example",
        attack_types_combined='["A","B"]',
        data_source=f"TrainingAugmented@{percent}%_CombinedFiles" if percent else "Original Combined Files",
        augmentation_ratio=percent / 100,
        data_augmentation_enabled=bool(percent),
        feature_selection_enabled=False,
        hyperparameters_enabled=False,
        hyperparameter_mode="Default Hyperparameters",
        feature_set="Full Features",
        classifier_type="Individual",
        model_name=_PROBES[index] if probe else "=1+2<img src=x>" if index == 397 else f"Model {index}",
        model="RandomForestClassifier",
        n_features=2,
        n_samples_train=100 + percent,
        n_samples_test=25,
        accuracy=(0.80, 0.88, 0.89)[index % 3] if percent else 0.85,
        weighted_f1_score=f1,
        macro_f1_score=0.854321987,
        weighted_precision=0.87,
        weighted_recall=0.85,
        fpr=(0.06, 0.04, 0.08)[index % 3] if percent else 0.07,
        fnr=0.15,
        training_time_s=(2, 12, 8)[index % 3] if percent else 1,
        cv_method="split",
        hyperparameters="{}",
        features_list='["x","y"]',
        cache_schema_version=CACHE_SCHEMA_VERSION,
    )


def _leaf(grid, title):
    return grid.locator("th[aria-sort]").filter(
        has=grid.page.get_by_role("button", name=re.compile("^" + re.escape(title) + r"(?:\s|$)"))
    )


def _check_sort(grid, title, ascending, output=None):
    """Verify both directions against the expected classifier identities, including missing results."""
    from playwright.sync_api import expect

    header = _leaf(grid, title)
    directions = set()
    for _ in range(2):
        header.get_by_role("button").click()
        direction = header.get_attribute("aria-sort")
        directions.add(direction)
        order = ascending if direction == "ascending" else ascending[::-1]
        if len(order) == 3:
            order += (3,)
        expect(grid.locator("tbody tr td:nth-child(4)")).to_have_text([_PROBES[i] for i in order])
        if output:
            grid.page.screenshot(path=output / f"augmentation-{direction}.png")
    assert directions == {"ascending", "descending"}, (title, directions)


def _check_columns(grid, output):
    """Test independent colors, reordering and sort fallback when hiding a group."""
    from playwright.sync_api import expect

    chooser = grid.get_by_text("Metrics / Columns", exact=True)
    chooser.click()
    for metric in ("Macro F1", "Weighted Precision", "FPR", "Training Time"):
        grid.get_by_role("checkbox", name=metric, exact=True).check()
    chooser.click()
    expect(grid.locator(".count")).to_have_text("4 of 398 rows")
    first = grid.locator("tbody tr").first
    for title, style in (
        ("F1 25%", "up"),
        ("Δ F1 25%", "up"),
        ("Accuracy 25%", "down"),
        ("FPR 25%", "up"),
        ("Training time 25%", "down"),
        ("Macro F1 25%", "same"),
    ):
        position = _leaf(grid, title).evaluate("th => th.cellIndex")
        expect(first.locator("td").nth(position)).to_have_class(re.compile(rf"\b{style}\b"))
    chooser.click()
    grid.get_by_role("checkbox", name="Training samples", exact=True).check()
    position = _leaf(grid, "Train 25%").evaluate("th => th.cellIndex")
    expect(first.locator("td").nth(position)).to_have_class(re.compile(r"\bcontext\b"))
    grid.get_by_role("checkbox", name="Training samples", exact=True).uncheck()
    for metric in ("Accuracy (ACC)", "Weighted F1"):
        grid.get_by_role("checkbox", name=metric, exact=True).uncheck()
    grid.get_by_role("button", name="Move Weighted Precision up", exact=True).click()
    chooser.click()
    expect(_leaf(grid, "Accuracy 0%")).to_have_count(0)
    expect(_leaf(grid, "F1 0%")).to_have_count(0)
    expect(grid.locator("th[aria-sort]").nth(5)).to_contain_text(re.compile("precision", re.I))
    grid.get_by_text("Ratios", exact=True).click()
    grid.get_by_role("checkbox", name="50%", exact=True).uncheck()
    grid.get_by_text("Ratios", exact=True).click()
    expect(_leaf(grid, "FPR 50%")).to_have_count(0)
    records = _download(grid)
    names = list(records[0])
    assert names.index("Precision 0%") < names.index("Macro F1 0%")
    assert not any("50%" in field or "Accuracy" in field for field in names)
    assert float(records[0]["Macro F1 0%"]) == 0.854321987
    assert "Training time 25% (seconds)" in names
    grid.get_by_text("Ratios", exact=True).click()
    grid.get_by_role("checkbox", name="50%", exact=True).check()
    grid.get_by_text("Ratios", exact=True).click()
    _check_sort(grid, "Training time 25%", (0, 2, 1))
    _check_sort(grid, "FPR 25%", (1, 0, 2), output)
    chooser.click()
    grid.get_by_role("checkbox", name="FPR", exact=True).uncheck()
    expect(grid.locator("th[aria-sort]").nth(5)).to_have_attribute("aria-sort", "descending")
    grid.get_by_role("button", name="Clear metrics", exact=True).click()
    expect(grid.locator("th[aria-sort]")).to_have_count(5)
    expect(_leaf(grid, "Run")).to_have_attribute("aria-sort", "ascending")
    grid.get_by_role("button", name="Select all available", exact=True).click()
    expect(_leaf(grid, "FPR 25%")).to_be_visible()
    grid.get_by_role("button", name="Restore defaults", exact=True).click()
    chooser.click()


def _download(grid):
    """Read the CSV emitted by the active comparison."""
    with grid.page.expect_download() as transfer:
        grid.get_by_role("button", name="Download filtered CSV", exact=True).click()
    with transfer.value.path().open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _check_export(grid):
    """Combine filtering and pagination, then compare the CSV with the entire sorted query."""
    from playwright.sync_api import expect

    grid.get_by_label("Search", exact=True).fill("mOdEl")
    grid.get_by_label("Rows per page", exact=True).select_option("25")
    grid.get_by_label("Hyperparameters", exact=True).select_option("Default")
    grid.get_by_label("Feature set", exact=True).select_option("Full Features")
    grid.get_by_label("Coverage", exact=True).select_option("25%")
    expect(grid.locator(".count")).to_have_text("56 of 398 rows")
    _leaf(grid, "Classifier").get_by_role("button").click()
    grid.get_by_role("button", name="Next", exact=True).click()
    expect(grid.locator("tbody tr").first.locator("td").nth(3)).to_have_text("Model 29")
    records = _download(grid)
    assert [row["Classifier"] for row in records] == [f"Model {i}" for i in range(4, 60)]
    assert records[-1]["F1 50%"] == ""
    assert float(records[0]["F1 0%"]) == 0.8 - 4 / 1000
    assert "Δ F1 25% (absolute score units)" in records[0]


def check_augmentation(browser, url, root: Path, output: Path) -> None:
    """Run after the gallery, only against its temporary fixture directory."""
    from playwright.sync_api import expect

    context = browser.new_context(viewport={"width": 2100, "height": 1000}, accept_downloads=True)
    try:
        page = context.new_page()
        page.goto(url)
        _wait_storage(page, "Overview", "All datasets")
        sidebar = page.get_by_test_id("stSidebar")
        sidebar.get_by_text("Light", exact=True).click()
        _select(page, 0, _PAGE)
        page.get_by_text("No eligible original-only baselines", exact=False).wait_for(timeout=30000)
        _write_cache(root)
        sidebar.get_by_text("Refresh result inventory", exact=True).click()
        grid = page.locator(".comparison")
        expect(grid.locator(".count")).to_have_text("398 of 398 rows", timeout=30000)
        expect(_leaf(grid, "F1 0%")).to_have_attribute("aria-sort", "descending")
        expect(grid.locator("th[aria-sort]")).to_have_count(15)
        expect(grid.locator(".card strong")).to_have_text(["398", "59", "11", "F1 + ACC"])
        page.screenshot(path=output / "augmentation-light.png")
        grid.get_by_label("Search", exact=True).fill("<img")
        expect(grid.locator("tbody tr td").nth(3)).to_have_text("=1+2<img src=x>")
        expect(grid.locator("tbody img")).to_have_count(0)
        assert _download(grid)[0]["Classifier"] == "'=1+2<img src=x>"
        grid.get_by_label("Search", exact=True).fill("pRoBe")
        expect(grid.locator(".count")).to_have_text("4 of 398 rows")
        tied = _leaf(grid, "Accuracy 0%").get_by_role("button")
        tied.press("Enter")
        order = grid.locator("tbody tr td:nth-child(4)").all_text_contents()
        tied.press("Enter")
        expect(grid.locator("tbody tr td:nth-child(4)")).to_have_text(order)
        grid.get_by_role("button", name="Reset filters & sort").click()
        grid.get_by_label("Search", exact=True).fill("probe")
        _check_columns(grid, output)
        grid.get_by_role("button", name="Reset filters & sort").click()
        grid.get_by_label("Search", exact=True).fill("probe")
        for title, order in (
            ("F1 0%", (1, 2, 3, 0)),
            ("Accuracy 25%", (0, 1, 2)),
            ("Δ F1 50%", (1, 2, 0)),
            ("Run", (0, 3, 1, 2)),
            ("Classifier", (0, 2, 3, 1)),
        ):
            _check_sort(grid, title, order)
        grid.get_by_role("button", name="Reset filters & sort").click()
        _check_export(grid)
        grid.get_by_role("button", name="Reset filters & sort").click()
        sidebar.get_by_text("Dark", exact=True).click()
        page.wait_for_function(
            "getComputedStyle(document.documentElement).getPropertyValue('--ddos-background').trim() === '#0B121C'"
        )
        expect(grid.locator(".count")).to_have_text("398 of 398 rows")
        page.get_by_test_id("stMain").evaluate("node => node.scrollTo({top:0, behavior:'instant'})")
        page.screenshot(path=output / "augmentation-dark.png")
        _write_cache(root, expanded=True)
        sidebar.get_by_text("Refresh result inventory", exact=True).click()
        expect(_leaf(grid, "F1 100%")).to_be_visible(timeout=30000)
        expect(grid).to_have_count(1)
        expect(_leaf(grid, "F1 75%")).to_be_visible()
        grid.get_by_label("Search", exact=True).fill("probe")
        grid.get_by_label("Run", exact=True).select_option("10")
        expect(grid.locator(".count")).to_have_text("1 of 398 rows")
        grid.get_by_role("button", name="Reset filters & sort").click()
        grid.get_by_text("Metrics / Columns", exact=True).click()
        grid.get_by_role("button", name="Select all available", exact=True).click()
        grid.get_by_text("Metrics / Columns", exact=True).click()
        _select(page, 0, "Overview")
        grid.wait_for(state="detached", timeout=30000)
        _select(page, 0, _PAGE)
        expect(_leaf(grid, "FPR 75%")).to_be_visible(timeout=30000)
        page.set_viewport_size({"width": 390, "height": 844})
        page.get_by_test_id("stExpandSidebarButton").wait_for(timeout=30000)
        sparse = _leaf(grid, "F1 75%")
        for direction, first in (("descending", "Probe 2"), ("ascending", "Probe 10")):
            sparse.get_by_role("button").click()
            expect(sparse).to_have_attribute("aria-sort", direction)
            expect(grid.locator("tbody tr").first.locator("td").nth(3)).to_have_text(first)
            expect(grid.locator("tbody tr").nth(2).locator("td").nth(10)).to_have_text("—")
        sparse.evaluate("th => th.scrollIntoView({block:'center', inline:'center', behavior:'instant'})")
        assert grid.locator(".wrapper").evaluate("node => node.scrollLeft > 0")
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path=output / "augmentation-mobile.png")
        assert not page.get_by_test_id("stException").count()
        print("Augmentation comparison sorting, metrics, filters, refresh and CSV export passed.")
    finally:
        context.close()
