"""Exercise the complete source inventory against tracked repository content."""

from collections import Counter
from pathlib import Path

from Scripts.language_inventory import language_inventory
from Scripts.source_inventory import tracked_paths


def test_language_inventory() -> None:
    """Account for all paths, retaining physical origins and separating copied artifacts."""
    root = Path(__file__).resolve().parents[1]
    report = language_inventory(root)
    assert set(report.categories) == set(tracked_paths(root))
    assert report.categories["website/public/social.png"] == "media"
    assert Counter(site.path for site in report.javascript) == {
        "website/figure.js": 2,
        "website/page.js": 2,
        "website/dashboard.js": 3,
        "website/record.js": 1,
        "website/evaluation.js": 4,
        "website/training.js": 2,
        "website/replay.js": 3,
        "website/pipeline.js": 4,
        "website/atlas.js": 4,
        "website/public/navigation.js": 22,
        "Dashboards/research/augmentation.js": 64,
        "Dashboards/preferences_frontend/index.html": 4,
        "website/functions/api/star.js": 9,
        "website/star.test.js": 5,
        "website/public/stars.js": 2,
        "website/build.js": 2,
        "website/smoke.js": 2,
        "website/build.test.js": 11,
        "website/plot.js": 1,
        "website/public/contrast.js": 3,
        "website/public/lab.js": 3,
        "website/public/copy.js": 1,
        "website/public/trace.js": 8,
        "website/fixture.js": 2,
        "website/results.js": 3,
        "website/wine.js": 2,
    }
    assert {site.name for site in report.javascript} >= {"<anonymous>.send", "<anonymous>.render"}
    assert {entry.path for entry in report.python} == {
        path for path, kind in report.categories.items() if kind in {"Python", "Python stub"}
    }
    assert {binding.path for binding in report.bindings} == {"Makefile", "utils/reviewer.py:MAKE"}
    examples = {(item.example.path, item.site.name) for item in report.examples}
    assert ("docs/reproduce.md", "run_sensor") in examples
    assert ("docs/performance.md", "digest") in examples
    assert sum(len(program.callbacks) for program in report.embedded.browsers) == 22
    assert report.generated["reviewer/demo.py"] == "demo.py"
    report.embedded.require_complete()
