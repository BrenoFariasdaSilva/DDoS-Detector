"""Browser regression for local workspace choices and profile isolation."""

import re

_STORAGE = "ddos-detector:workspace:v1"
_TIMEOUT = 30_000


def _wait_storage(page, dashboard, dataset):
    page.wait_for_function(
        """({key, dashboard, dataset}) => {
            const saved = JSON.parse(localStorage.getItem(key) || '{}');
            return saved.workspace_page === dashboard && saved.workspace_dataset === dataset;
        }""",
        arg={"key": _STORAGE, "dashboard": dashboard, "dataset": dataset},
        timeout=_TIMEOUT,
    )


def _scope_count(page, dataset):
    """Assert the server-rendered scope and actual filtered artifact count."""
    pattern = re.compile(
        rf"^Active dataset scope: {re.escape(dataset)} \((\d+) artifacts\)$"
    )
    caption = page.get_by_test_id("stSidebar").get_by_text(pattern)
    caption.wait_for(timeout=_TIMEOUT)
    match = pattern.fullmatch(caption.inner_text())
    assert match is not None, f"Invalid scope caption for {dataset}"
    return int(match.group(1))


def _select(page, index, value):
    page.get_by_test_id("stSidebar").get_by_role("combobox").nth(index).click()
    page.get_by_role("option", name=value, exact=True).click()


def _assert_restored(page, expected_count):
    page.get_by_role("heading", name="Data Sources", exact=True).wait_for(
        timeout=_TIMEOUT
    )
    assert _scope_count(page, "Example") == expected_count
    _wait_storage(page, "Data Sources", "Example")
    assert not page.get_by_test_id("stException").count()


def check_workspace_preferences(browser, url):
    """Verify stored choices, server filtering, reload, new tabs and profile isolation."""
    first = browser.new_context()
    second = browser.new_context()
    try:
        page = first.new_page()
        page.goto(url)
        _wait_storage(page, "Overview", "All datasets")
        total = _scope_count(page, "All datasets")
        _select(page, 0, "Data Sources")
        page.get_by_role("heading", name="Data Sources", exact=True).wait_for(
            timeout=_TIMEOUT
        )
        _select(page, 1, "Example")
        selected = _scope_count(page, "Example")
        assert 0 < selected < total, "Fixture must contain another dataset"
        _wait_storage(page, "Data Sources", "Example")

        page.reload()
        _assert_restored(page, selected)
        reopened = first.new_page()
        reopened.goto(url)
        _assert_restored(reopened, selected)

        other = second.new_page()
        other.goto(url)
        _wait_storage(other, "Overview", "All datasets")
        assert _scope_count(other, "All datasets") == total

        _select(reopened, 1, "All datasets")
        assert _scope_count(reopened, "All datasets") == total
        _wait_storage(reopened, "Data Sources", "All datasets")
        reopened.reload()
        reopened.get_by_role("heading", name="Data Sources", exact=True).wait_for(
            timeout=_TIMEOUT
        )
        assert _scope_count(reopened, "All datasets") == total
        _wait_storage(other, "Overview", "All datasets")
    finally:
        first.close()
        second.close()
