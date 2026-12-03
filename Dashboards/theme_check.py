"""Browser regression for native, profile-local theme persistence."""


def _open_menu(page):
    page.get_by_test_id("stMainMenuButton").click(timeout=30000)


def _assert_theme(page, name):
    from playwright.sync_api import expect

    expect(page.get_by_role("menuitemradio", name=name, exact=True)).to_have_attribute(
        "aria-checked", "true", timeout=30000
    )


def _ready(page):
    page.get_by_text("DDoS-Detector — Experiment Analytics", exact=True).wait_for(
        timeout=30000
    )


def _load(context, url):
    page = context.new_page()
    page.goto(url)
    _ready(page)
    _open_menu(page)
    return page


def check_theme_persistence(browser, url):
    """Exercise reload, new tabs, both choices, and separate profiles."""
    first = browser.new_context(color_scheme="light")
    second = browser.new_context(color_scheme="light")
    try:
        page = _load(first, url)
        page.get_by_role("menuitemradio", name="Dark", exact=True).click()
        _assert_theme(page, "Dark")
        page.reload()
        _ready(page)
        _open_menu(page)
        _assert_theme(page, "Dark")
        page.close()
        page = _load(first, url)
        _assert_theme(page, "Dark")
        other = _load(second, url)
        _assert_theme(other, "System")
        page.get_by_role("menuitemradio", name="Light", exact=True).click()
        _assert_theme(page, "Light")
        page.close()
        page = _load(first, url)
        _assert_theme(page, "Light")
        _assert_theme(other, "System")
    finally:
        first.close()
        second.close()
