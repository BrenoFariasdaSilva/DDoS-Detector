"""Browser regression for the browser-local dashboard appearance."""


def _ready(page):
    page.get_by_text("DDoS-Detector — Experiment Analytics", exact=True).wait_for(timeout=30000)


def _load(context, url):
    page = context.new_page()
    page.goto(url)
    _ready(page)
    return page


def _assert_theme(page, choice, background):
    from playwright.sync_api import expect

    control = page.get_by_test_id("stSidebar").get_by_role("radio", name=choice, exact=True)
    expect(control).to_be_checked(timeout=30000)
    page.wait_for_function(
        "color => getComputedStyle(document.documentElement).getPropertyValue('--ddos-background').trim() === color",
        arg=background,
        timeout=30000,
    )


def check_theme_persistence(browser, url):
    """Exercise both palettes, reload, new tabs, and independent profiles."""
    first = browser.new_context(color_scheme="light")
    second = browser.new_context(color_scheme="dark")
    try:
        page = _load(first, url)
        _assert_theme(page, "System", "#F5F9FE")
        page.get_by_test_id("stSidebar").get_by_text("Dark", exact=True).click()
        _assert_theme(page, "Dark", "#0B121C")
        page.reload()
        _assert_theme(page, "Dark", "#0B121C")
        page.close()
        page = _load(first, url)
        _assert_theme(page, "Dark", "#0B121C")
        other = _load(second, url)
        _assert_theme(other, "System", "#0B121C")
        other.emulate_media(color_scheme="light")
        _assert_theme(other, "System", "#F5F9FE")
        page.get_by_test_id("stSidebar").get_by_text("Light", exact=True).click()
        _assert_theme(page, "Light", "#F5F9FE")
        page.reload()
        _assert_theme(page, "Light", "#F5F9FE")
        _assert_theme(other, "System", "#F5F9FE")
    finally:
        first.close()
        second.close()
