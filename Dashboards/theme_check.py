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


def _assert_widget_contrast(page, text, surface, muted):
    """Check the menu portal and multiselect colors that bypass Streamlit's theme variables."""
    page.get_by_test_id("stSidebar").get_by_role("combobox", name="Dashboard").click()
    option = page.get_by_role("option", name="Overview", exact=True)
    option.wait_for()
    assert option.evaluate("element => getComputedStyle(element).color") == text
    page.keyboard.press("Escape")

    filter_input = page.get_by_role("combobox", name="Filter columns")
    if not filter_input.is_visible():
        page.get_by_text("Table controls", exact=True).first.click()
    filter_input.wait_for()
    colors = filter_input.evaluate(
        "element => ({"
        "surface: getComputedStyle(element.parentElement.parentElement).backgroundColor,"
        "placeholder: getComputedStyle(element, '::placeholder').color,"
        "arrow: getComputedStyle(element.parentElement.parentElement.querySelector('button')).color"
        "})"
    )
    assert colors == {"surface": surface, "placeholder": muted, "arrow": text}


def check_theme_persistence(browser, url):
    """Exercise both palettes, reload, new tabs, and independent profiles."""
    first = browser.new_context(color_scheme="light")
    second = browser.new_context(color_scheme="dark")
    try:
        page = _load(first, url)
        _assert_theme(page, "System", "#F5F9FE")
        page.get_by_test_id("stSidebar").get_by_text("Dark", exact=True).click()
        _assert_theme(page, "Dark", "#0B121C")
        _assert_widget_contrast(page, "rgb(241, 247, 255)", "rgb(20, 35, 51)", "rgb(181, 200, 220)")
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
        _assert_widget_contrast(page, "rgb(20, 40, 61)", "rgb(255, 255, 255)", "rgb(82, 103, 127)")
        page.reload()
        _assert_theme(page, "Light", "#F5F9FE")
        _assert_theme(other, "System", "#F5F9FE")
    finally:
        first.close()
        second.close()
