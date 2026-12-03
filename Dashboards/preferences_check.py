"""Browser regression for local workspace choices and profile isolation."""


def check_workspace_preferences(browser, url):
    """Assert actual browser storage, reload restoration and profile isolation."""
    first = browser.new_context()
    second = browser.new_context()
    try:
        page = first.new_page()
        page.goto(url)
        sidebar = page.get_by_test_id("stSidebar")
        page.wait_for_function("""() => JSON.parse(localStorage.getItem('ddos-detector:workspace:v1') || '{}').workspace_page === 'Overview'""", timeout=30000)
        sidebar.get_by_role("combobox").nth(0).click()
        page.get_by_role("option", name="Data Sources", exact=True).click()
        page.get_by_role("heading", name="Data Sources", exact=True).wait_for(timeout=30000)
        sidebar.get_by_role("combobox").nth(1).click()
        page.get_by_role("option", name="Example", exact=True).click()
        page.wait_for_function("""() => { const p = JSON.parse(localStorage.getItem('ddos-detector:workspace:v1') || '{}'); return p.workspace_page === 'Data Sources' && p.workspace_dataset === 'Example'; }""", timeout=30000)
        page.reload()
        page.get_by_role("heading", name="Data Sources", exact=True).wait_for(timeout=30000)
        sidebar.get_by_test_id("stSelectbox").nth(1).get_by_text("Example", exact=True).wait_for(timeout=30000)
        other = second.new_page()
        other.goto(url)
        other.wait_for_function("""() => JSON.parse(localStorage.getItem('ddos-detector:workspace:v1') || '{}').workspace_page === 'Overview'""", timeout=30000)
    finally:
        first.close()
        second.close()
