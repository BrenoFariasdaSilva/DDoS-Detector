"""Browser integration of real inventory search and spreadsheet-safe exports."""

import csv
import re
from Dashboards.preferences_check import _wait_storage


def check_inventory_table(browser, url):
    """Search the native Data Sources table and verify its downloaded rows."""
    from playwright.sync_api import expect

    context = browser.new_context(accept_downloads=True)
    try:
        page = context.new_page()
        page.goto(url)
        _wait_storage(page, "Overview", "All datasets")
        sidebar = page.get_by_test_id("stSidebar")
        sidebar.get_by_role("combobox").first.click()
        page.get_by_role("option", name="Data Sources", exact=True).click()
        page.get_by_role("heading", name="Data Sources", exact=True).wait_for(timeout=30000)
        controls = page.get_by_text("Table controls", exact=True)
        # Streamlit keeps the previous page mounted until its rerun finishes.
        expect(controls).to_have_count(1, timeout=30000)
        controls.click()
        search = page.get_by_test_id("stTextInput").filter(has_text="Search table").get_by_role("textbox")
        search.fill("Other/Converted/data.csv")
        search.press("Enter")
        page.get_by_text(re.compile(r"^Table rows: 1 of \d.*\| Page 1 of 1")).wait_for(timeout=30000)
        page.get_by_test_id("stDataFrame").wait_for(timeout=30000)
        page.get_by_text("Prepare filtered table CSV", exact=True).click()
        download_button = page.get_by_role("button", name="Download filtered visible columns (all matching rows)")
        download_button.wait_for(timeout=30000)
        with page.expect_download(timeout=30000) as downloaded:
            download_button.click()
        with downloaded.value.path().open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 1 and rows[0]["path"].endswith("Other/Converted/data.csv")
        assert not page.get_by_test_id("stException").count()
        print("Inventory table browser search and CSV export passed.")
    finally:
        context.close()
