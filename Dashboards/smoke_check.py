"""Exercise dashboard navigation with a temporary result fixture."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from Dashboards.profiles import PROFILES
from Dashboards.fixtures import create_fixtures


def main() -> None:
    """Verify startup and all registered producer pages."""
    import atexit

    from streamlit.testing.v1 import AppTest
    from streamlit.testing.v1.app_test import TMP_DIR

    # Streamlit owns this shared directory until all AppTest runs finish.
    atexit.register(TMP_DIR.cleanup)

    application = Path(__file__).with_name("app.py")

    with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ):
        root = Path(temporary)

        create_fixtures(root)

        os.environ.pop("DDOS_DASHBOARD_CONFIG", None)
        os.environ["DDOS_RESULTS_ROOT"] = str(root)
        os.environ["DDOS_EXPLAINABILITY_ROOT"] = str(root / "Explainability")
        os.environ["DDOS_MEMORY_WATCH_ROOT"] = str(root / "Memory_Watch")

        test = AppTest.from_file(str(application))
        test.run(timeout=60)

        if test.exception:
            raise AssertionError(str(test.exception))

        for page in [
            *[profile.title for profile in PROFILES.values()],
            "Research Workspace",
            "Data Explorer",
            "Data Sources",
            "Metric Definitions",
        ]:
            test.sidebar.selectbox[0].set_value(page).run(timeout=60)

            if test.exception or test.error:
                raise AssertionError(f"{page}: {test.exception}; {test.error}")
            if page in {profile.title for profile in PROFILES.values()}:
                for control in test.selectbox:
                    if control.label == "Result artifact":
                        for option in list(control.options):
                            # AppTest uses actual option values when the widget supplies objects.
                            # The default selection already exercises the producer data.
                            if not option:
                                raise AssertionError(f"Empty artifact option for {page}")

        print("All dashboard navigation smoke checks passed.")


if __name__ == "__main__":
    main()
