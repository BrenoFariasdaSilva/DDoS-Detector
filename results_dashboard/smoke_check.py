"""Exercise dashboard navigation with a temporary result fixture."""

import os
import tempfile
from pathlib import Path

from results_dashboard.profiles import PROFILES


def main() -> None:
    """Verify startup and all registered producer pages."""
    from streamlit.testing.v1 import AppTest

    application = Path(__file__).with_name("app.py")

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)

        cache = root / "Example" / "Stacking" / "Cache_Results"
        cache.mkdir(parents=True)

        (cache / "Results_Run_1.csv").write_text(
            "model,experiment_run,weighted_f1_score,accuracy\n"
            "RF,1,0.9,0.92\n"
            "LR,1,0.8,0.85\n",
            encoding="utf-8",
        )

        os.environ["DDOS_RESULTS_ROOT"] = str(root)

        test = AppTest.from_file(str(application))
        test.run(timeout=60)

        if test.exception:
            raise AssertionError(str(test.exception))

        for page in [
            *[profile.title for profile in PROFILES.values()],
            "Data Explorer",
            "Data Sources",
            "Metric Definitions",
        ]:
            test.sidebar.selectbox[0].set_value(page).run(timeout=60)

            if test.exception:
                raise AssertionError(f"{page}: {test.exception}")

        print("All dashboard navigation smoke checks passed.")


if __name__ == "__main__":
    main()
