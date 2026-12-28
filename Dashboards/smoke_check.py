"""Exercise dashboard navigation with a temporary result fixture."""

from contextlib import contextmanager
import os
import threading
import tempfile
from pathlib import Path
from unittest.mock import patch

from Dashboards.profiles import PROFILES
from Dashboards.fixtures import create_fixtures


@contextmanager
def app_test_context(script_path):
    """Give AppTest construction a real session context, restoring the caller afterward."""
    from streamlit.runtime.fragment import MemoryFragmentStorage
    from streamlit.runtime.memory_uploaded_file_manager import MemoryUploadedFileManager
    from streamlit.runtime.pages_manager import PagesManager
    from streamlit.runtime.scriptrunner import ScriptRunContext, add_script_run_ctx
    from streamlit.runtime.scriptrunner_utils.script_run_context import SCRIPT_RUN_CONTEXT_ATTR_NAME
    from streamlit.runtime.state import SafeSessionState, SessionState

    thread = threading.current_thread()
    previous = getattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME, None)
    context = ScriptRunContext(
        session_id="dashboard-check",
        _enqueue=lambda message: None,
        query_string="",
        session_state=SafeSessionState(SessionState(), lambda: None),
        uploaded_file_mgr=MemoryUploadedFileManager("/mock/upload"),
        main_script_path=str(script_path),
        user_info={},
        fragment_storage=MemoryFragmentStorage(),
        pages_manager=PagesManager(str(script_path), setup_watcher=False),
    )
    add_script_run_ctx(thread, context)
    try:
        yield
    finally:
        if previous is None:
            delattr(thread, SCRIPT_RUN_CONTEXT_ATTR_NAME)
        else:
            add_script_run_ctx(thread, previous)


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

        with app_test_context(application):
            test = AppTest.from_file(str(application))
        test.run(timeout=60)

        if test.exception:
            raise AssertionError(str(test.exception))

        for page in [
            *[profile.title for profile in PROFILES.values()],
            "Research Workspace",
            "Ablation Studies",
            "Methodology Comparison",
            "Data Augmentation Comparison",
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
