"""Contracts for presentation-only themes and loopback dashboard launching."""

import io
from pathlib import Path

import plotly.graph_objects as go
import pandas as pd
import pytest

from Dashboards import launcher
from Dashboards.browser_check import output_path
from Dashboards.preferences import prepare_workspace_state, stage_workspace_restore
from Dashboards import producer_charts
from Dashboards.readers import parse_artifact_table
from Dashboards.theme import THEMES, style_chart, theme_css


def test_reference_palettes_and_invariant_stylesheet():
    assert THEMES["light"].background == "#F5F9FE"
    assert THEMES["dark"].background == "#0B121C"
    light = theme_css("Light")
    dark = theme_css("Dark")
    assert light.replace('data-theme="Light"', 'data-theme="Dark"') == dark
    assert "--ddos-accent: #087FC4" in light
    assert "--ddos-accent: #32A9EF" in light
    with pytest.raises(ValueError):
        theme_css("<script>")


def test_chart_theme_does_not_mutate_scientific_figure():
    original = go.Figure(go.Scatter(x=[1, 2], y=[3, 4], marker_color="red"))
    before = original.to_json()
    styled = style_chart(original, "dark")
    assert original.to_json() == before
    assert styled.data[0].marker.color == "red"
    assert styled.layout.paper_bgcolor == THEMES["dark"].surface
    assert styled.layout.xaxis.gridcolor == THEMES["dark"].grid


def test_browser_appearance_restore_preserves_explicit_choice():
    pages = ["Overview"]
    datasets = ["All datasets"]
    state: dict[str, object] = {}
    prepare_workspace_state(state, pages, datasets)
    assert stage_workspace_restore(
        state,
        {
            "kind": "restore",
            "preferences": {"appearance": "Dark"},
            "resolved_theme": "light",
        },
        pages,
        datasets,
    )
    prepare_workspace_state(state, pages, datasets)
    assert state["appearance"] == "Dark"
    assert state["resolved_theme"] == "dark"


def test_system_appearance_updates_chart_theme_without_overriding_explicit_choice():
    pages = ["Overview"]
    datasets = ["All datasets"]
    state = {"appearance": "System", "resolved_theme": "light", "_system_theme": "light"}
    changed = {"kind": "system", "resolved_theme": "dark"}
    assert stage_workspace_restore(state, changed, pages, datasets)
    assert state["resolved_theme"] == "dark"
    state["appearance"] = "Light"
    state["resolved_theme"] = "light"
    assert not stage_workspace_restore(state, {**changed, "resolved_theme": "light"}, pages, datasets)
    assert state["resolved_theme"] == "light"


def test_early_workspace_action_does_not_block_system_theme_hydration():
    state = {"appearance": "System", "_workspace_preferences_changed": True}
    assert stage_workspace_restore(
        state,
        {"kind": "restore", "preferences": {"appearance": "Light"}, "resolved_theme": "dark"},
        ["Overview"],
        ["All datasets"],
    )
    assert state["appearance"] == "System"
    assert state["resolved_theme"] == "dark"


def test_producer_chart_choice_is_scoped_to_artifact(monkeypatch):
    keys = []
    monkeypatch.setattr(producer_charts.st, "subheader", lambda *args: None)
    monkeypatch.setattr(producer_charts.st, "caption", lambda *args: None)
    monkeypatch.setattr(producer_charts, "plotly_chart", lambda *args, **kwargs: None)

    def selectbox(label, choices, **kwargs):
        keys.append(kwargs["key"])
        return choices[0]

    monkeypatch.setattr(producer_charts.st, "selectbox", selectbox)
    frame = pd.DataFrame({"model_name": ["A"], "weighted_f1_score": [0.8], "feature_set": ["all"]})
    numeric = {"weighted_f1_score": frame["weighted_f1_score"]}
    producer_charts.render_producer_charts(frame, numeric, "stacking", "first.csv")
    producer_charts.render_producer_charts(frame, numeric, "stacking", "second.csv")
    assert keys == ["producer-specific-chart:first.csv", "producer-specific-chart:second.csv"]


def test_real_stacking_feature_summary_accepts_explicit_index():
    path = "CICDDoS2019/01-12/Feature_Analysis/Stacking/Stacking_Classifiers_CombinedFiles_Results_top_features.csv"
    table = parse_artifact_table(b",RandomForestClassifier,total\nfeature_a,2,2\n", path)
    assert table.columns == ("feature_name", "RandomForestClassifier", "total")
    assert table.rows == (("feature_a", "2", "2"),)


def test_real_browser_output_must_be_outside_repository(tmp_path):
    repository = Path(__file__).resolve().parent.parent
    with pytest.raises(ValueError, match="outside the repository"):
        output_path(repository / "dashboard-gallery", True)
    assert output_path(tmp_path / "gallery", True) == (tmp_path / "gallery").resolve()


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"DASHBOARD_PORT": "0"}, "port"),
        ({"DASHBOARD_PORT": "65536"}, "port"),
        ({"DASHBOARD_PORT": "oops"}, "integers"),
        ({"DASHBOARD_MAX_PORT_ATTEMPTS": "0"}, "attempt"),
        ({"DASHBOARD_AUTO_PORT": "yes"}, "true or false"),
        ({"DASHBOARD_BASE_URL_PATH": "../secret"}, "base URL"),
        ({"DASHBOARD_FILE_WATCHER": "bad"}, "watcher"),
    ],
)
def test_invalid_launch_settings(values, message):
    with pytest.raises(ValueError, match=message):
        launcher.launch_settings(values)


def test_launcher_defaults_and_backward_compatible_root_path():
    assert launcher.launch_settings({})[:3] == (8517, 100, "DDoS-Detector")
    assert launcher.launch_settings({"DASHBOARD_PORT": "65535"})[1] == 1
    assert launcher.launch_settings({"DASHBOARD_AUTO_PORT": "false"})[1] == 1
    assert launcher.launch_settings({"DASHBOARD_BASE_URL_PATH": "/"})[2] == ""
    assert launcher.dashboard_url(8517, "DDoS-Detector") == "http://127.0.0.1:8517/DDoS-Detector/"
    assert launcher.dashboard_url(8501, "") == "http://127.0.0.1:8501/"
    command = launcher.streamlit_command(8517, "DDoS-Detector", "true", "poll")
    assert "--server.baseUrlPath=DDoS-Detector" in command
    assert "--server.address=127.0.0.1" in command


def test_launcher_skips_three_occupied_ports(monkeypatch, capsys):
    class Server:
        stdout = io.StringIO("Uvicorn server started on 127.0.0.1:8520\n")
        returncode = 0

        def poll(self):
            return None

        def wait(self):
            return 0

    launched = []
    monkeypatch.setattr(launcher, "available", lambda port: port == 8520)
    monkeypatch.setattr(launcher, "healthy", lambda url: True)

    def popen(command, **kwargs):
        launched.append(command)
        return Server()

    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.os, "environ", {"DASHBOARD_PORT": "8517", "DASHBOARD_MAX_PORT_ATTEMPTS": "4"})
    assert launcher.main() == 0
    assert "--server.port=8520" in launched[0]
    assert "URL: http://127.0.0.1:8520/DDoS-Detector/" in capsys.readouterr().out


def test_launcher_retries_child_bind_race_despite_competing_health_response(monkeypatch, capsys):
    class Server:
        def __init__(self, port):
            self.stdout = io.StringIO(
                "Address already in use\n" if port == 8517 else f"Uvicorn server started on 127.0.0.1:{port}\n"
            )
            self.returncode = 1 if port == 8517 else 0

        def poll(self):
            return self.returncode if self.returncode else None

        def wait(self):
            return self.returncode

    launched = []

    def popen(command, **kwargs):
        port = int(next(item.split("=")[1] for item in command if item.startswith("--server.port=")))
        launched.append(port)
        return Server(port)

    monkeypatch.setattr(launcher, "available", lambda port: True)
    monkeypatch.setattr(launcher, "healthy", lambda url: True)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher.os, "environ", {"DASHBOARD_MAX_PORT_ATTEMPTS": "2"})
    assert launcher.main() == 0
    assert launched == [8517, 8518]
    assert "URL: http://127.0.0.1:8518/DDoS-Detector/" in capsys.readouterr().out


def test_launcher_exhaustion_does_not_start_server(monkeypatch):
    monkeypatch.setattr(launcher, "available", lambda port: False)
    monkeypatch.setattr(launcher.os, "environ", {"DASHBOARD_MAX_PORT_ATTEMPTS": "2"})
    assert launcher.main() == 1


def test_launcher_interrupt_during_startup_stops_its_child(monkeypatch):
    class Server:
        stdout = io.StringIO("Uvicorn server started on 127.0.0.1:8517\n")
        stopped = False

        def poll(self):
            return None

        def terminate(self):
            self.stopped = True

        def wait(self):
            return 0

    child = Server()

    def interrupt(url):
        raise KeyboardInterrupt

    monkeypatch.setattr(launcher, "available", lambda port: True)
    monkeypatch.setattr(launcher, "healthy", interrupt)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(launcher.os, "environ", {})
    assert launcher.main() == 130
    assert child.stopped
