"""GA reporting regressions without training or launching a browser."""

import datetime
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import genetic_algorithm as ga


class ReportingTests(unittest.TestCase):
    def test_verbose_winner_matches_saved_mask_and_metrics(self):
        runs = [
            {"best_ind": [1, 0, 0], "metrics": (0.8,) * 12 + (12345,)},
            {"best_ind": [0, 1, 1], "metrics": (0.91,) * 6 + (0.89,) * 6 + (130481,)},
        ]
        output = io.StringIO()
        with (
            patch.object(ga, "CONFIG", {"execution": {"verbose": True}}),
            patch.object(ga, "GA_SELECTION", None),
            patch.object(ga, "save_results", wraps=ga.save_results) as save,
            patch.object(ga, "prepare_output_paths_and_base", return_value=(None,) * 12),
            patch.object(
                ga, "run_model_training_and_evaluation", return_value=(None, None, 0, None, (0.87,) * 6, 0, None, 0)
            ) as evaluate,
            patch.object(ga, "build_and_write_run_results") as write,
            patch.object(ga, "build_save_results_metadata"),
            patch.object(ga, "send_exception_via_telegram"),
            patch.object(ga, "analyze_results"),
            redirect_stdout(output),
        ):
            ga.finalize_sweep_best_result(
                (20, runs, set()), ["a", "b", "c"], None, None, None, None, "data.csv", 200, 0.5, 0.01, 42
            )
        self.assertEqual(save.call_args.args[0], runs[1]["best_ind"])
        self.assertEqual(save.call_args.kwargs["metrics"], (0.91,) * 6 + (None,) * 6)
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.args[0], ["b", "c"])
        self.assertEqual(write.call_args.args[5], (0.91,) * 6 + (0.87,) * 6)
        self.assertEqual(output.getvalue().count("(2 features)"), 2)
        self.assertIn("0.91", output.getvalue())
        self.assertIn("0.87", output.getvalue())
        self.assertNotIn("0.89", output.getvalue())
        self.assertNotIn("130481", output.getvalue())

    def test_summary_keeps_string_targets_in_csv_and_rendered_html(self):
        with tempfile.TemporaryDirectory() as folder:
            config = {"genetic_algorithm": {"export": {"results_dir": folder}}}
            with (
                patch.object(ga, "CONFIG", config),
                patch.object(ga, "render_table_image") as render,
                patch.object(ga, "ensure_figure_min_4k_and_save"),
                patch.object(ga.sns, "boxplot"),
                patch.object(ga.run_metadata, "current_hardware", return_value="test"),
            ):
                ga.analyze_top_features(pd.DataFrame({"seq": [3, 5, 1, 1]}), ["z", "z", "a", "a"], ["seq"], "x.csv")
            csv = ga.selection_evidence.training_directory(Path(folder), "x.csv") / "x_feature_summary.csv"
            frame = pd.read_csv(csv)
            self.assertEqual(frame["Target"].tolist(), ["a", "z"])
            self.assertEqual(frame["seq_mean"].tolist(), [1, 4])
            styled, path = render.call_args.args
            self.assertEqual(path, csv.with_suffix(".png"))
            html = styled.to_html()
            for value in ("Target", "a", "z"):
                self.assertIn(f">{value}<", html)

    def test_completion_sound_runs_before_teardown_and_is_optional(self):
        for enabled in (True, False):
            with (
                patch.object(ga, "CONFIG", {"execution": {"play_sound": enabled}, "sound": {"file": "end.wav"}}),
                patch.object(ga, "send_telegram_message"),
                patch.object(ga.platform, "system", return_value="Linux"),
                patch.object(ga, "verify_filepath_exists", side_effect=OSError("unavailable")) as check,
                redirect_stdout(io.StringIO()) as output,
            ):
                ga.finalize_ga_run("test", datetime.datetime.now(), {})
                self.assertEqual(check.call_count, int(enabled))
                self.assertEqual("completion sound unavailable" in output.getvalue(), enabled)
