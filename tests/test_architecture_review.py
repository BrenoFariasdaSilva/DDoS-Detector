"""Exercise the architecture policy on source snippets without importing the application."""

import json
import unittest
from unittest.mock import patch

from Scripts import architecture_ai as ai
from Scripts import architecture_review as review


def signature(source):
    with patch.object(review, "git", side_effect=["100644", source]):
        return review.signature("HEAD", "stacking.py")


class ArchitectureReviewTest(unittest.TestCase):
    def test_ignore_implementation_changes(self):
        assert signature("def main():\n    execute_runs(tasks)") == signature(
            "def main():\n    print('starting')\n    execute_runs(other_tasks)"
        )
        assert signature("def memory_hint():\n    if config.get('explainability'):\n        return False") == {}

    def test_changed_order_guard_and_entry(self):
        assert signature("def main():\n    scale_and_split()\n    evaluate_on_dataset()") != signature(
            "def main():\n    evaluate_on_dataset()\n    scale_and_split()"
        )
        assert signature("def schedule_explainability_job():\n    if mode != 'original_only': return") != signature(
            "def schedule_explainability_job():\n    if mode == 'original_only': return"
        )
        assert signature("if __name__ == '__main__': main()") != signature("def helper(): pass")

    def test_repinning_is_insufficient(self):
        old = {"components": [{"label": "Train", "sources": [{"line": 1}]}], "connections": []}
        new = {"components": [{"label": "Train", "sources": [{"line": 9}]}], "connections": []}
        assert review.claims(old) == review.claims(new)


class AIReviewTest(unittest.TestCase):
    def test_input_budget_stops_before_network(self):
        with patch.object(ai, "urlopen") as network:
            with self.assertRaisesRegex(SystemExit, "budget"):
                ai.ask("instructions", {"source": "x" * ai.MAX_INPUT_BYTES}, 100)
            network.assert_not_called()

    def test_unsupported_claims_stop_publication(self):
        old = {"components": [{"label": "Train"}], "connections": [],
               "meta": {"repository": {"revision": "base"}}}
        new = {"components": [{"label": "Evaluate"}], "connections": [],
               "meta": {"repository": {"revision": "head"}}}
        with (
            patch.object(ai, "git", side_effect=[json.dumps(old), "diff", "main.py"]),
            patch.object(ai, "evidence", return_value={"main.py:1-2": "source"}),
            patch.object(ai, "ask", side_effect=[new, {"verified": False, "issues": ["wrong guard"]}]),
            self.assertRaisesRegex(SystemExit, "could not verify"),
        ):
            ai.generate("base", "head")
