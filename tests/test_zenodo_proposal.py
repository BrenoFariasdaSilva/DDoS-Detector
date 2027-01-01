"""Exercise local Zenodo review fields without authentication or network access."""

import json
from pathlib import Path
import tempfile
import unittest

from Scripts import zenodo_publish as publisher


class ProposalTests(unittest.TestCase):
    """Check the identity and approval boundaries of the local metadata preview."""

    def setUp(self):
        """Supply an isolated review directory and distinct archive and manifest identities."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.local = Path(temp.name)
        self.index = {"selected": ["CICDDoS2019"], "sha256": "a" * 64, "included": {"results.csv": {}}}
        self.files = {"manifest.json": {"sha256": "b" * 64}}
        self.path = self.local / ("b" * 64 + ".review.json")

    def test_defaults_without_review(self):
        """Retain existing single and combined titles and omit optional fields by default."""
        for names, series in ((["CICDDoS2019"], "CICDDoS2019"), (["A", "B"], "ALL-DATASETS")):
            with self.subTest(names=names):
                index = dict(self.index, selected=names)
                key, metadata, blockers, path = publisher.proposal(index, self.files, self.local)
                self.assertEqual(metadata["title"], f"DDoS-Detector results — {series}")
                self.assertEqual(metadata["keywords"], [f"ddos-series-{key}", "ddos-snapshot-" + "a" * 64])
                self.assertNotIn("language", metadata)
                self.assertNotIn("related_identifiers", metadata)
                self.assertTrue(blockers)
                self.assertFalse(path.exists())

    def test_current_review_overrides(self):
        """Preserve fresh identifiers and require separate sign-off even with complete descriptive fields."""
        links = [
            {
                "identifier": "https://example.org/results",
                "relation": "isDerivedFrom",
                "scheme": "url",
                "resource_type": "dataset",
            }
        ]
        review = dict(
            title="Revised results",
            creators=[{"name": "Researcher, Example"}],
            license="cc-by-4.0",
            description="New results",
            attribution={"CICDDoS2019": "Source credit"},
            language="eng",
            related_identifiers=links,
            keywords=["Testing", "Testing"],
            approved_manifest="c" * 64,
        )
        self.path.write_text(json.dumps(review))
        key, metadata, blockers, _ = publisher.proposal(self.index, self.files, self.local)
        self.assertEqual(metadata["title"], review["title"])
        self.assertEqual(metadata["keywords"], [f"ddos-series-{key}", "ddos-snapshot-" + "a" * 64, "Testing"])
        self.assertEqual(metadata["language"], "eng")
        self.assertEqual(metadata["related_identifiers"], links)
        self.assertIn("Source credit", metadata["description"])
        self.assertEqual(blockers, ["ownership, authors, contributors, license and privacy sign-off"])
        self.path.write_text(json.dumps(dict(review, approved_manifest="b" * 64)))
        self.assertEqual(publisher.proposal(self.index, self.files, self.local)[2], [])

    def test_invalid_fields(self):
        """Block malformed fields and reserved keyword impersonation before upload."""
        for review in (
            {"title": " "},
            {"language": "en"},
            {"keywords": "text"},
            {"keywords": [None]},
            {"keywords": ["DDOS-SERIES-stale"]},
            {"keywords": [" ddos-snapshot-old"]},
            {"related_identifiers": {}},
            {"related_identifiers": [{"identifier": "example"}]},
            {"related_identifiers": [{"identifier": "example", "relation": " "}]},
        ):
            with self.subTest(review=review), self.assertRaises(publisher.Blocked):
                self.path.write_text(json.dumps(review))
                publisher.proposal(self.index, self.files, self.local)
