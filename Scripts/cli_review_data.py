"""Maintain independent approvals for CLI rollout. Read as data without importing."""

REVIEWS = r"""
[
  {
    "path": "Scripts/check_help.py",
    "sha256": "f5bed23845259d3261666f34e569dfd2b4cc2a69bb8574c195b1e6359d83372b",
    "entries": ["python -B -m Scripts.check_help"],
    "pending": ""
  },
  {
    "path": "Scripts/help_options.py",
    "sha256": "3f79fda3a7e164838ea229c87239e7bfe634575ce49ee13a6eef2a289911487f",
    "entries": ["python -B -m Scripts.check_help"],
    "pending": ""
  },
  {
    "path": "Scripts/help_verification.py",
    "sha256": "bba314a934b73ca8d009287e872c094a87c6fd120d51b1151d344d8ed5e918fc",
    "entries": ["python -B -m Scripts.check_help"],
    "pending": ""
  },
  {
    "path": "website/public/copy.js",
    "sha256": "2cd0aa024409b20a8e86277610dc2c17b15b791a6e3670722bcbe8c1d6a67ece",
    "browser": "The page loads this clipboard handler for command buttons. It copies displayed text without parsing it."
  },
  {
    "path": "website/public/motion.js",
    "sha256": "ea0621d91cd88341bb5e2c28deff40632478f54de4ed2a77e52c3eef29a87d21",
    "browser": "The page reads the saved theme and reserves header space before rendering. It accepts no command arguments."
  },
  {
    "path": "Scripts/check_docstrings.py",
    "sha256": "21e6cd5544519a1d553d1a2435c10b6fe15e984358458874456a270848a5a408",
    "entries": [
      "check-docstrings"
    ],
    "pending": "Review the independent transport evidence before full acceptance."
  },
  {
    "path": "Scripts/documentation_report.py",
    "sha256": "ab76a845a9eeaddf061981950adafebfbe8241d389f2ad06af6e9a30cb09e045",
    "entries": [
      "check-docstrings"
    ],
    "pending": "The standalone report remains separate from the regression check."
  }
]
"""
