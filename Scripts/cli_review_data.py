"""Maintain independent approvals for CLI rollout. Read as data without importing."""

REVIEWS = r"""
[
  {
    "path": "website/public/copy.js",
    "sha256": "2cd0aa024409b20a8e86277610dc2c17b15b791a6e3670722bcbe8c1d6a67ece",
    "browser": "The page loads this clipboard handler for command buttons. It copies displayed text without parsing it."
  },
  {
    "path": "website/public/motion.js",
    "sha256": "427cf4e944599ee320a3ce1a42d1f91f0755f0ae1dfb9293db3921d75b56a701",
    "browser": "The page restores theme and motion preferences from browser storage before rendering."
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
