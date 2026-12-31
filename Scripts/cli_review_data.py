"""Maintain independent approvals for CLI rollout. Read as data without importing."""

REVIEWS = r"""
[
  {
    "path": "Scripts/make_check_help.py",
    "sha256": "df3c8c891bcb668e711c1003737fdc7d6e964af01e0878966ff52da142b88458",
    "entries": ["check-help"],
    "pending": ""
  },
  {
    "path": "Scripts/check_help.py",
    "sha256": "f5bed23845259d3261666f34e569dfd2b4cc2a69bb8574c195b1e6359d83372b",
    "entries": ["python -B -m Scripts.check_help", "check-help"],
    "pending": ""
  },
  {
    "path": "Scripts/help_options.py",
    "sha256": "3f79fda3a7e164838ea229c87239e7bfe634575ce49ee13a6eef2a289911487f",
    "entries": ["python -B -m Scripts.check_help", "check-help"],
    "pending": ""
  },
  {
    "path": "Scripts/help_verification.py",
    "sha256": "bba314a934b73ca8d009287e872c094a87c6fd120d51b1151d344d8ed5e918fc",
    "entries": ["python -B -m Scripts.check_help", "check-help"],
    "pending": ""
  },
  {
    "path": "website/build.test.js",
    "sha256": "f8d386e404e7f8e5252e74ca9a18a7ef592d9d34a5314f56c6473347dbd28496",
    "module": "Node tests launch child commands with fixture arguments and read a CI marker. They define no command options."
  },
  {
    "path": "website/page.js",
    "sha256": "3598f17a8804258cec1f0f6f8a39bdebb3398f4df684306c8e3c8f898e834917",
    "module": "The website builder imports localized markup and passes the language directly to the renderer."
  },
  {
    "path": "website/public/navigation.js",
    "sha256": "e9da6d7c5561caa7ffae2a655a5468a35ef69ebbfee52936c818764bc43ace90",
    "module": "The page reads DOM controls, media queries and URL parameters for navigation in the browser."
  },
  {
    "path": "website/public/trace.js",
    "sha256": "9e78fb604f293df00ad95a66c4cb09f0f9e96e25a3c9f119820f18172fb391c0",
    "module": "The page controls trace playback with native browser events and the current location."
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
