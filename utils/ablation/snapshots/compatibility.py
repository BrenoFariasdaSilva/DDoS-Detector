"""Preserve scientific cache keys across audited storage and console changes."""

# Only exact audited file pairs are equivalent. Any further edit invalidates the cache.
_EQUIVALENT = {
    (
        "ablation.py",
        "981dad1b55d98871bed03a435d5ac5883d62ded19172c7ac355f15b6aafec270",
    ): "6a290b50e9553addbd220d2e1ed35f2adb9e75579d8fff4aaf5f886c8743ac68",
    (
        "configuration.py",
        "57d522a300963825f3d960cc0493a594be219aa5232980440122adbb9e1edc67",
    ): "d1ac23eb6a6c6c6f5aa3697df71f0fe08a712335b176405547da439eb6b5aa6b",
    (
        "incremental.py",
        "f3189489400b5685fda8bdaa1e2a029f99f8a98e1ae13e24413e178016579786",
    ): "baa29a916a0908eb6b8033db8a50ef0a0f2acbb014b826c9c8b618d0ebd5d22c",
    (
        "benchmark.py",
        "1ff0b330460a400ff992a7f7ffd9c808ae569f0e2115a1df114e68b4ea59e16d",
    ): "828f367d3d7c3112c4f24fbfd80113b1947546a9a337226181522b2b7c15cbf4",
    (
        "incremental.py",
        "c75d94d3cf45ae67b067cafc89e86f9d50a16e878b246033b52c43fa0cb5a444",
    ): "b9bfcf708f1b72ae4417d33a97c4b4eb6d6482214a2f57e07f7d8884db38ffca",
    (
        "reporting.py",
        "f024bd197d5e71f68de566d8a98a0a4536d649f7e098a39a1065075da5b5991e",
    ): "97268979018cec0fb51ad89818c3e515ea9cba4f901863b737ab8aed22697adf",
}


def equivalent_digest(name: str, digest: str) -> str:
    """Normalize known non-scientific revisions without excluding modules from analysis."""
    return _EQUIVALENT.get((name, digest), digest)
