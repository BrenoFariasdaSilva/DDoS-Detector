"""Preserve scientific cache keys across the storage-only change from 5839d44e."""

# Only exact audited file pairs are equivalent. Any further edit invalidates the cache.
_EQUIVALENT = {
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
    """Normalize known storage-only revisions without excluding modules from analysis."""
    return _EQUIVALENT.get((name, digest), digest)
