"""Verified completed-output records for script-specific OOM recovery."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import stat
import time
from collections.abc import Iterator
from typing import Any

from utils.artifact_integrity import sha256_stream
from utils.atomic_file import atomic_write


def recovery_configs(config: dict) -> tuple[dict, ...]:
    """Accept only the historical spelling of the unused null stacking target."""
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("target_column") is not None:
        return (config,)
    alternate = dataset.copy()
    if "target_column" in dataset:
        del alternate["target_column"]
    else:
        alternate["target_column"] = None
    return config, {**config, "dataset": alternate}


class RecoveryDigest:
    """Hash a common stream once for each compatible configuration prefix."""

    def __init__(self, config: dict, lookup: list[str] | None):
        self.lookup = lookup
        self.hashes = [
            hashlib.sha256(json.dumps(candidate, sort_keys=True, default=str).encode("utf-8"))
            for candidate in (recovery_configs(config) if lookup is not None else (config,))
        ]

    def update(self, data: bytes) -> None:
        """Reuse already computed source digests for both lookup candidates."""
        for digest in self.hashes:
            digest.update(data)

    def hexdigest(self) -> str:
        """Return only the exact identity for publication, retaining alternatives for lookup."""
        if self.lookup is not None:
            self.lookup.extend(digest.hexdigest() for digest in self.hashes)
        return self.hashes[0].hexdigest()


def observe_digest(path: Path, role: str, digest: str) -> None:
    """Report an existing digest without reopening the file or requiring metadata availability."""
    from utils.provenance import enabled, record_digest

    if enabled():
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        record_digest(role, digest, size=size)


def file_sha256(path: Path) -> str:
    """Hash a regular file in bounded memory."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f'not a regular artifact: {path}')
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f'not a regular artifact: {path}')
        return sha256_stream(stream)


# Only exact reviewed operational source revisions retain their previous identity.
_SCIENTIFIC_SOURCE_COMPATIBILITY: dict[tuple[str, str], str] = {
    # Offline descriptor help preserves worker defaults, sampling and report ownership.
    (
        'dataset_descriptor.py',
        '6a5a1f994e2e1026ee4fd20e3582ef3591af514b3540c5a63a0dbfa533bc27e4',
    ): '60bf64a70e81c3b700a40db7200f3b0296259cd9ba86ab328d92c222e83b10dc',
    # Null-target lookup compatibility preserves the constrained sampling and report policy.
    (
        'dataset_descriptor.py',
        '5d15d7ce4a934ddf391f2e7a5f6124732427fa05d0dbc784218f95dce7cc0203',
    ): '60bf64a70e81c3b700a40db7200f3b0296259cd9ba86ab328d92c222e83b10dc',
    # Formatting and type annotations preserve the descriptor's current sampling policy.
    (
        'dataset_descriptor.py',
        '3dd38283a00dfdfa02c1ba57ee09444db0df4fa7b36147ed2f0ff67856950fc4',
    ): '7d61c012538373f39f2d5a8bfeaf663c2e4cf2951d8c61147ff5078d94814134',
    # The baseline still binds labels, selected predictors and record paths.
    # Explicit targets use isolated paths and corrected CV uses a distinct mode.
    (
        'main.py',
        '0ce315819cdc0e3a1863883f0127b8666e18c535b867139e6336ad4418c6fd78',
    ): 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
    (
        'main.py',
        'e56b0e9e7a7bc795ebbf8504eba87abf5f3ee1aa782c737072178753db4efc3e',
    ): 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
    (
        'main.py',
        '352b77cf690b451f25c18e2e04572dfc431b0d57fc895010322e4312fe106d9a',
    ): 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
    (
        'dataset_converter.py',
        '9ea4f5bcf58ae71d6927e20aad05b97bfd2fda66ae95ee1d8b35af6e164a64be',
    ): '0d251a2eaef4d364fbfed1866d970c695343297ecb33f79ff5abcfa655c2bc3c',
    (
        'dataset_converter.py',
        '44d0e6895c9d03bc0493a1de12b611dd18f33a977a80425b34fab71ed28b27f4',
    ): '0d251a2eaef4d364fbfed1866d970c695343297ecb33f79ff5abcfa655c2bc3c',
    (
        'dataset_descriptor.py',
        'ad4973a6e18fb6ede58c0a9dda3bd5519c7585e838204805ab08a4fb04636507',
    ): 'f380d26e6b16b43db1f44d4578e0781c307cfd17a28fe604875ca61d5d1a1f4d',
    (
        'pca.py',
        '427fe5b449dbff3673198c580624144e6a32faf40e1e09c1aaca211869a62dd7',
    ): '15e7363e50a323841e3c637cb6338c569bd9b785fb9cb482d785a4474f63d6df',
    (
        'rfe.py',
        '49ba853d14e1228290de3e23f8945533053ee67d8a562025d941f239838f8538',
    ): 'f028ce1c5219566ea7759498849a1a665b9a2887d0f307557b9973400f70f4b5',
    (
        'dataset_converter.py',
        '68418646cbd8bafc6e6a1ab33a47203b1108c07a345e91008b9c8c24949f4ac4',
    ): '0d251a2eaef4d364fbfed1866d970c695343297ecb33f79ff5abcfa655c2bc3c',
    (
        'dataset_descriptor.py',
        '06ba2e4be344148a96dde9da57473abfd4b612b478202544c3670c318edc29c3',
    ): 'f380d26e6b16b43db1f44d4578e0781c307cfd17a28fe604875ca61d5d1a1f4d',
    (
        'main.py',
        'e12d86fdcfe66324784c4462f6f70a748b6c47dfe15ab3085255b6d34d49a9c2',
    ): 'e5c460b278e58fd78c2d482628fbdfd01710fd16fc7dd60f4548b666bf44875d',
    (
        'pca.py',
        'e9fa1fde268cd9eba35661484c7143d96d22042094bac8e6558607cb9bfa6bd3',
    ): 'e4489fac1c1dff81a3033d99a57dd982168cd1640d0b6e379005a177e769201c',
    (
        'pca.py',
        '86cf5df0b82eaa25229d90212a52250f93c36db51b0985e9ca06c67ca733eba7',
    ): '15e7363e50a323841e3c637cb6338c569bd9b785fb9cb482d785a4474f63d6df',
    (
        'rfe.py',
        '913330e8c94a155d3257f06ed2bbe16a45e2250af076feb110410a8afd60e230',
    ): 'f028ce1c5219566ea7759498849a1a665b9a2887d0f307557b9973400f70f4b5',
    (
        'rfe.py',
        '54064256373be07ff2e2f4a7941f0112bc75e7fc9b903806008ab21baf9254be',
    ): '02f8c0d87ce34562b0ffb31faec83bf94586876969cf476aa860c614434e4a04',
}


def scientific_source_sha256(path: Path) -> str:
    """Preserve native cache identities only for exact reviewed operational edits."""
    return compatible_source_digest(path, file_sha256(path))


def compatible_source_digest(path: Path, digest: str) -> str:
    """Resolve a previously hashed script using the same exact byte allowlist."""
    return _SCIENTIFIC_SOURCE_COMPATIBILITY.get((path.name, digest), digest)


def record_validated_recovery(checkpoint: object, progress: object) -> None:
    """Acknowledge consumed native progress without changing scientific outcomes."""
    try:
        from utils.oom_notifications import notify_native_progress

        notify_native_progress(str(checkpoint), str(progress))
    except Exception:
        return None


def record_recovery_completion() -> None:
    """Acknowledge successful native completion without changing exit semantics."""
    try:
        from utils.oom_notifications import notify_recovery_completed

        notify_recovery_completed()
    except Exception:
        return None


def completion_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + '.oom-complete.json')


def completed_matches(output: Path, identity: str) -> bool:
    """Accept only the expected identity and exact bytes of a completed file."""
    try:
        record = json.loads(completion_path(output).read_text(encoding='utf-8'))
        return (
            isinstance(record, dict)
            and record.get('schema_version') == 1
            and record.get('identity') == identity
            and record.get('sha256') == file_sha256(output)
        )
    except (OSError, ValueError, TypeError):
        return False


def publish_completion(output: Path, identity: str) -> None:
    """Publish completion only after the final output has been fully written."""
    digest = file_sha256(output)
    record = {'schema_version': 1, 'identity': identity, 'sha256': digest}

    def write_record(staged: str) -> None:
        Path(staged).write_text(json.dumps(record, sort_keys=True), encoding='utf-8')

    atomic_write(completion_path(output), write_record)
    observe_digest(output, "output", digest)


def bundle_completed_matches(output: Path, identity: str) -> bool:
    """Verify every file belonging to one completed multi-artifact operation."""
    try:
        record = json.loads(completion_path(output).read_text(encoding='utf-8'))
        artifacts = record.get('artifacts') if isinstance(record, dict) else None
        return (
            isinstance(record, dict)
            and record.get('schema_version') == 2
            and record.get('identity') == identity
            and isinstance(artifacts, dict)
            and str(output.resolve()) in artifacts
            and all(
                isinstance(path, str) and isinstance(digest, str) and file_sha256(Path(path)) == digest
                for path, digest in artifacts.items()
            )
        )
    except (OSError, ValueError, TypeError):
        return False


def publish_bundle_completion(output: Path, identity: str, artifacts: list[Path]) -> None:
    """Publish one completion record after all required outputs exist."""
    paths = {str(path.resolve()): file_sha256(path) for path in [output, *artifacts]}
    record = {'schema_version': 2, 'identity': identity, 'artifacts': paths}

    def write_record(staged: str) -> None:
        Path(staged).write_text(json.dumps(record, sort_keys=True), encoding='utf-8')

    atomic_write(completion_path(output), write_record)
    for path, digest in paths.items():
        observe_digest(Path(path), "output", digest)


@contextmanager
def output_lock(output: Path) -> Iterator[None]:
    """Serialize verification and publication by final output path."""
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_suffix(output.suffix + '.oom.lock')
    with lock_path.open('a+b') as lock_file:
        if os.name == 'nt':
            msvcrt: Any = importlib.import_module('msvcrt')

            if lock_file.seek(0, os.SEEK_END) == 0:
                lock_file.write(b'\0')
                lock_file.flush()
            while True:
                lock_file.seek(0)
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
