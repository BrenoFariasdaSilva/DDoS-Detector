"""Best-effort atomic JSON sidecars for analytics; never alter experiment outputs."""

import json
import os
import tempfile
from pathlib import Path


def publish_metadata(path, value):
    """Publish a sidecar atomically; return False on unsupported or failed metadata."""
    target = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, allow_nan=False, ensure_ascii=False)
        os.replace(temporary, target)
        if target.name == "generation_history.json" or target.name.endswith((".variance.json", ".rfe_folds_meta.json")):
            from utils import provenance

            if provenance.enabled():
                provenance.record_output(target)
        return True
    except (OSError, TypeError, ValueError, OverflowError):
        return False
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
