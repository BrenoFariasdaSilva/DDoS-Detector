"""Capture conversion execution metadata without reading raw output rows again."""

import time
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path

from utils.dashboard_metadata import publish_metadata
from utils.run_metadata import current_hardware
from utils.conversion_integrity import inspect_output
from utils.atomic_file import atomic_write
from utils.oom_artifact import completed_matches, completion_path, output_lock, publish_completion


def _validate_staged_output(staged: Path) -> None:
    evidence = inspect_output(staged)
    if evidence.get('output_verification') in {'invalid_csv', 'invalid_txt', 'unavailable_or_invalid', 'not_regular'}:
        raise ValueError(f'conversion produced invalid output: {staged}')


def observed_conversion(
    converter, frame, destination, *, source_metadata=None, completion_identity=None, completion_allowed=None
):
    """Record success/failure and input shape; never suppress a conversion error."""
    path = Path(destination)
    start = time.perf_counter()
    status = "failed"
    try:
        with output_lock(path):
            if (
                completion_identity is not None
                and completed_matches(path, completion_identity)
                and (completion_allowed is None or completion_allowed())
            ):
                status = "reused"
                return

            def validate(staged: Path) -> None:
                _validate_staged_output(staged)
                if completion_allowed is not None and not completion_allowed():
                    raise ValueError('conversion source or configuration changed during execution')

            atomic_write(path, lambda staged: converter(frame, staged), validate)
            if completion_identity is not None:
                publish_completion(path, completion_identity)
            else:
                completion_path(path).unlink(missing_ok=True)
        status = "success"
    finally:
        try:
            event = {
                "event_id": uuid4().hex,
                "recorded_utc": datetime.now(timezone.utc).isoformat(),
                "input_columns": [str(column) for column in frame.columns],
                "format": path.suffix.lstrip("."),
                "destination": path.name,
                "status": status,
                "elapsed_time_s": time.perf_counter() - start,
                "input_rows_after_cleaning": int(frame.shape[0]),
                "input_columns_after_cleaning": int(frame.shape[1]),
                "output_size_bytes": path.stat().st_size if status in {"success", "reused"} else None,
            }
            if source_metadata is not None:
                event.update(source_metadata)
            event["Hardware"] = current_hardware()
            if status in {"success", "reused"}:
                try:
                    event.update(inspect_output(path))
                    if "output_rows" in event:
                        event["rows_preserved_after_cleaning"] = (
                            event["output_rows"] == event["input_rows_after_cleaning"]
                        )
                        event["column_names_preserved"] = event["output_columns"] == event["input_columns"]
                except Exception:
                    event["output_verification"] = "unavailable_or_invalid"
                from utils import provenance

                if provenance.enabled():
                    if status == "reused":
                        provenance.record_cache_hit()
                    provenance.record_digest("input", event.get("source_sha256"), size=event.get("source_size_bytes"))
                    provenance.record_digest("output", event.get("output_sha256"), size=event.get("output_size_bytes"))
            # Unique event files avoid read-modify-write races between converters.
            if not publish_metadata(
                path.with_name(f"{path.name}.{event['event_id']}.conversion_meta.json"),
                {"schema_version": 1, "conversion_events": [event]},
            ):
                print("[DASHBOARD] Conversion history event unavailable.")
            if not publish_metadata(
                path.with_name(path.name + ".conversion_meta.json"),
                {"schema_version": 1, "conversion_events": [event]},
            ):
                print("[DASHBOARD] Conversion metadata could not be written.")
        except (OSError, ValueError, TypeError, AttributeError):
            print("[DASHBOARD] Conversion metadata unavailable.")
