"""Deduplicate explicitly identified conversion events across latest and history files."""

import pandas as pd

from Dashboards.research.converter import conversion_analyses


def history_analyses(documents):
    """Reject conflicting event identities; legacy events lack a reliable deduplication key."""
    events = {}
    for document in documents:
        if not isinstance(document, dict) or document.get("schema_version") != 1:
            continue
        for event in document.get("conversion_events", []):
            if (
                not isinstance(event, dict)
                or not isinstance(event.get("event_id"), str)
                or not event["event_id"]
            ):
                continue
            identity = event["event_id"]
            if identity in events and events[identity] != event:
                raise ValueError("Conflicting conversion event identity")
            events[identity] = event
    return conversion_analyses(pd.DataFrame(events.values()))
