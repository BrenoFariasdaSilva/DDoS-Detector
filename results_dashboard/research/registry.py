"""Register research transformations independently of navigation."""

from results_dashboard.research.contracts import Analyzer

ANALYZERS: dict[str, tuple[Analyzer, ...]] = {}

from results_dashboard.research.descriptor import descriptor_analyses

ANALYZERS["descriptor"] = (*ANALYZERS.get("descriptor", ()), descriptor_analyses)

def analyze(producer, frame, raw=None):
    """Dispatch registered analyses for the selected artifact only."""
    return [result for analyzer in ANALYZERS.get(producer, ()) for result in analyzer(frame, raw)]
