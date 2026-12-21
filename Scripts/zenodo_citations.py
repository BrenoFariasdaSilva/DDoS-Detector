"""Source-paper credit and manual CAIDA reporting for verified Zenodo versions."""

import json
from datetime import datetime, timezone
from pathlib import Path

from Scripts.zenodo_bundle import BackgroundColors, log
from Scripts.zenodo_deposit import journal, require

CATALOG = json.loads(Path(__file__).with_name("zenodo_references.json").read_text(encoding="utf-8"))
CAIDA = CATALOG["CAIDA 2007"][0]
FORM = "https://www.caida.org/catalog/datasets/publications/report-publication/"


def references(selected, review, blockers):
    """Include comparison sources explicitly credited by the manifest reviewer."""
    sources = dict.fromkeys([*selected, *review.get("attribution", {})])
    extra = review.get("references", [])
    if not isinstance(extra, list) or any(not isinstance(ref, str) or not ref.strip() for ref in extra):
        blockers.append("references must be a list of nonempty citations")
        extra = []
    papers = []
    for source in sources:
        if source not in CATALOG and not extra:
            blockers.append(f"reviewed references for {source}")
        papers.extend(CATALOG.get(source, []))
    papers.extend(ref.strip() for ref in extra)
    return list(dict.fromkeys(papers))


def confirmed_at(local, doi):
    """Import the original release receipt only for an exact, confirmed version."""
    receipt = local / "publication-verification.json"
    if receipt.is_file():
        for record in json.loads(receipt.read_text()).get("records", []):
            report = record.get("caida_report", {})
            if (
                record.get("version_doi") == doi
                and record.get("state") == "PUBLISHED"
                and report.get("form") == FORM
                and report.get("status") == "Thank You"
            ):
                return report.get("confirmation_utc")
    return None


def track(local, doi, metadata, expected):
    """Use public metadata, including native Invenio reference and creator objects."""
    actual = [r["reference"] if isinstance(r, dict) else r for r in metadata.get("references", [])]
    require(set(expected) <= set(actual), "Public record is missing reviewed references. Inspect the existing DOI.")
    if CAIDA not in actual:
        return
    with journal(local, "caida-reports") as (state, save):
        reports = state.setdefault("reports", {})
        if not reports.get(doi, {}).get("confirmed_at"):
            authors = [c.get("person_or_org", c)["name"] for c in metadata["creators"]]
            reports[doi] = dict(
                form=FORM,
                title=metadata["title"],
                authors=authors,
                venue="Zenodo",
                date=metadata["publication_date"],
                url=f"https://doi.org/{doi}",
                dataset=CAIDA,
                confirmed_at=confirmed_at(local, doi),
            )
            save()
        if reports[doi]["confirmed_at"]:
            log(f"CAIDA report confirmed for {doi}. Do not resubmit.", BackgroundColors.GREEN)
        else:
            log(
                f"CAIDA report pending for {doi}. Check prior submissions before using {FORM}. "
                f"See {local / 'caida-reports.json'}. After receipt run --confirm-caida {doi}",
                BackgroundColors.YELLOW,
            )


def confirm(local, doi):
    """Record a manual acknowledgement. Never send a form or create a report here."""
    with journal(local, "caida-reports") as (state, save):
        report = state.get("reports", {}).get(doi)
        require(report is not None, "No verified CAIDA report for this version DOI")
        if not report["confirmed_at"]:
            report["confirmed_at"] = datetime.now(timezone.utc).isoformat()
            save()
        log(f"CAIDA report confirmed for {doi}. Do not resubmit.", BackgroundColors.GREEN)
