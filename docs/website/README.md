# Reading layout regression references

Use these reference renders to compare the shared layout after changing
typography, navigation or translations. Follow the [build guide](../../website/README.md)
and compare at the same CSS viewport with device scale 1. Keep captures
outside the deployed tree. Refresh affected references after intentional
design changes. Older revisions retain their original images.

| Reference | What to check |
| --- | --- |
| [Portuguese dark theme](night.png) | At 390 × 844, compare the animated classification illustration in the dark palette. |
| [English desktop](overview.png) | At 1440 × 1000, check the reading column and adjacent figure. |
| [English tablet](tablet.png) | At 768 × 1024, check the compact header and stacked figure. |
| [Brazilian Portuguese phone](overview-mobile.png) | At 390 × 844, check both actions and long localized labels. |
| [Keyboard focus](menu.png) | At 390 × 844, tab to the first menu link. The open list pushes content down. Escape restores focus. |
| [Reduced motion](reduced.png) | At 320 × 844 with reduced motion enabled, check the still opening and reachable links. |
| [Synthetic rows](observations.png) | At 1440 × 1000, compare the source links, duplicate annotation and missing score. |
| [Mobile scores](observations-mobile.png) | At 390 × 844 in Portuguese, scroll the table to its final column. The condition and counts should remain visible. |
| [Original selected](contrast.png) | At 1440 × 1000, focus Original and press Space. Compare the selected value with the table. |
| [Missing score](missing.png) | At 390 × 844 in Portuguese, select weighted F1. Only the original mark remains. |
| [Restored pair](reset.png) | At 390 × 844 in English, reset the chart and check both marks and the signed difference. |
| [trace](trace.png) | English input selection at 1440 × 1000. |
| [predictors](predictors.png) | Paused on the chosen columns in English at 1440 × 1000. |
| [held-out](held-out.png) | English evaluation step at 1440 × 1000. |
| [trace-end](trace-end.png) | Separate English example destination at 1440 × 1000. |
| [trace-phone](trace-phone.png) | Portuguese introduction at 390 × 844. |
| [trace-touch](trace-touch.png) | Portuguese stage controls at 390 × 844. |
| [still](still.png) | Portuguese reduced motion at 320 × 844. |
| [trace-tablet](trace-tablet.png) | English stacked reading order at 768 × 1024. |
| [columns](columns.png) | Highlighted Portuguese predictors at 390 × 844. |
| [method](method.png) | Core Stacking route in English at 1440 × 1000. |
| [expanded](expanded.png) | Optional paths and focused split explanation at 1440 × 1000 in English. |
| [method-phone](method-phone.png) | Portuguese sensor example and optional paths at 390 × 844. |
| [split-phone](split-phone.png) | Portuguese keyboard focus on the split at 390 × 844. |
| [replay](replay.png) | English installation and replay at 1440 × 1000. |
| [replay-mobile](replay-mobile.png) | Portuguese prerequisites at 390 × 844. |
| [copy-manual](copy-manual.png) | Clipboard denied with the Portuguese command selected at 390 × 844. |
| [receipt](receipt.png) | English replay checks and input limits at 1440 × 1000. |
| [receipt-phone](receipt-phone.png) | English synthetic output checks at 390 × 844. |
| [training](training.png) | English first fit and Wine comparison at 1440 × 1000. |
| [fit](fit.png) | Portuguese first and repeat counts at 390 × 844. |
| [restart](restart.png) | English recovery and mismatch guidance at 1440 × 1000. |
| [restart-mobile](restart-mobile.png) | English restart and clipboard confirmation at 390 × 844. |
| [verify-nav](verify-nav.png) | Verification link in English at 1440 × 1000. |
| [proof](proof.png) | English availability evidence and package pins at 1440 × 1000. |
| [proof-phone](proof-phone.png) | Portuguese availability evidence at 390 × 844. |
| [offline](offline.png) | English offline preparation and limitations at 1440 × 1000. |
| [offline-phone](offline-phone.png) | English verification entry at 390 × 844. |
| [guard](guard.png) | Portuguese parity and Linux worker checks at 390 × 844. |
| [tour](tour.png) | English walkthrough with real dashboard fixtures at 1440 × 1000. |
| [tour-phone](tour-phone.png) | Portuguese table search and focused image at 390 × 844. |
| [export-scopes](export-scopes.png) | English expanded export comparison at 1440 × 1000. |
| [export-phone](export-phone.png) | Portuguese export boundaries at 390 × 844. |
| [research](research.png) | English desktop at 1440 px with the two unmatched fingerprints and separate citation links. |
| [research-phone](research-phone.png) | Portuguese mobile at 390 px with the static deposit and collection links. |
| [lineage](lineage.png) | English at 1440 px after opening the comparison with Enter. |
| [lineage-phone](lineage-phone.png) | Portuguese at 390 px with the comparison expanded and keyboard focus visible. |
| [prior1440](prior1440.png) | Before at 68f1ce19 · English opening at 1440 × 1000. |
| [skip803](skip803.png) | English skip link in focus at 1440 × 1000. |
| [prior390](prior390.png) | Before at 68f1ce19 · Portuguese opening at 390 × 844. |
| [mobile803](mobile803.png) | Portuguese menu focus restored after Escape at 390 × 844. |
| [forced803](forced803.png) | English comparison at 640 × 1000 with forced colors and a selected row. |
| [lost1440](lost1440.png) | Bilingual missing page at 1440 × 1000 with two return routes. |
| [lost390](lost390.png) | Bilingual missing page at 390 × 844. |
| [beforegh1440](beforegh1440.png) | GitHub README before the link at 7a596096 · 1440 × 1000. |
| [aftergh1440](aftergh1440.png) | GitHub README with the verified website at 346aa3e0 · 1440 × 1000. |
| [beforegh390](beforegh390.png) | GitHub mobile README before the link at 7a596096 · 390 × 844. |
| [aftergh390](aftergh390.png) | GitHub mobile README with the centered link at 346aa3e0 · 390 × 844. |
| [live805en1440](live805en1440.png) | Verified production homepage before metadata integration at 7a596096 · English 1440 × 1000. |
| [live805pt-br390](live805pt-br390.png) | Verified production homepage before metadata integration at 7a596096 · Portuguese 390 × 844. |
| [livepreviewen1440](livepreviewen1440.png) | Preview with final metadata at 346aa3e0 · English 1440 × 1000. |
| [livepreviewpt-br390](livepreviewpt-br390.png) | Preview with final metadata at 346aa3e0 · Portuguese 390 × 844. |

## Cross-domain opening and methods

Chromium 160 at device scale 1, source 505938cd with the desktop and tablet search captures refreshed at 003d4548. Check the [desktop](hero-en-dark-1440.png)
and [phone](hero-pt-br-light-390.png) openings. Select Wine with the
[desktop](wine-en-dark-1440.png) and [phone](wine-pt-br-light-390.png) controls.
Search for lightGBM in the [tablet](index-en-light-768.png) and
[desktop](index-en-dark-1440.png) views. Compare the [dark](index-pt-br-dark-390.png)
and [light](index-pt-br-light-390.png) phone results. The illustration is schematic.
The sharing card uses the same opening at rest without controls.
