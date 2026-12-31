# Reading layout regression references

Use these Chrome 159 renders to compare the shared layout after changing
typography, navigation or translations. Follow the [build guide](../../website/README.md)
and compare at the same CSS viewport with device scale 1. Keep captures
outside the deployed tree. Refresh affected references after intentional
design changes. Older revisions retain their original images.

| Reference | What to check |
| --- | --- |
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
