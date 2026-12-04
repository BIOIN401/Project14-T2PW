# PathBank / SMPDB (PathWhiz): how the drawings are read (R0 reader, VIS-24)

Read-only research. Status: PARTIAL. The PathWhiz guide and legend pages (pathbank.org/pathwhiz/guide, smpdb.ca/pathwhiz/legend) returned HTTP 429 or 522 to WebFetch, and when fetched with curl they are client-rendered JavaScript shells with no legend text in the static HTML. The PathWhiz style guide PDF (pathman.smpdb.ca/StyleGuide.pdf) returned 522 (site down). The pathbank.org/about page loaded but has no licence text I could find. Everything below is marked "not verified" unless it was read on a page.

## What was verified
- SMPDB/PathBank diagrams are built with a dedicated PathWhiz drawing palette covering metabolites, proteins (including cofactors), nucleic acids, membranes, subcellular structures, cells, tissues and organs. Source: search-result snippet for https://pmc.ncbi.nlm.nih.gov/articles/PMC3965088 and https://pathbank.org/pathwhiz/guide (snippet only, page not read).
- PathWhiz diagrams carry location annotations (organs, subcellular compartments, cofactors, metabolite and protein locations) and are hyperlinked. Source: same snippet, not read on the page itself.
- A legend page exists at https://smpdb.ca/pathwhiz/legend (linked from the PathWhiz guide). Its contents were NOT read.
- The PathBank/PathWhiz drawing style guide has edge rules such as "add in any missing arrowheads" and not curving an edge more than once. Source: search snippet, PDF not read. Source of the rule: https://pathman.smpdb.ca/StyleGuide.pdf (not read).
- Each pathway also has a simplified black-and-white KEGG-style wire diagram alongside the coloured image. Source: search snippet, not read on the page.

## Per-question status
1. Main chain (direction, wrap): not verified.
2. Side molecules / cofactors: snippet says cofactors are annotated and drawn with the palette; how they are drawn (full node, side arrow, duplicated) is not verified.
3. Compartments: snippet says subcellular compartments are annotated and the palette includes membranes and subcellular structures; shape style and membrane-crossing rendering not verified.
4. Cycles: not verified.
5. Branches: not verified.
6. Enzyme placement: not verified.
7. Labels: not verified.
8. Colour and shape vocabulary: legend not read; not verified.
9. Arrow conventions: style-guide rule about missing arrowheads and single curvature only; rest not verified.
10. Density and whitespace: not verified.
11. Top conventions for a reader: cannot be stated with confidence from this run. The one idea that the snippets support is the separate simplified wire diagram next to the coloured image (a reader-first view). Ease of copy in our SVG renderer: moderate (it is a second, simpler drawing, not a styling change).

## Licence
- Not verified. No free or open licence statement was found on the pages reached. Per the brief, do not save any PathBank or SMPDB image unless the site states a free or open licence. None saved.

## Images saved
- None.

## Open questions / next step
- Re-run this reader later (when the sites are not returning 429/522) against: https://pathbank.org/pathwhiz/guide, https://smpdb.ca/pathwhiz/legend, https://pathman.smpdb.ca/StyleGuide.pdf, and one example pathway page such as a menaquinone or coenzyme A biosynthesis pathway on PathBank. The legend and style guide are the two highest-value reads and are both client-rendered or down.
- Possible fallback: a headless browser read (not used here; the brief forbids login but not rendering), or the PathWhiz paper full text via a non-blocked route.
