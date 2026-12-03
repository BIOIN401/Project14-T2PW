# Reactome pathway browser diagrams (VIS-24 R0 read)

Status: PARTIAL. The live Reactome pathway browser returned an error page ("Ooops! ... we are working to fix the problem") when fetched at https://reactome.org/PathwayBrowser/ and https://reactome.org/PathwayBrowser/#/R-HSA-2142691, and https://reactome.org/documentation/diagram-legend returned HTTP 404. Most visual claims below are therefore "not verified" against Reactome's own pages. What is verified comes from EBI training pages (Reactome tutorial, EBI Training Online) and search-result snippets. No images saved.

Sources used:
- https://www.ebi.ac.uk/training/online/courses/reactome-exploring-biological-pathways/understanding-the-pathway-browser/diagram-panel/diagram-panel-features (fetched)
- https://www.ebi.ac.uk/training/online/courses/reactome-exploring-biological-pathways/understanding-the-pathway-browser/diagram-panel (search snippet only)
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5860170/ "Reactome enhanced pathway visualization" (search snippet only; PMC fetch hit a reCAPTCHA page)
- https://paintomics.readthedocs.io/en/latest/1_2_reactome/ (search snippet only)

## 1. Main chain: direction and wrapping
Not verified. Reactome's SBGN diagram follows the SBGN Process Description language (search snippet, reactome.org diagram JSON references). Layout direction and wrap rules: not verified.

## 2. Side molecules and cofactors
- Reactome data stores small molecules such as NADH and ATP as separate nodes with class "Chemical" or "SimpleEntity" in the diagram JSON (https://reactome.org/download/current/diagram/R-GGA-196849.json and the "Metabolism of cofactors" diagram JSON, seen in search results). That shows the data model, not the drawing.
- Frequently recurring small molecules such as ATP and water fade out at lower zoom (Paintomics Reactome page, search snippet).
- Whether ATP/ADP/NADH are drawn as full nodes per use, side arrows, or hidden at full zoom: not verified.

## 3. Compartments and membranes
- Reactome models subcellular localisation as part of the pathway model because it matters for regulation (Paintomics page, snippet).
- Compartment box, band or membrane drawing style and how transports cross membranes: not verified.

## 4. Cycles
Not verified.

## 5. Branches
Not verified.

## 6. Enzyme placement and labels
- The Information panel opens when you hover or right-click a molecule, complex or reaction glyph (EBI diagram-panel-features, fetched).
- Complexes: the Molecules tab lists component molecules; right-click on a complex opens its component list (EBI, fetched; older key per search snippet).
- External interactors are shown as numbered red balls on the top-right corner of the entity (EBI diagram-panel-features, fetched). Default interactor source: IntAct.
- Enzyme/catalyst placement and EC/gene label rules: not verified.

## 7. Labels
Not verified (font sizing, truncation, long-name rules).

## 8. Colour and shape vocabulary
- Shapes and colours follow SBGN conventions (search snippet, Reactome diagram references).
- Older figure key (search snippet, not verified current): black = complex; grey = an inference that failed or a small molecule; yellow = orthologous protein; blue = human-only protein.
- Species comparison view: small molecules, DNA and objects with no UniProt entry are uncoloured; multi-member complexes show colour bands for inference success (search snippet).
- Expression overlays colour proteins on a visible-spectrum scale (red = high) (search snippet).
- Current official legend: not verified (the legend URL returned 404).

## 9. Arrow conventions
Not verified for Reactome's own drawing. Reactome states it uses SBGN for reaction detail (search snippet). SBGN arrow rules are in refs/sbgn.md.

## 10. Density and whitespace
Not verified. Reactome provides four views: overview, textbook-style, SBGN, and SBGN-complement, each at a different level of detail (Reactome/EBI pathway overview, search snippet; table in PMC article, not fetched).

## 11. Three conventions most useful for a reader (from what was verified)
1. Two linked views of one pathway: a textbook-style illustration for the biology and an SBGN view for the exact reactions. A thumbnail switches between them (EBI pathway overview and diagram-panel snippets). Cost to copy in SVG: moderate. Our renderer would need a second, simpler view per pathway. Not a layout change.
2. Click or hover on any glyph to get details (components, pathways it belongs to) in a side panel, instead of putting every fact on the diagram (EBI diagram-panel-features, fetched). Cost: low to medium. This is an interactive HTML layer, not a static SVG change.
3. Small, frequent cofactors are hidden or faded at low zoom so the main chain stays readable (Paintomics snippet). Cost: low for an SVG renderer, since it is a display rule, but it needs a list of "frequent" molecules (ATP, water, NAD(P)H, Pi, CoA).

## Images saved
None. Reactome's images were not reachable, and the licence (CC-BY 4.0) would allow reuse with attribution, but no image was fetched.

## Not verified (to check next, if reattempted)
- Reactome pathway browser page content once the site is back up.
- Reactome "diagram specification" documentation (linked from Paintomics page per snippet).
- PMC5860170 full text (Reactome enhanced pathway visualization) for the four-view table and colour key.
