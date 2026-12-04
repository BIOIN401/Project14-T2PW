# KEGG pathway maps: drawing conventions (VIS-24 R0 read)

Read-only research for the T2PW renderer. Copyrighted: notes and links only, no images saved.
Confidence: primary = kegg.jp / genome.jp help pages; secondary = third-party article. Anything not stated is marked "not verified".

Pages read:
- https://www.kegg.jp/kegg/pathway.html (index; describes map types only)
- https://www.kegg.jp/kegg/document/help_pathway.html (Map viewer help; primary)
- https://www.genome.jp/kegg/document/help_pathway.html (same help, mirror; primary)
- https://www.kegg.jp/pathway/map00020 (TCA reference map page; text only, map image not readable)
- https://scienceinsights.org/how-to-read-a-kegg-pathway-chart-shapes-and-colors/ (secondary)
- https://www.kegg.jp/kegg/docs/keggmap.html returned HTTP 404 (not read).

## 1. Main chain: direction and wrapping
- Not verified. The help pages do not describe layout direction or how long chains wrap.

## 2. Side molecules / cofactors
- Not verified on primary pages. The help page says nothing about ATP, NAD, CoA, H2O or Pi.
- The TCA page mentions NADH and CO2 only in prose, not as drawn elements.

## 3. Compartments and membranes
- Not verified. The help pages do not mention compartments. Some KEGG maps show membrane or cell
  regions, but no convention is stated in the pages read.

## 4. Cycles
- Not verified. The TCA page text gives no drawing shape. The circle reading is not confirmed by the pages read.

## 5. Branches
- Not verified.

## 6. Enzyme placement and labels
- Primary (help page): regular maps use boxes. Global (01100 and 01200 series) and overview maps use
  lines or arrows as the main objects, "rather than boxes in regular metabolic pathway maps".
- Primary: white boxes link to KO, ENZYME and REACTION entries. Blue boxes are KO, EC or Reaction variants
  of the reference map. Green boxes are organism-specific: gene present in the genome, so green also signals pathway completeness.
- Secondary: boxes carry an EC number, a gene name or a KO identifier. Labels appear beside or inside the box.

## 7. Labels
- Not verified for font size and truncation. Primary help says only that KO and EC IDs are searchable
  through the side panel.

## 8. Colour and shape vocabulary
- Secondary: compounds are small circles labelled with C numbers. Gene products (enzymes) are rectangles.
  Map-link portals are rounded rectangles. Custom overlays use red and blue gradients for up- and down-regulation.
- Primary help: symbol notation is shown only as an image (symbols.png); its shapes were not readable,
  so the shapes in the secondary source are unverified against KEGG.
- Primary: global maps use 11 functional colour categories (09101 to 09111); colour codes are on the KEGG Color Codes page (not read).

## 9. Arrow conventions
- Secondary: solid arrow with a standard head is a direct interaction. Dashed line is an indirect effect with intermediate steps hidden.
  Flat-bar end is inhibition, and standard head is activation (both for signalling maps). "+p" and "+u" mark phosphorylation and ubiquitination.
- Not verified: reversible-reaction arrow style in metabolic maps.

## 10. Density and whitespace; crossings
- Not verified.

## 11. Enzyme and compound conventions to copy (top 3, as far as the sources support)
1. Enzymes as labelled boxes on the arrow, with the EC number or gene name inside, and a colour that encodes
   the presence in the organism (primary: green = present, white = reference only). Copy cost: low.
   In an SVG renderer this is a labelled rect on the arrow.
2. Global view that uses plain arrows and no boxes for overview-level linking. Copy cost: moderate.
   Maps to the T2PW junction-node model with fewer labels.
3. Map links as rounded rectangles that point to related pathways. Copy cost: low, if T2PW needs cross-pathway portals.
Also worth noting: the KEGG side-compound drawing convention (cofactors) is the open question here, and the primary pages
do not settle it. Look at a concrete map image in a browser to decide; no image was saved.

## Images saved
None. KEGG maps are copyrighted; no saved images.
