# MetaCyc / BioCyc pathway diagrams: drawing conventions (VIS-24 R0 read)

Read-only research for the T2PW renderer. Copyrighted: notes and links only, no images saved.
Confidence: primary = biocyc.org / plantcyc.org documentation; search snippet = not opened on the page.
Anything not stated is marked "not verified".

Pages read:
- http://biocyc.org/meta/MetaCycUserGuide.shtml (redirected from metacyc.org; primary, little on drawing)
- https://biocyc.org/PGDBConceptsGuide.shtml?orgid=ECOLI (redirected from ecocyc.org; primary)
- https://plantcyc.org/pgdb-concepts (primary, PMN family; evidence icons, atom mapping)
- Search snippet only (page not opened): https://plantcyc.org/node/243 and https://www.pathbank.org/legend.

## 1. Main chain: direction and wrapping
- Not verified on the pages read.

## 2. Side molecules / cofactors
- Not verified. The PGDB guide does not name cofactors. It says small ubiquitous moieties "were considered
  auxiliary", so they were traditionally not depicted; protons may differ from the EC original.

## 3. Compartments
- Data model, not drawing: the PGDB guide (section 4.4) says reactions with all substrates in one compartment default to
  CCO-CYTOSOL. Non-default locations are stored in RXN-LOCATIONS. T reactions span membranes and annotate
  substrate locations. Visual display of compartments: not verified.

## 4. Cycles
- Not verified.

## 5. Branches
- Not verified.

## 6. Enzyme placement and complexes
- Not verified on the pages read. The MetaCyc guide says pathway diagrams "include chemical names and enzyme names"
  and that the user can toggle structures and enzyme names on or off.
- Search snippet (not opened): enzymes shown in yellow, genes in purple, compounds in red, reactions as blue lines.
  This is the PMN family convention; not confirmed on a primary page.

## 7. Labels
- Primary: diagrams show chemical names and enzyme names at all detail levels; detail toggle.
- Font size and truncation: not verified.

## 8. Colour and shape vocabulary
- Search snippet (not opened): compounds red, enzymes yellow, genes purple, reactions blue, related-pathway arrows green.
  Not confirmed on a primary page.
- Omics overlay: metabolite nodes can be coloured from metabolomics, reaction lines from expression, proteomics or flux (snippet).

## 9. Arrow conventions
- Primary: reactions are stored as reactants to products, with stored direction having no physiological implication
  (PGDB guide section 4.2). Labels such as REVERSIBLE and IRREVERSIBLE-LEFT-TO-RIGHT exist; arrow styling is not stated.
- Primary: MetaCyc diagrams "can depict regulatory influences on the pathway". Symbols: not verified.
- Snippet: substrates on the left, products on the right of the reaction.

## 10. Density; crossings
- Not verified.

## 11. Conventions to copy (top 3, as far as the sources support)
1. Evidence marking by icon: a flask means experimental support and a computer icon means computational prediction,
   shown in a corner of the pathway. Copy cost: low. Useful for T2PW reliability cues (primary, PGDB guide 7.1).
2. Enzyme names always visible, with a toggle to hide structures or names. Copy cost: low; this is a label
   layer on top of the current drawing.
3. Related-pathway arrows that link to neighbouring pathways. Copy cost: low to moderate; needs a link target.
Colour-coding of enzymes, genes and compounds would be the most useful convention, but the source is unconfirmed,
so verify on a live diagram before copying.

## Images saved
None. MetaCyc and BioCyc diagrams are copyrighted; no saved images.
