# SBGN Process Description notation and the Newt editor (VIS-24 R0 read)

Status: Process Description (PD) glyph and arrow rules verified from https://sbgn.github.io/symbols (fetched after the 301 from sbgn.org). The PD Level 1 v2.1 specification PDF returned only raw PDF bytes, so normative section numbers are "not verified". Newt facts verified from the GitHub README and search snippets. No images saved (licence of the spec figures not stated on the site; see end).

Sources used:
- https://sbgn.github.io/symbols (fetched)
- https://sbgn.github.io/ (fetched; points to specifications and Reference Cards at /referencecards)
- https://sbgn.github.io/downloads/specifications/pd_level1_version2_1.pdf (fetched, binary; not readable)
- https://sbgn.github.io/downloads/usermanual/sbgn_PD-level1-user-public.pdf (search snippet only)
- https://github.com/iVis-at-Bilkent/newt (fetched)
- https://orbilu.uni.lu/bitstream/10993/57476/1/btaa850.pdf (fetch failed: certificate error)
- https://repository.bilkent.edu.tr/items/872b989c-d890-4fe6-a646-972e44ded2d1 (search snippet)

## 1. Main chain: direction and wrapping
Not stated in the sources read. SBGN describes glyphs, not layout. Layout rules found (sbgn.github.io/symbols): each entity pool node belongs to exactly one compartment; compartments may overlap but the overlap should not hold objects the other compartment could cover; source/sink symbols connect to one edge only.

## 2. Side molecules and cofactors
- In PD, every reactant and product is an entity pool node (simple chemical, macromolecule or complex) linked to a process node by consumption or production arcs (sbgn.github.io/symbols; search snippet from the PD Level 1 user manual).
- Identical entities in different compartments are distinct pools, so ATP in the cytosol and ATP in the mitochondrion are two nodes (sbgn.github.io/symbols).
- Whether ATP/NADH are drawn once with a fan of arcs or duplicated per use is a layout choice, not a notation rule. Not stated.
- Source and sink symbols exist for unspecified creation or disappearance of an entity (sbgn.github.io/symbols). Not used for cofactors in the sources read.

## 3. Compartments
- Compartment: "an enclosed container with thick borders that holds entity pool nodes and carries a label" (sbgn.github.io/symbols).
- The containing compartment is part of the identity of an entity pool node (sbgn.org/symbols via search snippet).
- Membrane-crossing transport glyph: not found in the page read. Not verified.

## 4. Cycles
Not covered in the sources read.

## 5. Branches
Not covered in the sources read.

## 6. Enzyme placement
- Catalysis: an arc from an entity pool node (the enzyme) to a process node, drawn with an empty circle at the process end. It "indicates a positive effect through lowered activation energy" (sbgn.github.io/symbols).
- Stimulation: arc from entity to process ending in an empty arrowhead. Inhibition: arc ending in a perpendicular bar. Both start at an entity pool node and end at a process node (sbgn.github.io/symbols).
- Complex: an octagonal box for non-covalent assemblies. Its label is optional when it is decorated with component glyphs (sbgn.github.io/symbols).
- Enzyme label text: not verified.

## 7. Labels
Not covered in the sources read beyond "Process: an unlabelled square node" and "Logic operators are labelled" (sbgn.github.io/symbols).

## 8. Colour and shape vocabulary (PD, from sbgn.github.io/symbols)
- Process: unlabelled square.
- Macromolecule: rounded rectangle (covalently linked units: proteins, nucleic acids, polysaccharides).
- Simple chemical: circle (non-polymeric compounds: atoms, monoatomic ions, salts). Search snippet notes this was changed from circle to stadium shape in PD L1 v2.0; the current page says circle. Check the version before copying.
- Complex: octagon.
- Compartment: thick-bordered container.
- Nucleic acid feature: two rounded and two right-angle corners.
- Perturbing agent: hexagon with two opposite concave faces.
- Unspecified entity: ellipse.
- Source/sink: empty-set-like symbol.
- Clone marker: fill in the lower part of an entity pool node, for repeated appearance elsewhere.
- Colour: the SBGN glyphs themselves are monochrome; colour is not part of the notation (not stated as a rule in the sources read).

## 9. Arrow conventions (sbgn.github.io/symbols)
- Consumption: plain arc from reactant to process, no specific end.
- Production: arc to product ending in a filled arrowhead.
- Reversible process: both sides connected with production arcs (no separate reversible glyph was listed).
- Catalysis: empty circle at the process end.
- Stimulation: empty arrowhead. Inhibition: perpendicular bar.
- Multi-step dashed arrows: not in PD on this page.

## 10. Density and whitespace
Not covered. Only the overlap rule above.

## 11. Three conventions most useful for a reader (from SBGN PD, verified)
1. Every reaction is one square process node with arcs in and out. Reactants on one side, products on the other, and catalysis is a separate arc with a distinct end. Reader sees "what becomes what" and "which enzyme" without reading labels. Cost to copy: low to medium, since our reactions are already junction nodes. Map our junction to the square process node.
2. Compartment is part of entity identity, so the same molecule in two compartments is two nodes. Makes transport visible as two nodes joined by an arc. Cost to copy: low; we already lay out compartments as horizontal bands.
3. Distinct glyph shapes per entity class (rounded rectangle = macromolecule, circle = simple chemical, octagon = complex). Lets a reader tell proteins from metabolites at a glance without a legend. Cost to copy: low (SVG shape per class). Note the simple-chemical shape changed between PD versions; verify before copying.

## Newt (editor)
- What it is: a web-based tool for viewing, constructing and analysing biological maps in SBGN, SBML and SIF formats. Sample application of the ChiSE library (github.com/iVis-at-Bilkent/newt, fetched; search snippet for the 2021 Bioinformatics paper, DOI 10.1093/bioinformatics/btaa850).
- SBGN languages: the README says it handles "process description (PD) and activity flow (AF) languages of SBGN" (fetched).
- Editing: the paper (search snippet) says it has diagramming capabilities to build maps from scratch or edit existing ones, and exports/imports SBML, CellDesigner and SIF.
- Licence: GNU LGPL (README, fetched).
- Reactome import: not mentioned in the README. The paper snippet only lists Reactome as one of several sources of such data. Not verified that Newt imports Reactome diagrams directly.
- Reactome's own diagram viewer is a custom viewer, not Newt (search snippet). Its source is public on GitHub.
- Layout method (manual vs auto-layout), and how the paper handles compartments: not verified (paper PDF fetch failed).
- Other SBGN editor mentioned in search: Biographer (web renderer/editor; imports BioModels, Reactome, SBML, jSBGN, SBGN-ML). Not checked further.

## Licence and images
- The SBGN site does not state a licence for its specification figures (sbgn.github.io, fetched). Per the brief, none were saved.
- Newt is LGPL (code; not an image licence).
- No images saved from this source group.

## Not verified (to check next)
- PD Level 1 v2.1 normative text (the PDF returned binary; a text-extracted copy or the Reference Cards page at https://sbgn.github.io/referencecards would settle glyph details).
- Newt paper body (orbilu PDF failed with a certificate error; the Bilkent repository record may work).
- Layout direction, wrapping, cycle and branch rules in SBGN: SBGN does not specify layout, so there is nothing to copy beyond the glyph rules.
