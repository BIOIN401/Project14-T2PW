# VIS-24 (R0) prototype verdict: arcs, regions, cyclefan

Read-only (opus). Looked at all 4 PNG sets for enterobactin, coenzyme-a, lipid-a, chlorophyll, sour-taste, ceramide, against
merged `draw/vis28-1` and pending `vis25-1`, `vis27-2`, `vis29a-3`. Read `proto.py` (639 lines) and the render.py hooks (+16/-2,
additive, sha pin unchanged). Numbers from `proto/metrics.md` (crossings / backward / overlaps / truncations / empty %).

## 1. Per idea

**arcs** (one-row spine, no compartment boxes, side molecules as small arches over the step)
- Better than base:
  - The ATP→PPi arch over R5 and the AMP curve off R6 in enterobactin are the clearest side-molecule drawing we have
    (8 crossings vs 7, 0/11 backward). In chlorophyll, Mg2 becomes a small dashed arch on R19 and R8; in base and vis29a-3
    it is a main node.
  - The main chain reads left to right in one row. Coenzyme-a: crossings 19→10, backward 5/11→0/11, empty 30%→15%.
    Chlorophyll: backward 9/20→0/20. Empty space over all 9 pathways drops from 50.8% to 33.1% on average.
- Worse than base:
  - Without compartment boxes, a pathway with many compartments becomes a wall of long vertical wires. Lipid-a has 89
    crossings (base 17), 2 node overlaps and 8 truncations, and you have to read every grey location chip to see where things are.
  - Chlorophyll: 2 overlaps, 4384 px wide at scale 1. Sour-taste: transport captions collide ("unplaced (asynaptic vesicles…"),
    2 truncations, 2 crossings where base has 0.
  - Arcs and cyclefan both show unexplained arrow stubs. On coenzyme-a an arrow runs from R2 toward pantoate, offset from
    the row. On ceramide a line leaves L-serine above R1 and does not reach it. Selfcheck passes, so this is either a side copy
    hidden under a main node or a fixed curve with wrong end points. Either way an arrow comes from nothing, which breaks
    the rule that nothing drawn may contradict the data.
- Against the current fixes: vis29a-3 already puts the coenzyme-a main chain on one left-to-right row inside the normal bands,
  so arcs' spine adds nothing new. vis27-2 draws side molecules as small dashed pills in a row under the step with straight
  stubs. That is correct but reads as clutter (enterobactin R5/R6); the arcs arch reads better.

**regions** (each compartment a rounded box sized to its own columns; transports on the shared edge)
- Better than base:
  - Sour-taste is the best of all 4 sets. The title reads "compartment not stated" instead of "unplaced (auto state)", each place
    is a compact box, and you can follow saliva → apical membrane → cell or cytosol → synapse or vesicles from top to bottom.
  - Backward arrows 24/118→4/118 in total (chlorophyll 9/20→0/20, coenzyme-a 5/11→0/11). Crossings 72 vs 70, overlaps 0/9,
    truncations 7 vs 6. It is the only prototype that does not regress on hard gates.
- Same as base: on enterobactin and lipid-a it is base with rounded corners (crossings 7=7, 18 vs 17). It also loses the bead
  membrane band: the outer membrane becomes a large empty orange box, which reads less like a membrane.
- Worse than base:
  - No wrapping. Chlorophyll is 5938 px wide (aspect 4.4, empty 67%) and unreadable at page width. vis29a-3 already fixes
    the snake with "plastid (continued)" rows that read left to right.
  - Coenzyme-a: still 19 crossings and empty 30%→57%, with a knot around R3/R10/R11 and long wires from the membrane box.
  - Text collisions the metrics do not count: "Type III cells" over "synapse" and "synaptic vesicles" (sour-taste), and the
    "also written:" line over MsbA (lipid-a).
  - Ceramide: Golgi apparatus and medial Golgi are boxes far apart (one above the ER, one below the lysosome). The
    plasma-membrane box with CERT sits above the Golgi box, a data placement made more visible.
- Against vis25-1: vis25-1 sour-taste shows three bands titled "membrane (not named)" and two titled "cell", where base had
  "apical membrane". Regions names these places better. The vis25-1 reviewer should check this.

**cyclefan** (cycles as circles, branches fan out)
- Worst numbers of the three: 180 crossings, 3/9 with overlaps (lipid-a 5), 12 truncations.
- The ring itself is legible, and both rings it found are real 2-step cycles in the data: ceramide sphingosine ⇄ S1P
  (R9 kinase, R15 phosphatase) and lipid-a R22/R29. But each ring sits 600-900 px from the chain on one very long wire,
  so the reader loses the context. Lipid-a cyclefan is unreadable (117 crossings).
- The fans add nothing over the base rows. No corpus pathway has a cycle of 3 or more steps.

## 2. Winners

**No prototype becomes a new default or auto style.** Two each have one convention worth porting into the existing styles.

**Winner A: arcs side-molecule arch → port into R3 (the side-molecule task, vis27).** Replace vis27-2's row of dashed pills.
- Spec:
  1. Keep vis27's classification. Add arcs' `KEGG_TOK`/`NAME_TOK`/`METAL` lists to `vision/currency.py`. A molecule stays main
     when its name is in the pathway name (the `_pw` check: CoA in a CoA pathway, NAD in NAD synthesis), when it is transport
     cargo, or when every substrate (or every product) of the step is a side molecule.
  2. One dashed copy per reaction and role. Pair a substrate with a product through `PAIRS` (ATP-ADP/AMP/PPi,
     NAD(P)-NAD(P)H, SAM-SAH, FAD-FADH2, GTP-GDP). Pairs share one arch, substrate left of the step and product right.
     Unpaired copies get their own quarter curve.
  3. Draw the arcs on the side of the row with no enzymes; in bands and cell the enzymes sit above, so the arcs go below.
     Port `_vertical`'s level stacking: overlapping arches move to the next level out, and the row grows by the levels used.
  4. Curves go in through the `e.fixed()` hook after the grid snap, as in the prototype. Copy pills are router obstacles.
  5. Legend row: "small dashed pill on a curve = side molecule, drawn at each step". It replaces the dashed-copy row.
- Do not port arcs' spine layout or the dropped compartment boxes; vis29a-3 already gives one-row chains inside bands.
- Risks: wrong classification hides a story molecule (the `_pw` and cargo exceptions cover the known cases; add a test per
  case). The unexplained stubs (coenzyme-a R2, ceramide R1) must be traced and fixed first. Arch levels grow the row height
  on steps with 3 or more side molecules.
- Gates before merge: selfcheck 9/9; overlaps 0/9; currency_main 0 (today 2); truncations ≤ 6; crossings no worse than vis28-1
  on every pathway, with enterobactin ≤ 4 and ent-item6 ≤ 3; no line ends in empty space (new check: every edge end point lies
  on a node or junction outline); `test_transported_currency_keeps_its_link…` and
  `test_every_style_order_and_wrap_draws_everything`; sha pin updated deliberately; PO looks at enterobactin, chlorophyll, ent-item6.

**Winner B: regions' naming and sizing ideas → port into R1 and R5, not as a new style.**
- Spec:
  1. R1: title the unplaced region "compartment not stated", never "unplaced (auto state)", in bands, cell and the chips.
  2. R1: a transport between two non-membrane places with no membrane band of their own sits on a dashed boundary line
     between the two bands, with its transporters beside it and the "a → b" caption under it (regions' gap transport,
     which works in sour-taste).
  3. R5 (#11 in the conventions note): each band is sized to its own columns, not the widest tier. This is the regions
     staircase inside bands, and it keeps the bead membrane art.
  4. The cell-type sub-label goes on its own line under the title. Regions draws it at the title's y, right-aligned,
     and it collides in narrow boxes.
- Later, not now: "regions" as an auto **candidate** once it has tier wrapping and the R2 score, to compete for small
  pathways with 4 or more places (sour-taste). Gates: aspect ≤ 3 (chlorophyll fails at 4.4); crossings ≤ the auto pick on every
  pathway; text-on-text collisions 0 (needs a new label-bbox metric in R2, since today's metrics missed every collision named
  above); selfcheck and overlaps as for A; PO eye check. Risk: it drops the bead membrane band (the part that reads instantly).

## 3. Discard
- **arcs as a style:** fails on lipid-a and chlorophyll (overlaps 2/9, 2.0× the base crossings), and its spine is already in
  vis29a-3. Keep only the arch device (Winner A).
- **cyclefan as a style:** 180 crossings, 3/9 overlaps, rings far from the chain. Park `find_cycles` (SCC detection without
  side molecules, `proto.py` 403-480) for a future ring task, triggered when a pathway with a cycle of 3 or more steps (TCA,
  urea) enters the test set. Such a ring must sit inline where it joins the chain. PO question 3 in the record: rings only for
  3+ steps, since a 2-step reversible pair reads fine as two opposite arrows.
- **regions as the default:** it does not wrap (chlorophyll 5938 px), and on enterobactin and lipid-a it adds nothing over bands.
- Keep `vis/r0-proto` as reference only and do not merge it: the hooks are harmless, but nothing uses them.

## 4. For the PO
We tried three new ways of drawing a pathway. None is good enough to replace the current drawing, but two each have one idea
we will copy into it.
1. Side molecules such as ATP drawn as a small curve over the step: compare `C:/t/vis-runs/out/R0/proto/arcs/enterobactin.png`
   with the current fix `C:/t/vis-runs/out/draw/vis27-2/png/enterobactin_auto.png`.
2. Compartments drawn as named boxes with a plain "compartment not stated" title: compare
   `C:/t/vis-runs/out/R0/proto/regions/sour-taste.png` with `C:/t/vis-runs/out/R0/proto/auto/sour-taste.png`.

Why these are not new styles:
- The curve style turns a pathway with many compartments into a tangle: `C:/t/vis-runs/out/R0/proto/arcs/lipid-a.png`.
- The box style grows far too wide on long pathways: `C:/t/vis-runs/out/R0/proto/regions/chlorophyll.png`.
- Cycles drawn as circles land far from the rest: `C:/t/vis-runs/out/R0/proto/cyclefan/ceramide-sphingolipid.png`. We drop
  this until a pathway with a real 3-step cycle comes up.

Fixes in progress cover the rest: `C:/t/vis-runs/out/draw/vis29a-3/png/coenzyme-a_auto.png` already reads left to right.
