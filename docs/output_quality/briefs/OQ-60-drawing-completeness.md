# OQ-60 (Sonnet, high effort): the drawing shows everything the model holds

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Finding F11 and decision D-OQ1 in
`docs/output_quality/PLAN.md`. Read the RESULT docs of OQ-20, OQ-40, OQ-41, OQ-42 and OQ-50 in
`docs/output_quality/results/`: they define the fields you draw.
Worktree `C:/t/oq/OQ-60`, branch `oq/OQ-60-drawing-completeness`, cut after OQ-41 and OQ-50 are merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-60/`.

## Why

After the earlier tasks, the payload knows a reaction's full equation, its coefficients, which molecules a database
added, which transports were inferred, which enzymes are alternatives, and where a place is only a default. The
renderer reads none of that yet. A scout confirmed that stoichiometry, EC numbers and gene names are never read by
`drawing_model.py` or `render.py`.

The product owner wants a diagram that is rich, complete, correct and easy to follow. Every item below must make the
picture more complete without making it harder to read. Look at the PNG after each one.

## Required behaviour

1. **Coefficients.** A participant whose coefficient is not 1 shows it ("2 ATP"). The number comes from the
   reaction's `completion` (database) or `stated_stoichiometry` (paper).
2. **Database-added molecules look different from paper-stated ones.** One consistent mark (a class in
   `diagram.css` and one legend line: "added from Rhea, not stated in the paper"). Hover text names the accession.
   This is decision D-OQ1: a reader must be able to tell the two apart at a glance.
3. **A reversible step has its own arrow**, different from a step that runs backward. Verified today:
   `rev = "<" in direction` in `render.py` makes the two look the same. Reversible is drawn only when the payload
   says the paper stated it.
4. **Enzymes.**
   - The label is the entity's display name from OQ-50 (the paper's name or gene symbol). The database name and the
     EC number are in the hover text.
   - A single protein is drawn as a protein, not as a complex hexagon. The legend says "enzyme" and "complex"
     separately, and shows "complex" only when the picture has one.
   - Alternative enzymes of one step (OQ-41 marks them) are drawn so they read as "either", not "both".
   - A step flagged `enzyme_mismatch` does not draw the mismatched enzyme as a catalyst.
5. **Transports.** A transporter is drawn on its transport step. An inferred transport (OQ-42) is drawn dashed,
   with a legend line "inferred: no transport stated in the paper".
6. **Honest gaps.** A step with `completion.source == "none"` carries a small "not completed" mark, explained in the
   legend. A box whose place is a default or not stated says so in its caption.
7. **Mentioned, not placed.** Under the legend, one line listing `mentioned_not_placed` names ("named in the paper,
   no step assigned: ..."). Not drawn as nodes.
8. **Badges that expose pipeline debris go.** After OQ-41 there should be no "x2 in data" or "same as T2" badge on
   the four study pathways. If one remains, it is a consolidation miss: report it to the orchestrator, do not hide it.
9. `selfcheck.py` checks every item above, and `generate.py` runs selfcheck whenever it produces a drawing and puts
   the result in the SVG metadata. Today selfcheck runs only in tests.

## Keep true

- The SBML layout takes its geometry from the drawing. After your change every SBML species and reaction still has
  a glyph on the four study pathways.
- The nine showcase pathways: no drawing worse on crossings, backward arrows, overlaps, truncated labels or
  selfcheck. Their payloads have no `completion`, so most should be byte-identical apart from the enzyme shape and
  legend. Report which changed and why.
- Side molecules stay off the main row (the existing currency stubs). Database-added cofactors are side molecules
  and use the same stubs, with the new mark.

## Check

- `tests/test_oq_60_*.py`: one test per numbered item on small hand-made payloads.
- Quick renders of the four study pathways, every style, from the replayed payloads in
  `C:/t/vis-runs/out/oq/<latest label>/<slug>/final_payload.json`. Read the PNGs. Put before and after pairs in
  your evidence folder.
- The kit's payload-vs-drawing check: zero difference on all four.

## Boundary

`src/t2pw/vision/diagram/render.py`, `src/t2pw/vision/diagram/diagram.css`, `src/t2pw/vision/diagram/selfcheck.py`,
`src/t2pw/vision/diagram/__init__.py`, `src/t2pw/vision/drawing_model.py` (carrying the new fields through only),
`src/t2pw/vision/generate.py` (the selfcheck call only), `tests/test_oq_60_*.py`.
Task OQ-70 works on the SBML exporter at the same time. Do not touch `clean_model/`.

## Not yours

Ring layout for cycles (OQ-61). Anything in the payload: if a field you need is missing or wrong, report it.

## Added 2026-12-09 (product owner approved; binding like the rest of this brief)

- Entities in `mentioned_not_placed` are shown with the wording "named by the paper, not assigned to a step"; when
  an entry carries the role "transporter" the list says "implicated transporters". They are never drawn on a
  transport or reaction the paper does not attach them to. See the 2026-12-09 additions in the OQ-20 and OQ-50
  briefs and the live irinotecan run named there.
- A step or molecule whose place has the basis `pathway` or `not_stated` (OQ-50, addition A) is marked so a reader
  can tell it from a place the paper states.

## Addition of 2026-12-10 (from OQ-20 review 2)

- OQ-20 puts back actors (enzymes, transporters) that a format rule had dropped, each with its Stage-1 provenance
  (for example biotin BioX on the BioW step, `provenance: "inferred"`). The drawing model and the renderer carry no
  actor-level provenance today, so an inferred actor is drawn exactly like a stated one. Required: an actor whose
  provenance is not `paper` is drawn so a reader can tell it apart (same mark family as database-added molecules), and
  the drawing model passes the actor's provenance through. Test on biotin BioX.
- From the wave A gate review (`C:/t/vis-runs/status/waveA-gate-verdict.md`): the layout is ranked on the first view
  only, and selfcheck and the redraw kit measure only that view. The second view (behind the Show/Hide toggle) is never
  checked. Enterobactin, bands style: the regulation-hidden view has 3 node overlaps (ATP, PPi, AMP 2 px into
  2,3-DHB acid and DHB-AMP). Required: selfcheck covers both views, and the layout choice does not leave overlaps in
  either. Test on enterobactin.
