VERDICT: CHANGES
Reviewed: oq/F2-source-count 8e13e27a..5676497c, round 5. Own changes: f4abeba4 (counter), 594806c3 (render pill); 163d798f merges oq/train-1.

Both blocking findings of review 4 and all its should-fix items are closed, and every number reproduces. One point blocks, because of the new ruling: the code accepts a merged copy's quote that names only the
enzyme. Review 4 asked for exactly this code; the ruling came after it, so this is not a fault of the implementer.

  [blocking] source_count.py `count_pathway`, reaction branch: `quotes += [("merged copy", q, None) ...]`. `None` means the quote need not name anything. Ruling: it must also name a main participant.
  Real case, the only one in the saved runs: oqkit-oq41-r4on, biotin `KAPA to DAPA (BioA)`, sourced (tier 1) only by "BioA (DAPA aminotransferase)". Under the ruling it is unsourced: 33, not 32.
  A plain "names a participant" test does NOT fix it: DAPA is a recorded synonym of the product, and it stands inside the enzyme's own description. I ran `_mentions` on it: it passes.
  Fix: give the copy's quote the names of the main inputs, outputs or cargo (with the row's synonyms, currency molecules left out), and do not count a name that is directly followed by an enzyme word
  (-ase, synthase, transporter): "DAPA aminotransferase", "KAPA synthase". Test with this exact quote and synonym; "BioA converts KAPA to DAPA" must still pass.

  [ruling needed] the same weak quotes count when they are the step's OWN quote (`names=None` there too, since round 1). If the rule holds only for copies, the same quote sources `BioA reaction` with OQ-41 off and
  not with it on. On the four studies 7 steps rest only on such a quote: artemisinin `CYP71AV1 reaction`; biotin `BioF reaction`, `BioA reaction`; urea_cycle one `CPS1` ("catalyzes the entry step of the urea
  cycle"), one `OTC`, one `ASS1`, one `ASL reaction`. With the rule for all steps the total is 44 of 205, not 37 (consolidation on: 37 of 189).
  Cost: true quotes with an unrecorded abbreviation fail too, for example artemisinin "AOH can further be oxidized to AO by ... (ADH1)", and more in lipid-a and chlorophyll. I advise the rule for all steps, with the
  steps it removes reported as "quote names only the enzyme", so that F7 can find a better sentence.

  [nit] `drawn_name` tries the cuts at " (" before it strips the " - known place: " note: "Kdo-lipid A (LpxL product) - known place: inner membrane" goes to the row `Kdo-lipid A` (hand-made drawing). No saved run has
  it, and the OQ-50 merge branch writes the note on its own line. Try `n["name"]` before the cuts.
  [nit] `baseline_oq-wA2.*` still holds 36. Regenerate it, or say in the RESULT that `r5-TR1-kit` replaces it.

Judged and sound:
  - 37 of 205 is right. I compared the round 4 code and this head element by element: on TR1-kit, TR2-kit (newest train kit) and oq-wA2 the only change is artemisinin `cell`, whose one quote is about a cell line.
  - Merged quotes: oqkit-oq41-r4on 32 -> 32, KAPA to DAPA out, `cell` in; nothing else changes verdict. The F1 gate applies to them.
  - Link quotes: the 8 regulators and targets of review 4 are now sourced, each by a verified quote that names it; no other element gained a source.
  - Known place: oq50-head13 232 / 41 -> 218 / 28, oq50-head9j 466 / 114 -> 448 / 88; only the false second molecules go, and their marks now land on the real one. A3 verdicts do not change on any run.
  - Links without a verified quote: 3 of 10 (study), 7 of 26 (r4-four), 6 of 20, 16 of 55. Outside the A2 total, shown in JSON and markdown.
  - Pill mark: on review 4's payload the transporter's node and pill are both marked in all four styles. It is the only other place where render.py builds a molecule node.
  - Merge: clean with oq/train-1 and oq/OQ-50-merged2 (git merge-tree). Fatal lint clean.

How checked: C:/t/vis-runs/scratch/oq/F2/rv5/ (rv5.py, pill.py), count runs through bounded_run, 0 survivors. Tests: I read the log F2-r5 (red 8 failed, green 73 passed, 0 survivors) and did not repeat them.
Not checked: f7-hand-check.md (belongs to F7); no kit with consolidation on exists at the present OQ-41 code.
