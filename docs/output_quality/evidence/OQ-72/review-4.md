VERDICT: APPROVE
Reviewed: oq/OQ-72-arrowheads 6582fda8..c0d87813 (code head 0c981e68): the merge b654f61e and the answers to review 3.

No blocking finding. B1, S1 and S2 are closed. S3 is closed, with a wording left to fix.

## The two questions

**Can "stated if any copy is" claim "stated" for a step whose only quoted copy states the other direction? No.** Copies are folded only when place, substrates, products and the
drawn direction are all the same (`render.py:362`), and `direction_stated` is true only for a row that is itself drawn two-way. I put an unquoted `A <> B` beside each of these quoted
rows: `A < B`, `B <> A`, `A <> B` with `reversible: false`, and `A > B`. Each is drawn as its own step, and the unquoted one stays "not stated" in the drawing and the SBML.
Limit: the code trusts `reversible_evidence` to be a quote about reversibility. It never reads the text (older rule, OQ-70).

**Does the OQ-41 stage's word list disagree with `drawing_model._direction` in a way a real payload can show? They disagree, but no real payload shows it.**
The list at `final_payload_reactions.py:1713` lacks `<->` and `bidirectional`, and is case-sensitive. The more important reader is line 1307 (`pwml/ir.py:_direction`), which lacks the same two
words. With the stage ON, a plain copy listed before a copy with a quoted `<->` merges into a one-way step: direction and quote are lost from the drawing and the SBML. With `<>` or `Both`
the same pair keeps both. The result also depends on the row order.
No code in `src/` writes those words into a reaction. I read about 8,900 saved JSON files (kit and web outputs, and the `runs*`, `outputs` and `out` folders): the only direction a final payload holds is
`<>` (8 files, all written by the stage itself). So it does not block.

## Findings

**[should-fix, outside this diff] Give `pwml/ir.py:962` and `final_payload_reactions.py:1713` the same words as `drawing_model._direction`** before anything else may write a direction.
`final_payload_merge.py:542` uses the `ir.py` reader too, so there a `<->` row has the same direction key as a plain row. I read that one but did not run it.

**[should-fix] `sbml.py:1061`: the new note for a backward step says more than the quote.** It says "the paper states this step backward" for any `<` with a `reversible_evidence`. That quote is about
reversibility: with "this step is irreversible" or "A and B interconvert" the note is wrong (both reproduced; the new test uses the second one). No writer and no saved payload has a `<` step, so it
does not block. Say instead: "the payload gives this step backward; the quote is in t2pw:directionEvidence".

**[nit] A list as `reversible_evidence`** still gives "stated" in the drawing and `false` in the SBML. `drawing_vs_sbml` now reports it. No writer.

## Review 3, finding by finding

- **B1 closed.** My own reproduction (real stage, rows in both orders) now says "stated" in the drawing both times, and the SBML has one true and one false record. The worker's test covers five orders.
- **S1 closed.** All six spellings are two-way in both outputs, stated only beside a quote. The exporter calls the drawing's reader.
- **S2 closed.** `drawing_vs_sbml` compares the drawn claim with the SBML. It stays quiet on every agreeing case and on the two artemisinin payloads with a two-way step (only their known place
  errors remain, 59 as before), and it catches the list case above.
- **S3 closed** for the contradiction; see the wording above.

## Merge, tests, kit

- b654f61e has no hand edit (`--remerge-diff` is empty) and brings in only web, input and test files. A merge with the current oq/train-1 has no conflict. OQ-50-merged2 conflicts in the same
  four files as before; the watch list in review 3 still holds, and `_drawing_steps` / `_sbml_steps` must also keep `dir`, `dq` and `stated`.
- Read, not rerun: `OQ-72-m4` 1178 passed, 1 skipped, `BW_EXIT=0`, 0 survivors. Kit `oq-72m4` is on 0c981e68; `checks.json` equals `TR2-kit` on all four pathways, and the bands drawing and the SBML
  are byte-identical to `oq-72m3`.

## Not checked

- No SMOKE, golden or equivalence run exists on this head; the train run must cover it.
- No new pictures: the arrows did not change since review 3, only the claim text, which I read from the SVG.
- `rag_admission_report.json` holds bare `reversible` values (true in 786 places); I did not follow them into a payload.

Rule slip (mine): a first, too wide file scan ran into its 15-minute limit and gave nothing; no process of it is left. Scripts and outputs: `C:/t/vis-runs/scratch/oq/OQ-72/rv4/` (`words.py`, `scan2.py`, `consol2.py`, `dvs.py`).
