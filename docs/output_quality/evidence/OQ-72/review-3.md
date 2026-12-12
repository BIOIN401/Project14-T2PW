VERDICT: CHANGES
Reviewed: oq/OQ-72-arrowheads 8c4270a2..be27213c (code head 6582fda8): merges e4a78e8d and 5666ce10, commits 6d9acd7a and 6582fda8.

One blocking finding, with a one-line fix. Both merges, the arrowheads, the SBML direction and the edited test are sound.

## Findings (most severe first)

**B1 [blocking] `src/t2pw/vision/diagram/render.py:442` (and the copy branch, lines 365-388): a step drawn once for two copies takes "stated" from the first copy only.**
The renderer draws identical steps once (same place, participants and direction). `J.dq` is set from the first copy; the branch that folds in a later copy never
updates it. If the first copy has no quote and the second has one, the legend and the tooltip say "both ways, not stated by the paper", although the paper
states it. The SBML of the same payload says `directionStated=true`, label `paper`, with the quote, on the second copy. That is a false claim about the paper, and
the two outputs disagree.
Reproduced through the real OQ-41 stage (`T2PW_CONSOLIDATION=1`, `rv3/consol2.py`, made-up payload), three copies of A -> B:
(a) enzyme E1, no direction; (b) E1 with a bare `reversible: true` (a RAG row can look like this); (c) no enzyme, `reversible: true` with its quote.
The stage merges a and b into one `<>` step without a quote. It keeps c apart, because its bucket separates steps with and without an enzyme.
Result: one drawn junction R1 (`rxn_1 rxn_2`), tooltip and legend "not stated"; SBML r_2 `directionStated=true`, quote "A is reversibly converted to B".
With c first in the list, the drawing says "stated": the text depends on the order of the rows.
How likely: it needs the consolidation stage ON (off by default). No current writer gives an unquoted `<>` with the stage off, and no saved payload has the case.
Fix: in the copy branch, `J0.dq = J0.dq and r.get("direction_stated") is False` (one quoted copy makes the drawn step stated, the same rule as `merge_notes`).
Add a test with the two copies in both orders. The SBML needs no change: each record keeps its own label.

**S1 [should-fix] `src/t2pw/vision/drawing_model.py:68-70` (`_direction`): `<->` and `bidirectional` with a quote are now one-way in the SBML too.**
On train-1 the SBML of such a step said `reversible="true"`, `directionStated=true`, with the quote. On this branch it says `false`, `false`, "the paper did not
state a direction", and the quote is gone, because the SBML now follows the drawing and `_direction` does not know these two spellings (`sbml.py:889` does).
The outputs agree with each other, and I found no writer of these spellings in `src/`, so it does not block. Fix: add both spellings to `_direction`.

**S2 [should-fix] `output_checks.py`, `drawing_vs_sbml`: "stated" is not compared.** It compares the direction, the flag and the heads, not the model's `direction_stated` or the
drawn `data-dq` with `t2pw:directionStated`. It reports 0 errors on B1, and so does the self-check. Compare per drawn step: stated if any of its SBML reactions is.

**S3 [should-fix] `sbml.py:1060-1067`: a backward step with a quote contradicts itself.** `direction "<"` plus `reversible_evidence` gives `t2pw:direction label="paper"` beside
the note "the paper did not state a direction". No writer produces it today.

**Nits.** (a) `reversible_evidence` as a list: the drawing says stated, the SBML not stated (known from review 2; no writer). `direction_stated` could ask for a string.
(b) The comment at `sbml.py:1036` ("a Reaction extra, so it was never read here") is out of date since OQ-43. (c) An unquoted `reversible: true` is still dropped without a
report row (review 2, should-fix, still open).

## 1. The merges

- `git show --remerge-diff` on both: the only hand edits are in the conflict hunks (e4a78e8d: two in `output_checks.py`, one test pin; 5666ce10: one in `output_checks.py`).
- For `output_checks.py`, `render.py`, `drawing_model.py` and `export/sbml.py` I also looked for every line each parent added since the merge base. None is missing, except two lines in 5666ce10:
  this branch's own version of the `target_step` list fix. The train-1 version kept there does the same and more (`pkeys` = `_name_variants` plus aka; `_as_list`).

## 2. Drawing against SBML, case by case (`rv3/probe.py`, `rv3/dvs.py`; four styles, self-check empty everywhere)

| case | drawn | drawing says | SBML reversible / directionStated |
|---|---|---|---|
| `<>` or `reversible: true`, quoted | two-way | stated | true / true, quote written |
| `<>` or `both`, no quote or a blank quote | two-way | not stated | true / false, with a note |
| bare `reversible: true` | forward | nothing | false / false |
| `reversible: false` with `<>`, no quote | forward | nothing | false / false |
| the same, quoted | forward | nothing | false / true, quote written |
| `<` | backward | backward line, no claim | false / false, `t2pw:direction="<"` |
| plain, `>` | forward | nothing | false / false |
| merged by OQ-41, a copy has a quote | two-way | stated | true / true |
| merged by OQ-41, bare flag only | two-way | not stated | true / false |
| merged by OQ-41 plus a copy left apart | two-way | **depends on the order (B1)** | true / one true, one false |
| transport (also with direction fields) | one-way | nothing | false / false |

The heads in the SBML Render section match in every case. `drawing_vs_sbml` has no direction error.

## 3. Pictures

I looked at the **unquoted two-way step the worker did not open**: the saved artemisinin payload `oq41-kit-on` (step 1 `<>`, no quote) in auto, bands, cell and spine. R1 has a
head at artemisinic acid and one at dihydroartemisinic acid, both pointing at the molecule; the legend says "both ways, not stated by the paper" and nothing says "stated".
I also looked at a small chain with an unquoted `<>` and a `<` step (cell, spine), and at a 15-step chain with every case (bands). Every two-way step has two heads; every backward step has
one, at the substrate. No saved payload has a backward step, so that part rests on made-up chains.

## 4. The edited assertion

`tests/test_oq_43_reaction_keys.py`: only `test_direction_both_ways_without_a_quote_is_not_stated` changed. `reversible` is now `true` for the two rows drawn two-way and still `false` for
`irrev both no quote`; `directionStated` is still `false` for all three. This is exactly the ruled change. The file was identical to train-1 before it.

## 5. Merge preview

**oq/train-1 (793e0e3c; integration is the same commit):** no conflict. Train-1 added only web, input and docs files, so nothing meets this diff in meaning.

**oq/OQ-50-merged2 (0bce688d):** conflicts in `sbml.py` (2 hunks), `output_checks.py` (1), `drawing_model.py` (1) and `test_vision_diagram.py` (the pin). I resolved the three source files in a scratch
copy and ran the same probes: directions, claims and heads are the same as here, 0 `drawing_vs_sbml` errors. What that merge must watch:
1. `drawing_model.py`, the reaction row: take **both** direction lines of this branch, with OQ-50's `skey(sp), **tag(sp)` and `E.resolve`. The OQ-50 side draws a bare `reversible: true` two-way and has no
   `direction_stated`. Without that key the renderer falls back to "stated by the paper", which is a false claim.
2. `sbml.py`, the reaction annotation: keep the `if rev and not rev_stated / elif not rev_stated` notes **and** OQ-50's `placeBasis` with `sp.basis`. Do not bring back the old
   `_place_basis` line lower down (the automatic merge removes it), or the element is written twice.
3. `sbml.py`, module level: keep `DIRECTION_DRAWN` / `DIRECTION_TEXT` and `_plain`.
4. `output_checks.py`, `sbml_facts`: the returned dict needs both `heads` and `aliases`.
5. `test_vision_diagram.py`: neither pin is right; take a new one from the merged code and show that only the `arrs` marker differs from OQ-50's drawing.
6. The B1 fix sits in the copy branch of `render.py`, next to lines OQ-50 also touches: check that it survives.

## Tests and kit (read, not rerun)

- `OQ-72-m3.log`: 1164 passed, 1 skipped, `BW_EXIT=0`, 0 survivors; the pin file names this tree.
- Kit `oq-72m3` (6582fda8) against `TR1-kit` (e7be47e9): `checks.json` and payloads are byte-identical on all four pathways. The SVGs differ only in the `arrs` marker, the SBML only in the Rhea ids
  and one sentence of the notes.

## Not checked

- No suite on this head: the last SMOKE, golden and equivalence run is `OQ-72-s3`, before both merges. The train run must cover it.
- The SBML was not opened in a Render viewer again (review 2 did); the heads were read from the file.
- My OQ-50 resolution was probed, not tested with the OQ-50 test files.

Scripts and outputs: `C:/t/vis-runs/scratch/oq/OQ-72/rv3/` (`probe.py`, `dvs.py`, `consol.py`, `consol2.py`, `kitdiff.py`, `res50.py`; pictures in `png/`, `png2/`).
