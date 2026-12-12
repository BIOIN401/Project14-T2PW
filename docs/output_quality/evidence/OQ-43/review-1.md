VERDICT: APPROVE

Reviewed: `oq/OQ-43-reaction-keys` d2d7d4cc..701cc389 (code 903ffad7). Fresh read-only review, 2026-12-11.

The diff is correct and has no blocking finding. Two merge-order problems (S1, S2) lie outside it. S1 undoes this fix when the
approved OQ-70 branch merges, so it has to be handled at that merge.

## Findings (most severe first)

**S1 [should-fix, at the OQ-70 merge; not a defect of this diff] `src/t2pw/clean_model/model.py:385-387`: OQ-70 conflicts with this
line and, once merged, turns the fix off for the row it was written for.**
- `git merge-tree` of `oq/OQ-70-sbml` (2f2bdc6a) with 701cc389 gives a content conflict in `model.py`. OQ-70 also adds `reversible`
  to `Reaction.KEYS`, but not `direction`.
- OQ-70's `Reaction.from_raw` relabels `reversible` as `paper` only when the row has `reversible_evidence`, otherwise `inferred`.
  The OQ-41 consolidated row carries its quote under `reversible_basis` (OQ-41 `final_payload_reactions.py:1662`).
- Failure scenario, run on OQ-41 kit2-on artemisinin, "AaDHAADH(P26L)-catalyzed conversion of AA to DHAA":

  | tree | `reversible` label | SBML `reversible` | stated |
  |---|---|---|---|
  | OQ-43 head | paper | true | true |
  | OQ-70 tree as it is | inferred | false | false |
  | OQ-70 tree with both OQ-43 keys added (the union resolution) | inferred (`direction` is paper, but `<>` is not recognised, see S2) | false | false |

  The drawing shows the step two-way in each case, so the disagreement OQ-43 removes comes back. `test_oq_43` tests 1, 2 and 3
  should fail there too, because their rows have no `reversible_evidence` (by reading, not run).
- Smallest remedy, checked: with `reversible_evidence` holding the same quote, the OQ-70 tree writes `true`. So OQ-41 should write
  `reversible_evidence` when its proof is a quote or a paper sentence, and carry over the copy's own `reversible_evidence` when the
  proof is "the step's own direction field". The OQ-43 test rows then need that key as well. The second merger must re-run the
  artemisinin check; resolving the text conflict alone is not enough.

**S2 [should-fix, follow-up, outside the boundary] `src/t2pw/clean_model/export/sbml.py:694`: `"<>"` is not in the reversible set.
The RESULT's observation is real.**
- A paper-labelled row with only `direction: "<>"` (or `"<=>"`) gives SBML `false`, not stated, while `drawing_model._direction`
  draws `<>` (run). `"both"` works.
- It does not affect what OQ-41 writes today: both of its writers (`:1518`, `:1661`) set `reversible: True` with `"<>"`, and
  `reversible` is read first. It does matter after S1, where `reversible` stops being `paper`.
- Adding `"<>"` and `"<=>"` is right, but it must not be the fix for S1: it would bypass OQ-70's "no quote, not stated" rule.

**S3 [should-fix, merge order] A paper row with `reversible: true` and no `direction` now gives SBML `true` while the drawing is
one-way** (`drawing_model.py:316` reads only `direction`; run). On base both said one-way.
- No saved payload has such a row today. OQ-30 is the branch that will write them, and OQ-60 makes the drawing read `reversible`.
  OQ-30 should not reach a delivered output before OQ-60.

**N1 [nit] `model.py:109`: the label belongs to the row, not to the value.** Anything a later stage writes into these keys on a
`paper_stated` row counts as stated by the paper. I found no such writer on this base. Two to watch:
- OQ-41 `merge_group` records `origin="paper_stated"` on every merged row, whatever its copies were. Two `rag_literature` copies whose
  quote says "reversible" would be exported as stated by this paper (by reading, not run).
- `direction: ">"` on a paper row now counts as "stated, irreversible" (run). Only the PWML IR writes `">"` by default, and the IR does
  not feed the clean model.

**N2 [nit] `docs/output_quality/results/OQ-43.md`:** it does not mention the OQ-70 overlap, although the brief warns that OQ-70 edits
`clean_model`. Its other claims match what I measured.

## Answers to the six questions

1. **Effect on real data: sound.** I exported base and head myself for the 4 pathways, kit2-on and kit2-off, two ways: the direct
   clean-model export and the served path (`vision.generate`, with run directory and layout).
   - SBML: 7 of 8 files are byte-identical. Only kit2-on artemisinin differs, in 5 hunks that all belong to this one step (attribute,
     `directionStated`, the removed note, two counts). My base files equal the kit's own `served.sbml` in all 8 cases.
   - KGML: the same single step becomes `type="reversible"` and loses its placeholder comment. Served SVG and PWML are identical.
   - The drawing shows exactly that step two-way, so the two now agree. The quote "bidirectional conversion between AA and DHAA" is in
     the paper text.
2. **Labels: sound on this base.** Both keys get `entity_label(row)`; `_stated` accepts only `paper`. Run results:
   - `provenance: extracted` or a `paper_stated` lineage: stated, for `true` and for an explicit `false`.
   - `rag_literature`, `database_grounded`, or an evidence quote alone: not stated.
   - `None` or the string `"true"`: not stated. `false` with `"<>"`: `false`, stated.
   - Scan of 1474 saved JSON files with a `processes` block: the keys occur on clean payload rows only twice, both this OQ-41 step. The
     other 1384 hits are PWML IR rows. No defaulted value becomes a stated one. RAG synthesis (`_reaction_row`) does not write the key.
   - Paper-stated but still not counted: `"<>"` or `"<=>"` alone (S2).
3. **Readers: sound.** Nothing in `src/` reads the two keys from `extras`; fill reads only `ec_number` and `rhea_id` there. The fields
   are read only by `sbml.py::_direction`, which KGML also calls. `to_payload(build(p)) == p` holds for all 8 payloads. Key order
   changes; I found no test or output that depends on it.
4. **Tests: they test the change.** The base log shows 3 failed, 2 passed, on a tree whose `src` equals d2d7d4cc. In-memory mutations:
   dropping `reversible` fails 3 tests, dropping `direction` fails 1, dropping both fails 3, labelling both as META fails 3.
5. **Boundary: sound.** One line in `model.py`, the new test, and docs. No existing test, golden-seam file, cache, secret or
   quarantine report is in the diff.
6. **`<>` versus `<->`:** real, see S2.

Logs, counts read by me: base 3 failed / 2 passed; f1 99 passed, 1 skipped; s1 on 903ffad7 with clean status: SMOKE 511, golden
2 / 8 / 4 / 24, equivalence 8 / 14 / 6, vision 456 passed and 1 skipped, web 85. 701cc389 adds only docs.

## Not checked

- I ran no pytest suite. `test_vis31_stated_counts.py`, `test_vis41_dup_state_names.py`, `test_oq_40_rhea_anchoring.py` and the
  `test_clean_model_fill_*` files use the clean model but are in neither f1 nor the suite. No inline row in them carries either key,
  so I expect no effect.
- No live pipeline run, and no run of OQ-30, OQ-41, OQ-60 and OQ-70 merged together.
- My mutation run left one ignored `.pyc` file in the worktree's `tests/__pycache__`; `git status` was clean before I wrote this file.

Scripts and outputs: `C:/t/vis-runs/scratch/oq/OQ-43/review/` (`cmp.py`, `serve.py`, `edge.py`, `scan.py`, `o70fix.py`).
