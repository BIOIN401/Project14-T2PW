# VIS-10: hide long enzyme-to-enzyme Binding/Unspecified interaction lines

Branch `vis/long-binding-edges` (from webserver/refactor `1b1fe69f`), worktree `C:/t/vis-pw10`. Code commit `149b4bd3`:
`src/t2pw/pwml/layout.py` and `tests/test_pwml_vis10_hide_binding.py` (new). Decision: VIS-8 option (c), orchestrator under PO delegation.

**Status: DONE** (head code `0bfddadd`, docs after it). All gates green; open questions in section 6.

## 1. Change
`_hide_long_binding(items)`, called at the end of `relayout` (also on the chooser-off and edge-count-skip paths). After the layout, so no
position or path moves. For each interaction visualization whose edges all have template 195 (Binding and Unspecified only,
`PWML_INTERACTION_EDGE_TEMPLATES`) and whose visible edge runs more than `LONG_BINDING = 600` between its end points, both edges
get `hidden=true`. Activation, Inhibition and the other types are never hidden. The interaction record and its visualization stay.

## 2. Verified
1. PathWhiz representation: the edge `hidden` flag, as PathBank uses on interaction edges. PathWhiz's own `edge.js.coffee` `simplify()` sets
   `hidden = true` for template 195. Import by our patched importer: 8 of 10 identical to the base (section 7).
2. Our renderer `render/pathbank.py` skips hidden edges already (no change needed). Enterobactin before/after renders compared: the 4 long lines are gone.
3. Showcases vs a clean replay of `1b1fe69f`: the PWML differs only by 4 lines `hidden` false -> true (enterobactin); the other 7 showcases and ent-item6 are byte-identical. 97 corpus: PENDING.
4. Tests: 2 new pass. Focused and suite2: PENDING.

## 3. Threshold
Enterobactin Binding end-to-end distances: 249, 595, 672, 1340, 1688, 2012. 600 lies in the natural gap 595 / 672 and equals PathBank's
own p90 gap (598; median 165, VIS-8 section 1). Corpus distribution: PENDING.

## 4. Numbers (showcases, visible edges, `m8.py`; hidden counts: enterobactin 4 interactions = 4 visible edges)
| | before | after |
|---|---|---|
| enterobactin interaction edges drawn | 8 | 4 |
| interaction length | 7780 | 1320 |
| crossings | 11 | 5 |
| total edge length | 15093 | 8640 |
Other 8 pathways: unchanged on every metric (only enterobactin has Binding interactions among the showcases).

## 5. Final runs (code head `0bfddadd`, tree clean, HEAD `8989a0a5`, queue, 0 survivors each)
- Focused (`logs/foc10.log`): pwml 333, render 49, final-payload writer 22, corpus tests 9 (includes the byte-pinned replay tests), all passed,
  no fixture edited, BW_EXIT=0.
- 97-corpus replay base vs head (`logs/corp10.log`, `metrics/corp10_result.json`, BW_EXIT=0): **all 97 PWMLs byte-identical** (raw line diff: 0
  differing lines, so the strict content check is 0 differences and no position, path or non-195 edge changed). 7 Binding/Unspecified interactions
  in the whole corpus, chords 160 (x4) and 203 (x3), none over 600, so 0 edges hidden; no pathway has all interactions hidden (no blank layer).
  The threshold distribution on the corpus therefore agrees: real Binding edges there are short; only enterobactin (hub enzymes along a chain) has long ones.
- PathWhiz A/B: base 10 of 10; head 10 of 10 (8 in the first run, menaquinone, sour taste and enterobactin in `logs/pw10c.log`, BW_EXIT=0, stack down),
  success flag, error set and created counts identical to the base for all 10, 0 new errors (`pathwhiz/ab_before_after*.txt`). Enterobactin
  PathWhiz screenshots `pathwhiz/enterobactin_{before,after}.png`: the long black lines are gone; reaction edges and the red Fur inhibition are unchanged.
  Ceramide before/after identical (no interaction).
- suite2 (`logs/suite10.log`): SMOKE **511 passed**; golden seams **2 / 8 / 4 / 24**; equivalence **8 / 14 / 6**; vision **370 passed, 1 skipped**; web **85**;
  BW_EXIT=0, FINAL SURVIVING COUNT 0.

## 6. Open questions (see items 1 and 2)
1. **A hidden enzyme-binding interaction leaves no visible trace in the picture** (PathBank does the same, VIS-8 section 1: it never draws
   enzyme-to-enzyme binding). The record stays in the PWML and in the interaction list. OK? Alternatives: (a) keep as is; (b) draw a short
   stub or a "binds" marker at each end (cost: a new visual element, outside this task); (c) VIS-8 option (b), one protein complex (content
   change, large).
2. Follow-up option (review F1, not changed): the layout chooser scores a candidate with the long Binding lines still counted, because hiding
   runs after the layout. Scoring after hiding would let the chooser favour layouts that were only bad because of lines that are now hidden
   (cost: a second pass over each candidate, and VIS-8's chosen shapes could change).

Scratch worktree `C:/t/vis-pw10-base` (detached at `1b1fe69f`) is still registered; remove it.

## 7. PathWhiz A/B so far (queue, project `t2pw-pwdraw`, stack taken down by hand afterwards)
Base (`1b1fe69f`) run: 10 of 10 imported (779 s). Head run timed out twice at the wrapper limit (BW_EXIT=124, 0 survivors each; the machine was
slow: one page load 14 s, a sign-in click timed out); the second attempt reached 8 of 10. For those 8 (PW000779 reference, ceramide,
chlorophyll, coenzyme A, ent-item6, enterobactin, furochromone, lipid A): success flag, error set and created-record counts identical to the
base, 0 new errors (`evidence/VIS-10/pathwhiz/ab_before_after.txt`). Menaquinone and sour taste were not imported in the head run.
Screenshots: ceramide before and after in `evidence/VIS-10/pathwhiz/` (same SVG size, 54056 bytes, as expected: ceramide has no interaction).
Enterobactin: the head PathWhiz screenshot failed (sign-in click timeout), so only the base one exists; our renderer's before/after
(`evidence/VIS-10/renders/enterobactin_{before,after}.png`) shows the 4 long lines gone; the later head PathWhiz screenshot is in section 5. Metrics: `evidence/VIS-10/metrics/`.

## 8. Dead ends and slips
- The head PathWhiz import timed out twice at the wrapper limit (BW_EXIT=124, 3600 s then 2400 s, 0 survivors each): first 3 of 10, then 8 of 10
  imported; the machine had 1-2 GB free. Each timeout left my `t2pw-pwdraw` containers running (the wrapper kills processes, not the compose
  stack); I took the stack down by hand each time.
- The corpus replay, focused tests and suite2 waited hours on the heavy lock and the 4 GB RAM gate; the chains were stopped by PID after about 3 h
  (partial report), then re-queued on the orchestrator's instruction.
- First version of the test compared a "near" pair laid out in a chain: adjacent enzymes are 675 units apart there, so it was not near. Replaced by
  a hand-built pair (review F2).
- Scratch worktree `C:/t/vis-pw10-base` (detached at `1b1fe69f`, for the base replay): `git worktree remove` was denied, still registered.

## 9. Review verdicts and merge (orchestrator, 2026-11-29)

- Independent ws-reviewer (sonnet, read-only) on `da9b9975`: **APPROVE WITH NOTES**. Template 195 is Binding and
  Unspecified only (`interaction_types.py:113-121`); both edges handled on chooser-on and chooser-off paths; second
  call is a no-op; `hidden` is a real PWML edge attribute that PathWhiz itself sets for template 195; our renderer and
  the layout metrics skip hidden edges; no biology change. Notes: F1 chooser scores before hiding (kept as a follow-up
  option, section 6), F2 weak near-pair test, F4 missing dead ends, F5 evidence incomplete.
- Fix round `0bfddadd` (tests only) and docs `afd954f1`. Re-review of the delta: **APPROVE WITH NOTES**. `src/`
  unchanged in the delta; F2, F4, F5 resolved. F6: sections 2, 3 and 7 above still carry PENDING lines and "8 of 10"
  from the partial stage; **section 5 and this section supersede them** (corpus 97/97 byte-identical, PathWhiz 10/10
  identical to base, focused and suite2 green). F7: scratch worktree `C:/t/vis-pw10-base` needs removal by the PO.
- Merged into `webserver/refactor` as `d67e6825` (`--no-ff`, branch head `afd954f1`). The base moved only by docs
  commits (LEDGER rows 71-72) since `1b1fe69f`, and `git diff afd954f1 d67e6825 -- . ':!docs'` is empty, so the merge
  tree's code equals the tested tree; no separate post-merge run (precedent: R5).
- Gates (on the branch, clean tree, BW_EXIT 0, 0 survivors): focused pwml 333, render 49, final-payload writer 22,
  corpus tests 9 (byte-pinned replays unchanged, no fixture edited); SMOKE 511, golden 2/8/4/24, equivalence 8/14/6,
  vision 370 + 1 skip, web 85; 97-corpus 97/97 byte-identical; PathWhiz A/B 10/10 identical to base.
- Open question for the PO (section 6): a hidden enzyme-binding interaction leaves no trace in the picture (it stays
  in the PWML). PathBank draws them the same way.
