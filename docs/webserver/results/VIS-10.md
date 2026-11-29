# VIS-10: hide long enzyme-to-enzyme Binding/Unspecified interaction lines (PARTIAL)

Branch `vis/long-binding-edges` (from webserver/refactor `1b1fe69f`), worktree `C:/t/vis-pw10`. Code commit `149b4bd3`:
`src/t2pw/pwml/layout.py` and `tests/test_pwml_vis10_hide_binding.py` (new). Decision: VIS-8 option (c), orchestrator under PO delegation.

**Status: PARTIAL.** Code and showcase measurements done. The heavy-lock jobs (corpus replay, focused tests, suite2, PathWhiz A/B)
are queued but had not started (free RAM 1 GB under the 4 GB floor; another session's research-platform backend container running).
This record is completed when they run.

## 1. Change
`_hide_long_binding(items)`, called at the end of `relayout` (also on the chooser-off and edge-count-skip paths). After the layout, so no
position or path moves. For each interaction visualization whose edges all have template 195 (Binding and Unspecified only,
`PWML_INTERACTION_EDGE_TEMPLATES`) and whose visible edge runs more than `LONG_BINDING = 600` between its end points, both edges
get `hidden=true`. Activation, Inhibition and the other types are never hidden. The interaction record and its visualization stay.

## 2. Verified
1. PathWhiz representation: the edge `hidden` flag, as PathBank uses on interaction edges. PathWhiz's own `edge.js.coffee` `simplify()` sets
   `hidden = true` for template 195. Import by our patched importer: PENDING (A/B queued).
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

## 5. Pending
97-corpus strict check + hidden counts + threshold distribution; PathWhiz A/B 10/10 with enterobactin and ceramide screenshots in
`evidence/VIS-10/`; byte-pinned replay tests (any fixture change must be only the hidden flag lines); `suite2.sh` clean tree, BW_EXIT, survivors.

## 6. Open questions
None yet. Scratch worktree `C:/t/vis-pw10-base` (detached at `1b1fe69f`) to be removed at the end.
