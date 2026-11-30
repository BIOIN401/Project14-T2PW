# VIS-12: place compartments next to the membranes their transports cross; PathBank-sized compound boxes (experiment)

Branch `vis/compartment-placement` (from webserver/refactor `582a27dc`), worktree `C:/t/vis-pw12`. Code commit `a4b7ae4f`:
`src/t2pw/pwml/layout.py`, `tests/test_pwml_vis12_compartments.py` (new, 2 tests). Visualization records only; no entity, reaction, transport or id changes.

## 1. Part A: what changed
`_relayout` takes two new parameters, `arrange` (0 = plain) and `nest` (False = plain). The chooser (`_relayout_chosen`) prices the plain layout and the variants below with `_layout_cost` on the real edges and keeps a variant only when its cost is lower; a tie keeps the plain layout. So a picture is never taken at a worse `_layout_cost` than before.
1. **Root box order (`arrange` 1..3).** Root compartment boxes (the plain code packs them in rows, or in columns beside the first when all are outlined) are re-ordered by the links between them: flow pairs across roots plus every transport's cargo pair (weight 2). Candidates: every permutation of up to 6 boxes (`COMP_PERM_MAX`; greedy chain by link weight above that) x four packings (rows, columns beside the first, 2 and 3 balanced columns). Model cost = `COMP_AREA_W` (1.5) x picture badness / plain badness + link length / plain link length; the 3 best candidates under the plain cost (2.5) are tried. The "extracellular" box is no longer excluded from the column packing.
2. **Nested boxes (`nest`).** Inside a box, groups with more links to compartments earlier in the picture's order stand first (top), and child boxes that mostly link upward move above the box's own groups.
3. The chooser now also runs for a picture with more than 120 edges (lipid A) with the first shape only (plain vs variants: about +5 s on lipid A; corpus relayout total 5.2 s -> 9.2 s, slowest picture 0.54 -> 0.70 s).

## 2. Numbers (showcases, `m8.py`, visible edges; `metrics/m_base.json` vs `m_head.json`)
| pathway | canvas before | canvas after | edge total | crossings |
|---|---|---|---|---|
| sour taste | 1196x2495 | 1806x1545 | 6059 -> 5604 | 3 -> 0 |
| lipid A | 6769x6351 | 6769x6541 | 59376 -> 60704 (+2%) | 99 -> 82 |
| menaquinone | 2615x2412 | same | 10590 -> 10579 | 4 -> 2 |
| ceramide | 5087x2999 | same | 14473 -> 14329 | 0 -> 0 |
| enterobactin, ent-item6, chlorophyll, coenzyme A, furochromone | same | same | unchanged | unchanged |
Edges through a node box: 0 everywhere (unchanged). Sour taste: no line crosses the diagram any more (renders `renders/sour-taste_before|after.png`, PathWhiz `pathwhiz/sour-taste_before|after.png`): the cytosol sits under the extracellular box it exchanges Ca++ with, the synapse beside the vesicle. Lipid A: the picture is one envelope, so only the `nest` variant applies; crossings fall 17% for +2% line length and +3% height; one long MsbA line now runs from the bottom core-lipid A to the outer membrane (open question 1).
Corpus (97, `metrics/m_corp_c12*.json`): total crossings 55 -> 52, median canvas 3.56 M -> 3.54 M px, median edge total 2623 -> 2424, sum of edge totals 327138 -> 327659 (+0.2%). 15 files change; 11 get shorter lines, 4 longer for a smaller or squarer canvas (`_layout_cost` trade): 138 3732 -> 7588 (canvas 2490x2330 -> 3060x1984), 9 7993 -> 11050, 35 3905 -> 4593, one more small (question 2).

## 3. Content check (visualization-only boundary)
`scripts/content_check11.py` (VIS-11's, unchanged): **97 of 97 corpus identical (strict too); 8 of 8 showcases and ent-item6 identical; no record added** (`metrics/cc12_corpus*.json`, `cc_v12a.json`, `ccs_v12a.json`, `cci6_v12a.json`). Positions, sizes and paths only.

## 4. PathWhiz A/B (queue, project t2pw-pwdraw, stack down afterwards)
Base `582a27dc` vs head, 10 PWMLs (8 showcases, ent-item6, PW000779): **10/10 imported in both, success and error sets identical, created-record counts identical, 0 new error categories** (`pathwhiz/ab_base_vs_head.txt`). Screenshots before/after for sour taste, lipid A, enterobactin, ceramide in `pathwhiz/`.

## 5. Part B: compound box size (experiment, left OFF)
`scripts/refcomp.py`, `ref9.py` over PathBank's 16 reference PWMLs (visible compound locations): template 81 (200x190, structure picture) 256 uses, 244 of them at 200x190 and 12 at 200x200; template 157 (200x190) 15; template 82 (300x280, larger structure) 41; the smaller templates are 9 (100x25) 92 uses, 49/55/65 (78x78) and 42-46/59-62/85 (50x30 to 63x43). Template 9 occurs only inside protein complex visualizations (92 of 92) and shows the name without a picture; the 78x78 and 50x30 templates are the fixed icons for water, H+, ATP, NAD etc. which our writer already uses (`COMPOUND_ID_TO_TEMPLATE`). Every PathBank compound that shows a structure uses 81/157/82, i.e. the same 200x190 (or larger) our writer uses (81). The "100-125 x 78-106" medians of the spacing scan are a blend of those icons and complex labels, not a smaller structure template. **No PathBank-sized template with a structure exists, so nothing to try; decision: leave off.** (A custom size would be ignored by PathWhiz, which draws a location at its template's size.)

## 6. Tests and gates
- New: 2 tests (every record id kept; best arrangement strictly nearer to its cargo than plain: 5846 -> 4756 on the fixture).
- Focused at `a4b7ae4f`, clean tree, queue, BW_EXIT=0, 0 survivors (`logs/foc12.log`): pwml **340**, render 49, final-payload writer 22, corpus tests 9 (byte-pinned replays; no fixture changed), all passed.
- Final suite2: section 8.

## 7. Dead ends and slips; open questions (PO)
- First model (centre distance plus area) applied directly made ceramide +14% line length and enterobactin worse: the model's distance is not the real edge length. Hence the chooser with the real `_layout_cost`.
- `nest` merged into `arrange` first: sour taste got worse (the variant without nest was no longer available); they are separate flags.
- Slip: the first base replay was queued from a shell with `&` (no run_in_background); it ran as a normal queue job and finished (BW_EXIT=0). The dev loops ran through bounded_run without the heavy lock (as in VIS-11). Scratch worktree `C:/t/vis-pw12-base` (detached `582a27dc`) needs removal by the PO.
Open questions:
1. **Lipid A is only improved a little** (crossings 99 -> 82). The cause is that leaflet states (core-lipid A at the inner membrane's bottom edge) link to MsbA copies and to the outer membrane across the whole inner box. Options: (a) accept (chosen); (b) put each leaflet sub-box and its MsbA at the membrane edge nearest the compartment it links to (about 60 lines in `measure`/`place`, would touch the VIS-5 leaflet convention); (c) skip the nested variant for pictures above 120 edges (saves 5 s, loses the 17%).
2. **Four corpus files get longer total lines** (138, 9, 35, one small) because `_layout_cost` prefers legibility (-ln scale) over length. Options: accept (chosen, same cost VIS-8 set); raise `LEN_W`; or require length not to grow more than 20%. Cost: VIS-8 tuning repeated.
3. **`COMP_AREA_W` 1.5 and `COMP_PERM_MAX` 6** are untuned constants (the chooser, not the model, decides).

## 8. Final gates
Code head `a4b7ae4f`; gates ran at docs head `f52c39d4` (code identical), clean tree, queue, 0 survivors, BW_EXIT=0 (`logs/suite12.log`, `logs/foc12.log`):
SMOKE **511 passed**; golden seams 2 / 8 / 4 / 24; equivalence 8 / 14 / 6; vision 370 passed + 1 skipped; web 85. Focused: pwml 340, render 49, final-payload writer 22, corpus tests 9.

## 9. Review fixes (reviewer: CHANGES_REQUESTED on `4b5d9245`)
Code commit `a2e0e860` (`layout.py`, `tests/test_pwml_vis12_compartments.py`).
- **F1 (blocking, fixed).** A placement variant is kept only when `_layout_cost` improves AND its visible edge total is at most `COMP_LEN_GROWTH` = 20% above the plain layout's (`_edge_total`). `LEN_W` untouched. Corpus file 138 and file 9 are now **byte-identical to the base** (they pick the plain layout again; renders: `renders_review/corpus138|9_base_equals_fixed.png` = the base and the fixed output, `corpus138|9_rejected_first_head.png` = the rejected `4b5d9245` layout with 1919/2091 px lines). File 35 stays at +17.6% (3905 -> 4593), under the cap. Corpus now (`metrics/m_corp_c12r.json`): crossings 55 -> 52, median canvas 3.56 M -> 3.54 M px, median edge total 2623 -> 2424, sum of edge totals 327138 -> **320746 (-2.0%)**; the only file with a longer total is 35.
- **F2 (blocking, fixed).** Above `CHOOSER_MAX_EDGES` (120 edges in the items, a deterministic count) the shape loop uses the first shape only (as VIS-7) and at most ONE variant is tried (nest). Below it: at most 6 shapes + 5 variants (duplicates by signature dropped). Timing (`logs/relayout_times_*.txt`, seconds per `relayout` call, 97 corpus files): base total 5.15 s, slowest 0.54 s; first head total 9.18 s, slowest 0.70 s; **fixed head total 10.14 s, slowest 1.12 s** (file 9, 12 edges); showcase replay (8 + item 6, lipid A included) 20.3 s wall for the whole replay (`logs/show12r.log`, base 21-23 s).
- **F3 (note, commented).** `nest` orders by the plain root order, not the arranged order; commented at `order_ix` (a combined variant (1, nest) exists, so the two orders are both tried).
- **F5 (done).** Tests: `test_relayout_is_deterministic`, `test_the_chooser_never_returns_a_costlier_layout_than_the_plain_one`, `test_a_variant_whose_edges_grow_too_much_is_not_taken` (5 tests in the file).
- **F6 (done).** A failing variant or a failing variant search is logged at debug level (`t2pw.pwml.layout`), no longer swallowed silently.
- **F4 (question to the PO).** Label size at 1100 px width falls in 3 corpus files after the fixes (`scripts/px.py`; was 5 before F1): file 10 (sour taste) 11.0 -> 7.3 px, file 119 7.1 -> **3.9 px** (canvas 1867x3075 -> 3375x1992), file 151 9.8 -> 6.7 px. The cause is the wider, squarer canvas that gets a shorter line total (119: 4070 -> 3288). Options: (a) accept, the picture is squarer so its width-based px is the wrong yardstick (chosen so far; `_layout_cost`'s -ln scale already fits the 1100x700 view: legibility there goes UP when the aspect nears 1.5); (b) refuse a variant whose label px at 1100 wide falls below 4 (cost: one more constant; 119 would revert to the plain layout); (c) leave to the PO's eyes on `renders` for 119.
- **Re-run (queue, `run_in_background`):** corpus 97 content check identical (strict too), 9 showcases identical, no record added (`metrics/cc12r_*`); showcase metrics identical to the last head (`m_v12r.json` = `m_head.json`), so no PathWhiz re-run (outputs unchanged). Focused at `a2e0e860`, clean tree, BW_EXIT=0 (`logs/foc12r.log`): pwml 343, render 54, final-payload writer 22, corpus tests 9.
- **Slip:** I ran `git pull` on the branch, which merged `webserver/refactor` (`2d695f57`, W12 + records) into it as `77385ca6` before the fix commit. Left in (a non-destructive merge, no force push); the branch diff against `origin/webserver/refactor` is only the VIS-12 files. The post-fix gates therefore also cover the W12 merge.
- **Final suite2 after the review fixes** (`logs/suite12r.log`), HEAD `bbbca583` (code `a2e0e860`), clean tree, queue, 0 survivors, BW_EXIT=0: SMOKE **511**; golden 2 / 8 / 4 / 24; equivalence 8 / 14 / 6; vision 370 passed + 1 skipped; web 85.

## 10. Review verdicts and merge (orchestrator, 2026-11-30)

- Independent ws-reviewer (sonnet, read-only) on `4b5d9245`: **CHANGES_REQUESTED**. F1 (blocking) corpus file 138
  regressed visibly (longest edges 358/470 -> 1919/2091 px on a 3060-wide canvas, total +103%; file 9 +38%) because
  `_layout_cost` does not penalise single long lines; F2 (blocking) no bound on the chooser for very large pathways
  (up to 7 full layouts); notes F3 nest order, F4 label size at 1100 px falls in some files, F5 thin tests, F6 a
  swallowed exception. Part B finding reproduced (PathBank's structure template 81 is 200x190; leaving box size alone
  is justified).
- Fix round `a2e0e860` (docs head `eb24c0c7`): 20% edge-total cap on placement variants (`COMP_LEN_GROWTH`; files
  138 and 9 byte-identical to base again), edge-count cap above 120 edges, determinism / never-costlier / length-cap
  tests, debug logging. The implementer's `git pull` merged `webserver/refactor` @ `2d695f57` into the branch as
  `77385ca6` (left in; no force push). Re-review: **APPROVE WITH NOTES** (the length-cap test's `or` makes it weak;
  no measured case above 120 edges with several roots, the bound is from the code).
- F4 goes to the PO: labels at 1100 px width fall in 3 corpus files (119: 7.1 -> 3.9 px; 10: 11.0 -> 7.3; 151:
  9.8 -> 6.7). Orchestrator's recommendation: accept, since the W11 viewer zooms.
- Merged into `webserver/refactor` as `4fe10719` (`--no-ff`, branch head `eb24c0c7`). `git diff bbbca583 4fe10719 --
  . ':!docs'` is empty, so the merge tree's code equals the tree that passed suite2 at `bbbca583` (SMOKE 511, golden
  2/8/4/24, equivalence 8/14/6, vision 370 + 1 skip, web 85, BW_EXIT 0, 0 survivors) and the focused run at
  `a2e0e860` (pwml 343, render 54, final-payload writer 22, corpus tests 9); no separate post-merge run (precedent:
  R5, VIS-10).
