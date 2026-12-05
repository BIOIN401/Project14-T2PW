# VIS-39: a reverse pair drawn as the forward one

Branch `vis/vis39-reversible-1205`, code commit `190cd28c` (base `b60a487b`). Files: `src/t2pw/vision/diagram/render.py` (+28),
`tests/test_vision_vis39_reversible.py` (new, 5 tests). Drawing only; no data or IR change.

## Defect
VIS-34 artemisinin assessment (N5, "alternative route"): R1 (artemisinic acid AA -> dihydroartemisinic acid DHAA) and R2 (DHAA -> AA,
the exact reverse step). The main row ended on AA, not on artemisinin, and in every style the alternative route read backwards.

## Root cause
- The data states no reversibility: all reactions in all 12 pathways have `direction ">"` (sour-taste has none). There is no
  `<` flag to draw; the existing two-headed marker for `<` (render.py `sub` + `rev`) works and is untouched.
- `assign_layers` breaks cycles by DFS back-edge removal. For R1/R2 the DFS dropped AA -> R1, so R1 became a source pulled to
  layer 11 and R2 became the step producing AA; AA landed last on the main row.

## Change
- `return_steps(m)`: finds exact reverse pairs (main molecules only, side stubs ignored) where exactly one step's product feeds
  another step besides its partner ("leads on"). The other step is the return step.
- In `assign_layers` the return step's `sub`/`prod` layering constraints are mirrored (product first), so it sits in the
  partner's column and its arrows run back. Layering is shared by all styles.
- Pairs where both or neither product leads on are left alone, as is every IR without a reverse pair.

## Scope
Reverse pairs in the 12: menaquinone (R1/R2), artemisinin (R1/R2), ceramide-sphingolipid (4 pairs), irinotecan (rxn_2/rxn_5).
Only menaquinone and artemisinin are changed (R2 is the return step). Ceramide and irinotecan fall under "both or neither lead
on" and are byte-identical; the other 8 have no pair.

## Numbers (SM-R3 kit, r3-base vs r3-v39)
- Identical 40 of 48 pathway/style entries; 14 entries worse, all accepted by the reviewer.
- artemisinin: crossings auto 7->0, bands 4->0, cell 2->0, spine 7->4; longest edge 797->407; main row now ends on artemisinin;
  auto now chooses bands. Empty space rises (taller: R1/R2/R7 share a column).
- menaquinone: spine crossings 5->1, overlaps 1->0; empty% 56.7->58.3 (63 px wider, chorismate now before R1); spine longest
  edge 1239->1439 (a row-wrap line).
- backward_products 0->1 in 8 rows: the intended R2 return arrow. The base hid a wrong-direction R1 substrate line that the
  metric does not count.
- Tests: all `tests/test_vision_*.py` 401 passed, 1 skipped, BW_EXIT=0, 0 survivors (`C:/t/vis-runs/logs/sm-r3/wave1.log`).

## Review
Opus: APPROVE WITH NITS. Nits: (1) "leads on" ignores transports and end products; (2) two new tests fail on old code only by
import error, and the reversible-marker test passes on old code (it guards existing behaviour); (3) the rule interacts with the
copies rule in `assign_layers`, which is why menaquinone R13/T1/T2 moved.

## Open questions for the PO
1. Nit 1: a pair A->B (B an end product) with B->A and A->C marks A->B as the return step, since B feeds nothing and A feeds C.
   None of the 12 hit this. Options: (a) leave as is, cost nothing now, risk a wrong forward step on a future pathway;
   (b) count a step whose product is a pathway end product (no consumers, not a side molecule) as leading on when its partner
   also has no onward use, cost about 10 lines plus a test, but then pairs with two end products stay ambiguous and unchanged;
   (c) pick the forward step from the main chain length (longest chain through the step), cost a layering pre-pass.
2. Should an exact reverse pair be drawn as one two-headed arrow instead of two separate steps? That is a data-presentation
   change (merging two steps, hiding one step's tag and enzymes), cost medium, and it conflicts with "draw what the data states".
3. Menaquinone gets 63 px wider. Accept, or gate the mirror so it applies only when it removes a backward main-row step?

## Dead ends
- First tried reading `direction`/`reversible` flags: none exist in these IRs, so the defect cannot be fixed at the marker.
- `python -I` ignores `PYTHONPATH`; scratch scripts used `sys.path.insert`.
