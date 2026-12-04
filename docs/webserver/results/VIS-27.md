# VIS-27 (R3): side molecules (D7)

Branch `vis/r3-side` (from d84b1a2b), code commits 6029be72 and cc3bfc17 (row pitch +8, sha pin). STATUS: done; focused tests
green (40 passed, BW_EXIT=0, evidence/VIS-27/tests-green.log), kit run vis27-2 (compare vs base1203 in evidence/VIS-27/table.md).
The "Numbers" and "Not done" sections below the kit results are superseded by "Final results".

## What changed
- `src/t2pw/vision/currency.py`: side molecules are recognised by ChEBI id, KEGG id and name (case, hyphens, spaces and
  "(2+)" brackets folded). New `family()`, `is_currency(name, chebi=, kegg=)`, `pair_group()`, `is_subject()`.
  `norm`, `is_currency(name)` and `CURRENCY` keep their old meaning for render, layout_metrics, extend, bench.
  Name wins; an id is used only when the name says nothing. A molecule the pathway is named after (CoA in "Coenzyme A
  biosynthesis") is never a side molecule (`is_subject`).
- `render.py`: every side molecule becomes a small dashed copy on each step that uses it (the old `uses > 1` hub rule is
  gone); transport cargo keeps its single shared drawing (test `test_transported_currency_keeps_its_link...` logic kept).
  Copies hang half a row above/below their step, side by side, on a side the enzymes leave free (shifted right of the enzyme
  link when both sides have enzymes; whole rows only when no half-row spot is free). A cofactor pair on one step
  (ATP/ADP/AMP, NADH/NAD+, SAM/SAH, ...) is drawn as ONE small curved arrow (in label at the tail, out label at the head);
  both molecules stay drawn with data-ent/data-p, and both edges keep data-ek, so selfcheck counts them.
  Row pitch +16 px when any step has side stubs. Older single-use-source stub rule kept unchanged for non-currency molecules.
  Legend: dashed row reworded (side molecule on each step that uses it) and a "curved arrow = cofactor pair" row.
- `diagram.css`: `.n.side` 10.5 px text, `.e.pair` thinner.

## Currency treated as side molecules (names / ChEBI / KEGG)
ATP 15422,30616 C00002; ADP 16761,456216 C00008; AMP 16027,456215 C00020; GTP 15996,37565 C00044; GDP 17552,58189 C00035;
GMP 17345,58115 C00144; UTP 15713,46398 C00075; UDP 17659,58223 C00015; UMP 16695,57865 C00105; CTP 17677,37563 C00063;
CDP 17239,58069 C00112; CMP 17361,60377 C00055; NAD+ 15846,57540 C00003; NADH 16908,57945 C00004; NADP+ 18009,58349 C00006;
NADPH 16474,57783 C00005; NAD(P)(H) spellings; FAD 16238,57692 C00016; FADH2 17877,58307 C01352; H2O 15377 C00001;
H+ 15378,24636 C00080; CO2 16526 C00011; O2 15379 C00007; NH3/NH4+ 16134,28938 C00014; Pi 18367,26078,43474 C00009;
PPi 18361,33019 C00013; CoA 15346,57287 C00010; SAM 15414,59789 C00019; SAH 16680,57856 C00021; Mg2+ 18420 C00305;
MgCl2 6636 C07755; Ca2+ 29108 C00076; Na+ 29101 C01330; K+ 29103 C00238; Fe2+ 29033 C14818; Fe3+ 29034 C14819;
Zn2+ 29105 C00038; Mn2+ 29035 C00034; Cu2+ 29036 C00070; Cl- 17996.
Names: the usual symbols plus long forms, e.g. "Adenosine triphosphate", "S-adenosyl L-methionine", "Mg2", "MgCl2",
"Hydrogen Ion", "Ca++", "Pyrophosphate", "Adenosine monophosphate" (full list in `_F` in currency.py).
Not side molecules: UDP-Glc, UDP-GlcNAc, acyl-CoAs (malonyl-CoA, palmitoyl-CoA), DMAPP, singlet oxygen.

## Numbers (my own quick runs, auto style, light script; kit comparison NOT available)
Crossings (base -> now): menaquinone 1->1, enterobactin 7->5, lipid-a 17->17, ceramide 7->7, chlorophyll 6->4,
coenzyme-a 19->19, sour-taste 0->0, furochromone 7->7, ent-item6 6->2. Total 70 -> 62. Selfcheck 36/36 (9 pathways x 4 styles).
Side molecules now drawn as stubs: ATP, AMP, PPi (enterobactin); NADH/NAD+ pair, ATP (ent-item6); SAM, Mg2 (chlorophyll);
SAM, MgCl2 (furochromone); UMP (lipid-a). Eyed: enterobactin, ent-item6 (pair arrow), chlorophyll (SAM, Mg2 shifted beside the
enzyme link at R8), furochromone (SAM, MgCl2).

## Not done (blocked)
The queue gate (queue.sh) waited more than 3 hours (another session's `research-platform-*` container kept it in the docker
wait): focused tests, the kit redraw (edge length, overlaps, empty%, currency_main), the compare table and the sha256 pin
update in `test_reaction_transport_fixture_counts_and_pin` are NOT run. The pin WILL change (labels and geometry changed);
update the constant from the first test run. Commands used are in `C:/t/vis-runs/scratch/vis27/runtests.sh` (tests) and
`kit/redraw.sh C:/t/vr-r3 vis27-1` (both still queued if not cancelled; their output lands in logs/vis27-t1.log and out/draw/vis27-1).

## Dead ends
- Whole-row stubs: the collision walk pushed stubs far away when neighbouring steps share the column (long ugly edges).
  Replaced by half-row slots.
- Removing the older single-use-source stubs changed menaquinone (1->4 crossings); restored for non-currency molecules.

## Open questions
1. currency_main target 0: coenzyme-a's CoA-SH is the pathway product, so it stays a main node by the brief's own rule, but the
   kit metric (name-only `is_currency`) counts it, so the kit will show currency_main=1, not 0. Options: (a) accept 1 (cost none);
   (b) drop CoA names from the name-only list (cost: layout_metrics duplicate-name and reading-order checks lose CoA).
2. Row pitch +16 px with stubs makes tall pathways taller (lipid-a H 2620 -> ~3070). Option: shrink to +8 and shorten pair legs.

## Final results (kit vis27-2, HEAD cc3bfc17, base1203 = d84b1a2b)
Totals (auto): crossings 70 -> 64; backward 24/118 same; overlaps 1/36 same; selfcheck 36/36; empty mean 50.8 -> 49.8%;
jargon 14, truncated 6 (unchanged); currency_main 2 -> 1; currency_named_main 2 -> 0; duplicate_names 44 -> 42.
Per pathway crossings (auto): enterobactin 7->5, ent-item6 6->2, furochromone 7->7, chlorophyll 6->6, others unchanged.
Edge length (kit, auto): total 74203 -> 74041 (-0.2%): the -10% target is NOT met. Furochromone -12% (6091->5368) and
ent-item6 -4% (5668->5452), but lipid-a +3% (23630->24316; UMP stub added, taller rows) and enterobactin +0.4%.
Overlaps: node_overlaps 0 on all but the one base overlap. Tests: 40 passed (test_vision_diagram + test_vision_layout).
Pin: `test_reaction_transport_fixture_counts_and_pin` changed e6d9bc34... -> ca879222... because the fixture has side
molecules (stubs, labels and geometry); deliberate, in cc3bfc17.
Row pitch: +8 px (was +16) with legs 4 px under the step; the NADH -> NAD+ arrow in ent-item6 still reads clearly and
lipid-a is 2844 px high (was 2620 base; 3068 with +16), so +8 kept.
Eye check (kit pairs in C:/t/vis-runs/out/VIS-27/): enterobactin (ATP, PPi stubs over R5, AMP over R6), ent-item6 (NADH/NAD+
curved arrow over R7, ATP over R5), chlorophyll (SAM, Mg2 stubs; Mg2 at R8 beside the enzyme link), furochromone (SAM, MgCl2).

## Open question 1, resolved
currency_main=1 is coenzyme-a's CoA-SH, the pathway's own product (accepted by the sub-orchestrator): the kit metric is
name-only. Not run: suite2 (not requested for this lane).
Gap: edge length -10% target missed (-0.2% total). Cost to close: re-run the stub rows in lipid-a with a compaction rule
(R2/R5 territory), not a currency change.

## Review round 1 (kit vis27-3, code HEAD 4522339b, base1203 = d84b1a2b)
Fixed: B1 (a side molecule that links steps of the chain stays one main node; an id counts as currency only when the name
also holds a family spelling, so a wrong ChEBI/KEGG id no longer demotes an intermediate), B2 (router charges 40 for sharing a
cell owned by an unrelated edge; own edges stay cheap), IndexError guard on slot choice. ATP -> PPi (and ATP -> Pi) now pair
into one curved arrow (ppi and pi added to the adenylate group). The pair arrow was already the arch form; no further port.
Every leg ends on its molecule and its step (pair legs are built from the step to the stub; selfcheck 36/36).
New tests: tests/test_vision_side.py (4). Focused tests: 44 passed, BW_EXIT=0 (evidence/VIS-27/tests-green-r1.log).
Pin: test_reaction_transport_fixture_counts_and_pin now caeec90d... (deliberate display change).

Totals (auto): crossings 70 -> 66; backward 24/118; overlaps 1/36; selfcheck 36/36; empty mean 50.8 -> 49.8%; jargon 14;
truncated 6; currency_main 2 -> 1 (coenzyme-a's own CoA-SH, accepted); currency_named_main 2 -> 0; duplicate_names 44 -> 42.
Edge length (auto): 74203 -> 74031 (-0.2%). The -10% target is still NOT met (furochromone -12%, ent-item6 -4%, lipid-a +3%).
Crossings per pathway (auto): enterobactin 7->5, ent-item6 6->3, lipid-a 17->18, others unchanged. Overlaps not above base.

Corrections and caveats:
- CURRENCY is now a superset of the old spellings, so layout_metrics answers that use this module change. extend, bench and
  faithfulness use payload.is_currency, not this module, and are unaffected.
- Spine style (not the default): backward arrows 0->4 enterobactin, 0->6 furochromone, 0->3 ent-item6; lipid-a spine crossings 57->64.
- is_subject matches family spellings as whole words in the pathway name: "phosphate" in a pathway name makes Pi the subject
  (stays a main node). Intended, documented here.
- The AMP stub leg at enterobactin R6 is crossed by another edge.
Eye check: kit pairs in C:/t/vis-runs/out/VIS-27/r1/ (enterobactin, ent-item6 viewed: stubs sit on their own step, NADH/NAD+ one arrow).

## Review round 2

Code commit 32c5e61a (on top of the rebase onto origin/vis/render-1203, tip 496fd635, which holds VIS-28).

Rebase conflicts, all in render.py and the sha pin: Router.route keeps VIS-28's XCOST crossing charge and port-cell
starts plus VIS-27's `mine` owner set (+40 for a line laid over an unrelated owner's, +3 same owner). VIS-27's stub-leg
handling moved to the top of VIS-28's `route_edges` loop (before the self-loop and port logic; stub legs are not
ported or routed). `refine_rows` kept next to `row_height` in the three layout paths. Sha pin re-taken at the end.

B3: `ent_family` makes ONE `family(name, chebi, kegg)` call, so the id-name guard runs. Test
`test_main_chain_compound_with_a_wrong_id_stays_main` rewritten (A+NADH->B+NAD+, B+H2O->C, B "lauroyl-lipid A" with an
ATP id); it fails on the unfixed code and asserts B is one main node linking R1 and R2.

N1: `linked` is per step (entity, compartment, step index). A step counts only when both ends are all-side, or the
all-side end faces the sole user/maker. Catalase + two unrelated H2O users: one main H2O on R1, two stubs. ATP/ADP/Pi
cycle stays main. New test `test_a_side_molecule_is_main_only_on_the_steps_that_link_it` fails on the unfixed code.

Tests: 45 passed, BW_EXIT=0, 0 survivors (evidence/VIS-27/r2/focused-tests.log). New sha d97ba9cd... (segoeui).

Numbers (auto style, 9 pathways), vis27-4:
| | base1203 | vis28-1 (VIS-28 alone) | vis27-4 |
|---|---|---|---|
| crossings | 70 | 32 | 38 |
| backward | 24/118 | 24/118 | 24/118 |
| overlaps | 1/36 | 1/36 | 1/36 |
| selfcheck | 36/36 | 36/36 | 36/36 |
| currency_main | 2 | 2 | 1 |
| currency_named_main | 2 | 2 | 0 |
| empty_mean % | 50.8 | 48.5 | 49.8 |
| jargon / truncated | 14 / 6 | 12 / 6 | 12 / 6 |
Per pathway tables: evidence/VIS-27/r2/table-vs-*.md. Against VIS-28 alone VIS-27 costs +6 crossings (lipid-a +3,
enterobactin -1, others) because stubs take row space; against base it is still -32.

Eye check (auto PNGs in C:/t/vis-runs/out/VIS-27/r2/): ent-item6 stubs sit on R7/R5, L-serine is a main node whose line
runs under R4/R5 toward R6; I could not tell from the picture alone that it is clearly not read as feeding R5 (open,
see N2). Enterobactin, furochromone (SAM stubs on R6/R7, MgCl2 on R10) and coenzyme-a (unchanged from vis28-1) look
correct; the AMP stub leg at enterobactin R6 is still crossed by an edge.

Open: N2 stub legs are not routed (they can be crossed); N3 furochromone SAM stub placement on R7 is awkward.
