# VIS-11: draw currency compounds and transporters once per use (PathBank style)

Branch `vis/pathbank-duplicates` (from webserver/refactor `7f4487cf`), worktree `C:/t/vis-pw11`. Code commits `7f8b18ed`, `0141bc3a`:
`src/t2pw/pwml/layout.py`, `tests/test_pwml_vis11_split.py` (new), `tests/test_pwml_vis10_hide_binding.py` (one test setup line, section 5).
Decision: orchestrator under the PO's standing priority "match PathBank's PWML structure in our writer". Visualization records only.

## 1. What changed
`relayout` now runs `_split_shared(items)` first and `_renumber` last.
1. **Currency compounds per use.** A compound-location of a currency compound (the writer's own exact-name / KEGG / ChEBI list,
   `_is_chain_hub_compound_record`; no new list) used by more than one reaction or transport gets one copy of the location for each
   use after the first (the member's `compound-location-id` is re-pointed; edge ids unchanged, the layout redraws every path).
   Finding: the writer already draws hub currency (ATP, H2O, NAD(P)H...) once per reaction. What was still shared across the 97 corpus:
   5 locations in 4 files (mostly H+ moved by a transport and a reaction, one ATP). So this rule is small by design.
2. **Transporter per transport.** A transporter complex visualization (or bare protein location) used by more than one transport gets a copy
   (complex visualization, its subunit member and protein location) for each transport after the first. A complex that carries compound
   tags is not split (none exist today). Lipid A MsbA: 1 -> 5 drawn transporters; sour taste OTOP1: 1 -> 3; corpus: 5 files had shared transporters.
3. **VIS-10 review F1.** `_hide_long_binding` now also runs inside `_relayout` before the canvas bottom is taken, and `_drawn_bottom`
   skips hidden edges. The chooser's trial layouts therefore hide before scoring, and canvases are not sized around hidden lines.

Ids: copies get placeholder ids (>= 2^42) and `_renumber` gives real ones after the layout, so no id the base layout allocates moves.

## 2. Content check (visualization-only boundary)
`evidence/VIS-11/scripts/content_check11.py` = VIS-8's check plus ONE rule: every reference to a location / transporter complex
visualization is replaced by the canonical text of the record it points at (own id and geometry dropped), and identical records collapse.
Entities, reactions, transports, interactions, member ids, sides and edge records are still compared exactly. The rule is the identity
on the base (base vs base: 0 different).
- 97 corpus, base vs head (`metrics/cc11_corpus.json`, strict `cc11_corpus_strict.json`): **97 of 97 identical**. Records added in 6 files:
  4 compound-locations, 7 protein-locations, 7 protein-complex-visualizations (plus 7 subunit members).
- 9 showcases (`cc11_show*.json`, `cc11_item6.json`): 8 of 9 identical (item6 identical); records added: 1 compound-location, 7 protein-locations,
  7 protein-complex-visualizations (lipid A +4, sour taste +1 compound +2 protein, ent-item6 +1).
  **1 difference, enterobactin: edge 177 `hidden` false -> true** (VIS-10's rule on a different layout, section 4). No entity or reaction row differs.
- Not run: a mutation check of the rule (change one member location-id in a head copy and confirm "different"). Reviewer item.

## 3. PathWhiz A/B (queue, project t2pw-pwdraw, stack down afterwards)
Base `7f4487cf` vs head, 10 PWMLs (8 showcases, ent-item6, PW000779 reference): **10/10 imported in both**; success flag identical and error set identical for
all 10 (`pathwhiz/ab_base_vs_head.txt`; the two summaries list the same 16 error categories, 4 files error-free, 0 new). Created-record counts identical except
3 files, exactly the new records: ent-item6 protein_locations 12->13 (+1 complex visualization, +1 subunit), lipid A 22->26 / 19->23 / 19->23,
sour taste compound_locations 12->13, protein_locations 3->5, complex visualizations 1->3. Screenshots in `evidence/VIS-11/pathwhiz/`.
Sour taste in PathWhiz shows three OTOP1 ellipses, one at each transport.

## 4. Numbers (showcases, `m8.py`, visible edges; `metrics/m_base.json` vs `m_head.json`)
| pathway | canvas before | canvas after | edge total | crossings | other |
|---|---|---|---|---|---|
| ceramide, chlorophyll, coenzyme A, furochromone, menaquinone | same | same | unchanged | unchanged | unchanged |
| lipid A | 6769x6351 | 6769x6351 | 68983 -> 59376 | 90 -> 99 | |
| sour taste | 1196x2305 | 1196x2495 | 7416 -> 6059 | 6 -> 3 | height +8% |
| enterobactin | 4716x2420 | 3276x2568 | 8640 -> 7965 | 5 -> 5 | interaction edges drawn 4 -> 3; label px at 1100 wide 2.8 -> 4.03 |
| ent-item6 | 4716x2527 | 4716x2527 | 7197 -> 7078 | 0 -> 0 | |

Corpus (97): total crossings 60 -> 55; median canvas and median edge total unchanged; max interaction length unchanged.
Reading: lipid A has 9 more crossings with 14% less line length and the same canvas; the five MsbA copies stand beside their cargo. Not clearly worse,
but a trade (open question 1). Enterobactin: the chooser now scores without the hidden arches and picked a narrower shape; one more binding
interaction (687 long on the new layout) crossed the 600 threshold and is hidden. Renders (ours): `renders/*_before|after.png` for lipid A,
sour taste, ceramide (unchanged) and enterobactin.

## 5. Tests and gates
- New: 5 tests (`test_pwml_vis11_split.py`): currency copy per use, non-currency stays one, transporter copy with subunit and location, real ids after
  the layout and two separate drawn spots, hidden edges do not size the canvas.
- Focused at `7f8b18ed`: pwml 337 passed + **1 failed**, render 49, final-payload writer 22, corpus 9 (BW_EXIT=0 each, 0 survivors). The failure was
  `test_activation_and_inhibition_edges_are_never_hidden` (VIS-10): it assumed `_relayout` had not yet hidden the pair. `_relayout` hides by itself
  now, so the test un-hides edge 901 and retags the pair before calling `_hide_long_binding`. The assertion (Activation and Inhibition are never hidden) is
  unchanged; this is a setup edit, not a re-recording. No byte-pinned fixture changed (corpus tests 9 passed).
- Final focused and suite2 at the final head: section 8.

## 6. Dead ends and slips
- First idea: allocate the copies with the real id counter before the layout. That shifts every id the layout allocates later (labels, cell art);
  placeholder ids plus a renumber after the layout avoids it.
- One stray `python3 -` with empty stdin (hung, stopped; no repeat). Dev loops (one test file, one two-pathway replay, two renders) ran through
  bounded_run without the heavy lock; everything else through the queue.
- The base showcase replay waited about three hours behind a PathBank export (gate blocked once, retried).
- The base PathWhiz run lost the lipid A screenshot (list slot 7); lipid A base was re-imported alone (section 8).
- Scratch worktree `C:/t/vis-pw11-base` (detached at `7f4487cf`) needs removal by the PO.

## 7. Open questions (PO)
1. **Lipid A crossings 90 -> 99.** Options: (a) accept: shorter lines, each MsbA at its transport as PathBank draws it (chosen); (b) make the transporter split a
   candidate scored by `_layout_cost`, chooser picks per pathway (cost: about 2x relayout time on transporter pathways, more code); (c) split only
   transporters with at most 3 transports (cost: lipid A stays long-lined, which is the case the PO raised).
2. **The currency rule is almost a no-op on today's data** (5 corpus locations). Keep (cheap, matches PathBank) or drop (about 20 lines).
3. **The hidden-binding threshold is layout-dependent** (enterobactin edge 177 flipped). Accept, or make it relative to canvas width? Cost: a new constant and VIS-10 tuning redone.
4. PathBank also draws every transported cargo once per transport; I split only currency cargo (H+), since other cargo already has per-state locations.

## 8. Final gates
Code head `0141bc3a`; gates ran at docs head `d78e734e` (code identical), clean tree, queue, 0 survivors each, BW_EXIT=0:
- Focused (`logs/foc11b.log`): pwml **338**, render 49, final-payload writer 22, corpus tests 9 (byte-pinned replays; no fixture edited), all passed.
- suite2 (`logs/suite11.log`): SMOKE **511 passed**; golden seams 2 / 8 / 4 / 24; equivalence 8 / 14 / 6; vision 370 passed + 1 skipped; web 85.
- Lipid A base PathWhiz re-import (`pw11c`): imported, error set and created counts equal the earlier base run (so equal to head except the new records);
  its screenshot is `pathwhiz/lipid-a_before.png`.

## 9. Review verdict and merge (orchestrator, 2026-11-30)

- Independent ws-reviewer (opus, read-only) on `d78e734e`: **APPROVE WITH NOTES**, merge after the final gates are in
  section 8 (F1; done in `94894041`). The reviewer's own checks: a mutation test of `content_check11.py` on sour taste
  detected 6 of 6 real entity/reaction changes (F2: the "strict" mode is not a raw diff, but cannot hide an entity or
  reaction change); on all 9 showcases and 97 corpus files no duplicate or dangling id, no base id moved, no placeholder
  id leaked (F3); the copies mirror PathBank's own encoding in all 16 reference PWMLs (F4); the edited VIS-10 test keeps
  its assertion (F7); PathWhiz created-count differences equal the added records (F9). Notes: F5 a complex with compound
  tags is not split (none today), F6 `_hide_long_binding` runs twice (idempotent), F8 trade-offs judged from the
  pictures: lipid A not visibly worse, sour taste clearer, enterobactin readable with one more binding line hidden.
- Orchestrator decisions on section 7: keep the transporter split for lipid A (crossings 90 -> 99, edge length -14%);
  keep the currency rule; the layout-dependent hiding threshold goes to the PO with the pictures.
- Merged into `webserver/refactor` as `5a092ee6` (`--no-ff`, branch head `94894041`) on top of W11 + W9K
  (`7891bda4`), then the docs-only `f5df228f`. Gates on `5a092ee6`, clean tree (`logs/merge-vis11.log`, script
  `logs/merge_vis11_inner.sh`): SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 370 + 1 skip, web 85, pwml
  369, render 49, service + all web 419; BW_EXIT 0, 0 survivors.
