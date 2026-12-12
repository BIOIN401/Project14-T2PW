VERDICT: CHANGES

Reviewed: oq/OQ-50-one-model 8d4bc9b7..30684993 (round 4 = 246df4b7, 56fa6af8, f8e3864f, 30684993). Integration = edd859a2.

One blocking finding, with a bounded fix. Reviews 1 and 2 missed it, and the kit check cannot see it. Every review-2 item is fixed except half of N4.

Output evidence is kit `r4-four` (f8e3864f; `git diff f8e3864f 30684993 -- src tests` is empty, so it is the head's code) for irinotecan, irinotecan_live, urea_cycle and lipid-a. For the other ten pathways I used kits of 774a0c4b plus my own run of the head's model on the saved payloads. `oq50-head10` is an empty folder, `oq50-head9g` does not exist, and the logs `OQ-50-f6` and `OQ-50-s4` do not exist.

## Findings (most severe first)

**[blocking] B1. `src/t2pw/vision/drawing_model.py:836-839`: a transporter loses the place the payload gives it and takes the cargo's from-side, with a false reason.**
When the transport row names no state for the transporter, the code takes the cargo's from-side and writes "the transporter states no place of its own". It never reads `self.known`, which `_known_places()` (line 451) has already filled from `element_locations`. The SBML writes the result as the species' compartment.

Failure scenario: payload enterobactin, transport 2, transporter TonB, whose own location row says Inner Membrane, gives a TonB species in `extracellular`. Compartment of the transporter species in the SBML:

| pathway | transporter | place in the payload | integration | OQ-50 |
|---|---|---|---|---|
| enterobactin | TonB | Inner Membrane (database row) | Inner Membrane | extracellular |
| enterobactin | TolC | Outer Membrane (database row) | Outer Membrane | cytoplasm |
| ent-item6 | TonB (2 transports) | Inner Membrane (database row) | Inner Membrane | extracellular environment |
| ent-item6 | TolC | Outer Membrane (database row) | Outer Membrane | cytoplasm |
| coenzyme-a | CoaX | cytoplasm (stated) | cytoplasm | extracellular |
| sour-taste | OTOP1 (T1) | apical / apical membrane, Type III cells (stated) | Type III cells | saliva |
| sour-taste | OTOP1 (T3, T5) | same | Type III cells | location not stated |
| lipid-a | MsbA (3 transports) | inner membrane (stated) | inner membrane | cytoplasmic leaflet of inner membrane (milder) |

This is worse than integration on five pathways. It is the same class of error as N1: a borrowed place wins over the entity's own evidence. In the bands style the pill sits on the interface, so most of the damage is in the SBML. On sour-taste it is also visible: OTOP1 is drawn in the "location not stated" box.

Fix, in `_transports` only:
1. If the actor names no state, read the transporter's own known places first. One known place: use it, with basis `stated` when it is in `self.firm`, else `inferred` with that reason.
2. Several known places that differ: "location not stated", with the candidates in the reason. Never a from-side that is not one of them.
3. Only when nothing is known, keep today's from-side rule and its `inferred` basis. That is right for CERT, the ECF transporter, TcyJKLMN and the Lpt system.
4. Tests for the drawing model and the SBML: (a) transporter known in the inner membrane, cargo from extracellular; (b) two known places; (c) no known place (control).

**[should-fix] S1. `src/t2pw/vision/checks/output_checks.py:582-584, 621, 630`: the check does not compare a transporter's place.**
It maps the place to `"*"` and drops transporter-only species, so `drawing_vs_sbml` = 0 says nothing about B1. Add a check that a transporter with exactly one known place in the payload has that compartment in the SBML, or state the gap in RESULT.

**[should-fix] S2. `drawing_model.py:889-896` (`alone`) returns before the pathway default at 914-915 is read, so the result depends on row order.**
Failure scenario (my probe): `default_biological_state` = liver. The link drug-E, with E drawn in liver, gives the drug "location not stated". The next link drug-d2, neither drawn, gives the same drug "liver [pathway]". One drug is in two places; with the two rows swapped it is in liver twice. Brief rule 3 puts the pathway default before "not stated". None of the 14 payloads has the field, so nothing changes today, but OQ-30 will write it.
Fix: `alone` returns `self.pathway_place` when there is one, before `_not_stated`. Add a test with both row orders.

**[should-fix] S3. `drawing_model.py:977`: N4 is only half fixed.**
A step placed by a gap-made state now says `inferred`, but the drawn state record still says `place_basis: "stated"`, because the line reads `from_other` and not `_gap_made`. Real rows: irinotecan_live 2, ent-item6 2, enterobactin 2. No step uses them today, but the integration renderer labels boxes from the state record, so this will show after the merge.
Fix: use the basis `state_place(i)` returns.

**[should-fix, settle before merge] S4. The conditions of PO-CHOICES 24 (crossings) are not all met, and RESULT (`docs/output_quality/results/OQ-50.md:207-219`) gives two wrong causes.**

| pathway | crossings | does the rise come from a corrected place? | line through a box | label covered |
|---|---|---|---|---|
| irinotecan | 7 -> 13 | yes (fabricated liver/blood removed) | none | none |
| irinotecan_live | 1 -> **12** (accepted figure was 6) | yes (N1 moved four drugs) | none | one: T3's line runs through its own "liver -> gut lumen" label |
| urea | 9 -> 11, backward 3 -> 7 | **no** | none | **two: "x2 in data" at R3 is 21 % under the H+ pill, at R6 24 % under the H2O pill** |
| lipid-a | 14 -> 21 | **mostly no** | none | "same as I4" / "same as I6" overlap each other by 31 % |

- Who caused each label defect:
  - urea badges: **OQ-50**. Base and integration have none in any of the four styles; the head has at least one in all four. The shorter names pack the side molecules under the step, over the badge. At R6 the covered part is the "x2" itself.
  - irinotecan_live T3: new in this picture, because the automatic style changed from bands to spine. The defect class is already on integration: its irinotecan spine picture had two such labels, both gone now.
  - lipid-a tags: already on integration, where they overlap by 38 %.
- urea: no step, transport or link changed place between integration and head. The rise comes from CPS1 complex + protein becoming one node, wrapper complexes showing gene symbols, and the style choice changing from bands to cell. Like for like the cell style improves (13 -> 11) and bands gets worse (9 -> 11). "Steps that the integration put in one default place now sit in the places the paper states" is false.
- lipid-a: most of the new crossings are the GcvB/(p)ppGpp links, which now end on the catalyst nodes LpxC/LpxA instead of on separate copies (brief part B). "T1-T3 now cross between leaflets" is not the cause.
- "T1, T2, T3 run through their labels" is wrong. Only T3 does.

These causes are legitimate, but they are not the ones that were accepted. Needed:
1. Correct RESULT.
2. The coordinator accepts 12 for irinotecan_live and the real causes for urea and lipid-a.
3. The urea badges are either fixed (keep the side-molecule row clear of the badge rectangle that `render.py` ~1954 already computes) or accepted in writing. Re-check them on the merged tree, since OQ-60 and OQ-61 change that layout.

**[nit]** N1. `drawing_model.py:880-881`: the `_ends` docstring still says an undrawn end "takes its partner's place". Round 4 removed that.
**[nit]** N2. `drawing_model.py:611`: "which the gap resolver made from a database" is also written for a state synthesised on the default with no marker. None in the 14.
**[nit]** N3. `drawing_model.py:424-432`: `_gap_made` finds "default" in the free text of `uncertainty`. `support == "unsupported"` is sturdier.
**[nit]** N4. `sbml.py:482-494`: `groups` / `members` are still dead code (review 2 named it).
**[nit]** N5. artemisinin R1 and R8 are placed in "Artemisia annua cell line" (`shared`). The rows' evidence is a measurement sample, not a compartment. Put it in the open questions.

## Review-2 items, checked in code, tests and output

- **N1 fixed.** On irinotecan and irinotecan_live, ketoconazole, lopinavir, ritonavir and sorafenib are in `c_location_not_stated` in the SBML, with `placeBasis side="source" basis="not_stated"` on the link. Both PNGs draw them as not stated, none in liver. The tests fail on 774a0c4b for the right reason (3 failed).
- **N2 fixed.** Gap-default rows give no evidence. The tests fail on 246df4b7 (2 failed, control passed). The test rows have the shape the gap resolver really writes.
- **N3** not fixed, by design. Agreed.
- **N4** half fixed, see S3.
- **N5 fixed.** The transporter basis is in the SBML. The value it labels is wrong, see B1.
- **N6** see S4.

## Checked and found sound

- One model: step, link and transport places and bases from the drawing resolver equal those from the SBML resolver on all 14 saved payloads.
- Total errors, integration -> OQ-50, none higher: artemisinin 74->9, biotin 15->10, irinotecan 39->2, irinotecan_live 22->2, urea 30->25, ceramide 30->10, chlorophyll 74->39, coenzyme-a 19->9, ent-item6 14->10, enterobactin 16->11, furochromone 68->8, lipid-a 24->11, menaquinone 16->13, sour-taste 2->2. `drawing_vs_sbml` is 0 on all (subject to S1).
- Chlorophyll 29 vs 31: no defect. All 31 link rows are drawn (int_1 to int_31), plus 3 step regulators = 34, the same as integration. 29 is the number of catalysis lines. The default view hides links above 12 by design.
- `ENZYME_PLACE_STEPS` is empty, has one reader, and a test guards it.
- Edited existing tests: 12 files. I read each edit. They follow the brief (one name for "not stated", no empty compartments, the paper's name shown, one entity per name, no first-state fallback) and carry the old value in a comment. `test_gap_resolver_lineage.py` is OQ-12's edit, not OQ-50's. Two of OQ-50's own tests changed in f8e3864f; they encoded the borrowed place review 2 rejected.
- Golden-seam files untouched. No cache, `.env` or quarantine file in the diff.
- Biology code: `curation/` (3 files) and `pwml/ir.py` are in the diff only through the held OQ-12 branch in the base (4e3f98db). No OQ-50 commit touches them, and nothing under `pipeline/`, `mapping/`, `rag/` or `llm/prompts/` changed.
- OQ-70b merge notes: checked against a0ab5d35 and correct. Use `res.interactions[j]`, never `default_place`.

## Merge conditions

1. Trial merge with integration conflicts in `final_payload_stages.py`, `diagram/render.py` and `drawing_model.py`. With OQ-70b it also conflicts in `output_checks.py`, `test_vis30_sbml_export.py` and `test_vision_checks.py`.
2. This branch predates OQ-60/61, so its drawings have none of integration's source marks (on urea, integration prints "added from Rhea" 58 times and "not completed" 25 times; this branch 0). The merge must keep them.
3. Integration's `render.py` reads `place_is_default` on states, which OQ-50 does not write. Rewire it to the state's `place_basis` (needs S3).
4. Re-run the kit on all 14 pathways on the merged tree, and compare crossings, backward arrows, covered labels and transporter places with integration.
5. Merge together with OQ-12's fixture re-record (2 known eq-default failures).

## Not checked

- No pytest run by me. Latest green log: `OQ-50-g8` on f8e3864f, 1062 passed, 1 skipped. f6 and s4 (SMOKE at the head) do not exist yet and are needed before merge.
- No head kit for ten pathways (see top). Their error totals are from 774a0c4b.
- Covered labels were measured only on the four pathways of S4. On enterobactin ("same as I5" tag) and sour-taste ("cell boundary" label) I saw overlaps that I did not compare with integration.
- Whether the papers support the places in the payloads.
