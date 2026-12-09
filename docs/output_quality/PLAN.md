# Output Quality track (OQ): plan

Written 2026-12-08. Owner: the product owner (PO). Run by the orchestrator in `ORCHESTRATOR-PROMPT.md`.
Rules for every agent: `RULES.md`. One brief per task: `briefs/`. Live state: `LEDGER.md`.

## 1. Goal

Give T2PW a paper. It returns:

1. a pathway diagram from our own renderer that is complete and correct: every substrate, product, cofactor,
   by-product, enzyme, transporter, location and direction;
2. an SBML file that matches that diagram exactly and is just as complete.

Today's output falls short. This plan lists every cause found, the fix for each, and how we prove the result.

## 2. Decisions (PO, in chat, 2026-12-08)

| id | decision |
|---|---|
| D-OQ1 | Cofactors, by-products and stoichiometry the paper does not state may be added from a curated database record, labelled with source and accession and drawn distinctly. An LLM never writes an equation. |
| D-OQ2 | The work runs on its own track and branch (`oq/integration`). Biology code may change. |
| D-OQ3 | Regulation links are drawn by default when a pathway has 12 or fewer; above that, hidden behind the count and toggle. |
| D-OQ4 | Any code, prompt, rule or design may be changed if correct output needs it. |

The threshold of 12 in D-OQ3 is the planner's reading of "when the pathway has few such links". Change it in one place
(`REG_DEFAULT_MAX` in the renderer) if the PO wants another number.

## 3. What was examined

Four pathways delivered on 2026-12-05 (`C:/t/vis-runs/out/final-1205b/`), each traced from paper text through
`stage1_payload.json`, `merged_payload.json`, `final_mapped.json` to the drawing and the SBML: biotin (S. aureus),
irinotecan (human PBPK), urea cycle (NAFLD review), artemisinin (A. annua). Run directories are in `RULES.md` section 4.

Not examined: ifn_lambda (timed out twice), jak_stat (refused as a multi-pathway review), the nine older showcase
pathways beyond their use as a regression set.

"Verified" below means the planner read the code or data. "Scout" means a Haiku scout reported it with a line
reference that the planner did not re-read. Every brief repeats which is which, and every worker confirms the cause
before changing anything.

## 4. Findings

### F1. Cofactors and by-products cannot appear

- The papers do not state them. The biotin paper never names ATP, alanine or CO2 for a step (verified by grep of the
  paper text). All nine final biotin reactions are "A => B".
- The Stage 1 prompt forbids anything unstated: "Extract ONLY verbatim mentions from the text. No guessing."
  (`src/t2pw/llm/prompts/pwml_system.txt:72`, scout).
- Nothing downstream adds them. The stoichiometry agent is off (`USE_STOICH_AGENT = False`,
  `src/t2pw/service/defaults.py`, verified) and it uses live KEGG, which decision D-W14 rejected on licence grounds.
- `rhea_by_ec` already fetches Rhea equations and keeps only the ids (`src/t2pw/clean_model/fill/sources.py:200`,
  verified).
- The reaction schema has no field for stoichiometry or reversibility. The SBML says so about itself: every file
  carries `directionStated="0"` and `stoichiometryStated="0"` (verified in the four SBML files).

### F2. Every step arrives two to four times

- The paper is cut into chunks of 10,000 words with 1,600 overlap (`CHUNK_SIZE`, `CHUNK_OVERLAP`, verified). Each
  chunk is extracted with no view of the others (`pipeline.py:2783-2790`, scout).
- Chunks are merged by identical JSON (`_extend_unique`, `pipeline.py:3277-3286`, scout). Any difference in name,
  evidence or state makes a new row.
- Later dedup keys on exact spelling of inputs, outputs and state (`process_normalizer.py:4226-4232`, scout).
- Result: the urea cycle holds three copies of the cycle under three state names; biotin holds four copies of one
  import; the drawing shows "x2 in data" and "same as T2" badges.

### F3. The worst copy of a step survives beside the best

- Urea: "arginine => fumarate (ASL)" and "citrulline => arginine (ASS1)" sit beside the correct
  "citrulline + aspartate + ATP => argininosuccinate + AMP + PPi" and "argininosuccinate => arginine + fumarate".
- Urea: one CPS1 copy outputs "ADP + AMP", which no source supports.
- Merging unions the enzyme lists of copies (`service/final_payload_merge.py:591-621`, scout). The urea "OTC
  reaction" ends with OTC and CPS1 as catalysts. Where CPS1 came from was not traced.

### F4. Biotin is named "glycogen"

- `data/pathwhiz_id_db.json` compound id 20 is named "glycogen" with empty ids, while the HMDB, KEGG and ChEBI index
  entries for biotin point at id 20 (verified: 1 inconsistent record of 55).
- The resolver overwrites the paper's name from that file with no check
  (`src/t2pw/pwml/compound_resolution.py:296-320`, verified; the old name is kept in `raw_name`).

### F5. Abbreviations keep a wrong mapping

- A short-name hit is kept unless the paper's full name positively selects another record
  (`mapping/map_ids.py:7748-7847`, scout). "DHAA" keeps dehydroascorbic acid ids although the paper spells out
  dihydroartemisinic acid. Earlier, "MK" kept MK-571's ids.

### F6. Transporters are deleted

- Transporter rows have no `role`. The shared helper defaults a missing role to "catalyst"
  (`mapping/map_ids.py:7997`, verified). The transporter check accepts only transporter words
  (`map_ids.py:9674-9688`, verified), so the row is quarantined as `declared_role_is_not_a_transporter_claim` and the
  protein is later pruned as unused. BioY is lost this way.
- Irinotecan: Stage 1 names six transporters as proteins and attaches none to a transport. The paper only says they
  are "implicated" (verified in the paper text).

### F7. Named proteins vanish without a record

- A protein no surviving step references is dropped (`drop_process_orphan_proteins`,
  `pipeline/process_normalizer.py:2199`, verified). The drop is counted but the names are not in
  `removed_entity_report.json` (scout). Irinotecan loses P-gp, BCRP, MRP2, OATP1B1, OATP1B3 and OATP2B1.

### F8. PathWhiz format rules filter our two deliverables

- The drawing and the SBML are built from what the PWML strict quarantine keeps (`vision/generate.py` `_kept`,
  verified: "SBML, SBGN and KGML show exactly the reactions PWML shows").
- Strict mode drops an interaction when a participant has no database id (`strict_quarantine.py:761-770`,
  `3840-3846`, scout). Biotin loses "BirA represses the biotin operon", then BirA and both operon rows.
- Single enzymes are wrapped as "<name> complex" because PathWhiz wants a complex
  (`map_ids.py:69-75`, scout). The drawing shows the wrapper as a complex hexagon.
- A placeholder protein named "Unknown" (PathBank id 9659) sits in the entity list (scout).

### F9. Places are wrong or defaulted

- The audit adds `subcellular_location: "cell"` to every state that has none, at confidence 0.7
  (`curation/audit_json_llm.py:1156`, verified). The accept threshold for that kind of add is 0.70
  (`curation/apply_audit_patch.py`, verified). Blood, bile, gut lumen and a state named "extracellular" become "cell".
- Three names for one place do not merge when one lacks a cell type (`final_payload_merge.py:322-446`, scout).
  The urea drawing has a second, untyped "cell" box that repeats the cycle.
- Stage 1 leaves a reaction's state empty unless that sentence states it, and no step passes the paper's overall
  setting down to the reactions (scout).

### F10. The drawing and the SBML disagree

- Place of a step with no stated state: the drawing uses the first state in the list
  (`vision/drawing_model.py` `state()`, verified); the SBML uses "unspecified location"
  (`clean_model/export/sbml.py:339-358`, scout).
- The drawing ignores `element_locations` and puts each molecule in its step's box (scout). The SBML uses
  `element_locations`. Irinotecan: one drawn box is five SBML species.
- Identity: the drawing merges rows by shared id and by synonym (`drawing_model.py:115-215`, scout). The SBML keys
  an entity on kind and exact name (`sbml.py:244-260`, verified). Biotin's SBML holds both "dethibiotin" and
  "dethiobiotin".
- Regulation is in the SBML only as a `t2pw:interaction` annotation, not as a modifier (scout).
- No test or check compares the drawn nodes with the payload or with the SBML species (two scouts, independently).
  `selfcheck.py` is called only from tests, never when generating.

### F11. The drawing leaves things out

- Stoichiometry, EC numbers and gene names are never read (scout).
- A modifier whose role is not catalyst or enzyme is counted and dropped
  (`drawing_model.py:322-324`, verified: `modifiers_not_drawn`).
- Identical transports are always drawn separately; only reactions merge (`render.py:288-306`, `344-379`, verified
  for reactions, scout for transports).
- A reversible step and a backward step draw the same way (scout). A closed cycle is never drawn as a ring.
- Regulation is hidden by default (`hide_regulation`, verified).

### F12. Cost and model

- Every LLM stage of these runs used `deepseek/deepseek-v4-flash` (verified in `LEG_TRACE.jsonl`).
- A run takes 16 to 46 minutes; the audit loop alone takes 11 to 22 of them (verified).

## 5. Design

Three ideas carry most of the plan.

**A. Anchor every reaction to Rhea.** Rhea is curated, balanced, ChEBI-based and CC BY 4.0. For each extracted
step, find the Rhea reaction that has the paper's main substrate and main product on opposite sides and fits the
enzyme. On a match:

- the full participant list and stoichiometry come from Rhea, labelled `db` with the Rhea id (D-OQ1);
- the direction is the paper's (substrate on the left); reversibility stays "not stated" unless the paper states it;
- two steps with the same anchor in the same place are one step (fixes F2);
- a lumped step is replaced by its stated constituent steps, and a variant that contradicts its anchor is flagged
  (fixes F3);
- an enzyme whose record does not carry that reaction is flagged, not drawn as a co-catalyst (fixes F3).

No match is a valid result. The step stays as the paper states it, labelled "not anchored", and nothing is added.

**B. One resolved model for both outputs.** Identity and place are decided once, upstream, with a label saying
how. The drawing and the SBML read that answer and compute no fallback of their own (fixes F10). New payload stages
are pure functions on the payload, registered in one list, so the live pipeline and a replay of a saved run execute
the same code.

**C. Our deliverables stop inheriting PathWhiz format rules.** The drawing and SBML are built from the final payload
under rules that fit SBML: an unidentified protein is kept and marked, regulation is kept, a single enzyme is a
protein. The PWML exporter keeps its own strict rules for itself (fixes F8).

Stage 1 stays "paper-stated only". That keeps a clean line: Stage 1 reports the paper, the database stage completes it.

## 6. Tasks

Each task has a brief in `briefs/`. "Files" is the boundary. Model routing follows the PO rule: code Sonnet, reads and
test runs Haiku, reviews and biology judgement Opus.

### Wave 0: measuring stick and setup

| id | task | fixes | files | model |
|---|---|---|---|---|
| OQ-01 | Finish the VIS-46 gate (suite on `vis/vis46-empty-comp-glyphs-1205`) and merge it into `oq/integration` | page-size SBML glyphs for empty compartments | none (gate and merge) | Haiku runner |
| OQ-00a | Check kit: draw the four pathways from a saved run, export SBML, run three diffs and the invariants, score against a reference | F10 (no check exists) | new `src/t2pw/vision/checks/output_checks.py`, `C:/t/vis-runs/oqkit/`, tests | Sonnet |
| OQ-00b | Reference answers for the four pathways, written from the paper text and Rhea, independent of our pipeline | acceptance | new `docs/output_quality/reference/<slug>.json` | Opus, second Opus reviews |
| OQ-02 | Stage seam: one ordered list of output stages, called by the pipeline before the freeze and by the kit on a saved run | design B | new `src/t2pw/service/final_payload_stages.py`, one hook in `service/final_payload.py` | Sonnet |

### Wave A: surgical fixes (parallel, disjoint files)

| id | task | fixes | files | model |
|---|---|---|---|---|
| OQ-10 | Transport actors default to role "transporter" | F6 | `mapping/map_ids.py` | Sonnet |
| OQ-11 | Repair index row 20; never rename an entity to a name the paper's name is not a synonym of; consistency test for the index | F4 | `pwml/compound_resolution.py`, `pwml/name_index.py`, `data/pathwhiz_id_db.json` | Sonnet |
| OQ-12 | Stop turning tissues, fluids and "extracellular" into "cell"; mark any default place as a default | F9 | `curation/audit_json_llm.py`, `curation/apply_audit_patch.py` | Sonnet |
| OQ-13 | Draw non-catalyst modifiers; merge identical transports; regulation shown by default up to 12 links | F11, D-OQ3 | `vision/drawing_model.py`, `vision/diagram/render.py`, `vision/diagram/selfcheck.py` | Sonnet |
| OQ-14 | Abbreviation mapping: a full name stated in the paper decides; an unconfirmed short-name hit is dropped | F5 | `mapping/map_ids.py` (the `_apply_full_name` block only), `mapping/compound_confirm.py` | Sonnet |
| OQ-30 | Extraction: whole paper in one call; schema and prompt for stated stoichiometry, reversibility, per-transport transporter, pathway-level place, one name per entity | F1, F2, F6, F9 | `service/defaults.py`, `pipeline/pipeline.py` (chunking only), `llm/prompts/pwml_system.txt`, `schema.py` | Sonnet |

OQ-10 and OQ-14 both edit `mapping/map_ids.py` in different functions. They run in parallel; the orchestrator merges
OQ-10 first and OQ-14 rebases.

### Wave B: the main levers

| id | task | fixes | files | model |
|---|---|---|---|---|
| OQ-40 | Rhea anchoring and completion stage | F1 | new `service/final_payload_reactions.py`, `clean_model/fill/sources.py` (Rhea functions), register in the seam | Sonnet, high effort |
| OQ-41 | Consolidation stage: one step per anchor and place, lumped steps replaced, contradicting variants and unsupported enzymes flagged | F2, F3 | `service/final_payload_reactions.py`, `service/final_payload_merge.py` | Sonnet, high effort |
| OQ-20 | Build the drawing and SBML from the final payload under output rules, not PWML strict quarantine; keep regulation, unidentified proteins and a "mentioned, not placed" list; a single enzyme is a protein | F7, F8 | `vision/generate.py`, `vision/drawing_model.py` (entity kinds only), `pipeline/process_normalizer.py` (record names in `drop_process_orphan_proteins`) | Sonnet |
| OQ-50 | One resolved model: one identity rule and one place rule shared by the drawing and the SBML; states that name one place merge | F9, F10 | `vision/locations.py`, `vision/drawing_model.py`, `clean_model/builder.py`, `clean_model/export/sbml.py`, `service/final_payload_merge.py` (states only) | Sonnet, high effort |

OQ-41 follows OQ-40 (same file, same worker). OQ-50 starts after OQ-13 and OQ-20 merge, because all three touch
`drawing_model.py`.

### Wave C: finish the two renderers

| id | task | fixes | files | model |
|---|---|---|---|---|
| OQ-42 | Compartment gaps: a molecule made in one place and used in another with no transport gets an inferred transport, labelled | F9 (open cycle) | `service/final_payload_reactions.py` or a new sibling stage | Sonnet |
| OQ-60 | Drawing: stoichiometry, a distinct reversible arrow, a mark for database-added molecules, enzyme label from the paper's name or gene symbol, "not anchored" and "not stated" marks | F11, D-OQ1 | `vision/diagram/render.py`, `vision/diagram/diagram.css`, `vision/diagram/selfcheck.py` | Sonnet |
| OQ-70 | SBML: stoichiometry and its source, regulators as modifiers with inhibitor and activator terms, transporter modifiers, provenance annotation for database-added species | F10, D-OQ1 | `clean_model/export/sbml.py`, `clean_model/export/sbml_layout.py`, `clean_model/model.py` | Sonnet |
| OQ-61 | Draw a closed cycle as a ring; used for a pathway only when its layout score is no worse | F11 | `vision/diagram/render.py` | Sonnet |

### Wave D: prove it

| id | task | model |
|---|---|---|
| OQ-80 | Four live runs with everything merged, one at a time; draw, export, check, score | Haiku runner, owned by the orchestrator |
| OQ-81 | Independent assessment of each pathway's drawing and SBML against the paper and the reference | Opus, fresh |
| OQ-82 | Morning report for the PO | orchestrator |

### Not in this night

- Speed (F12). Measure only: record time per stage in the morning report. The audit loop is revisited once OQ-30 and
  OQ-41 remove what it compensates for.
- A switch of the default extraction model. OQ-30 runs a small A/B on Stage 1 only and reports numbers; the PO decides.
- ifn_lambda and jak_stat.

## 7. Order and dependencies

```
OQ-01 ─┐
OQ-00a ─┼─ baseline outputs "oq-base" ──────────────────────────────┐
OQ-00b ─┘                                                           │
OQ-02 ── OQ-40 ── OQ-41 ── OQ-42 ──────────────────────────────┐    │
OQ-10, OQ-11, OQ-12, OQ-14 ── (wave A gate) ───────────────────┤    │
OQ-13 ──┐                                                      ├── integration gate ── OQ-80 ── OQ-81 ── OQ-82
OQ-20 ──┴─ OQ-50 ── OQ-60, OQ-70 ── OQ-61 ─────────────────────┤
OQ-30 ── Stage-1-only check ───────────────────────────────────┘
```

Everything after Stage 1 is developed and checked by replaying the four saved runs through the stage seam. That
needs no LLM and takes minutes. Only OQ-30 and OQ-80 make LLM calls.

## 8. How we know it is right

A pathway passes when all of these hold. The check kit (OQ-00a) computes them; none is a judgement call.

1. **Reference score.** Against `reference/<slug>.json`:
   - paper-stated content (main participants, enzymes, transporters, places, regulation): recall 100%, zero wrong;
   - completion (cofactors, by-products, stoichiometry): every step either equals the reference equation or is
     labelled "not anchored"; zero wrong added participants;
   - nothing on the reference's `must_not_appear` list appears.
2. **Payload vs drawing: zero difference.** Every process and participant in the output model is drawn or is on the
   drawing's named hidden list; every drawn node is in the model.
3. **Drawing vs SBML: zero difference.** Same reactions, same participants per reaction with the same role, same
   place per participant, same regulators.
4. **Names.** Every displayed name is the paper's own name for the thing or a synonym of its mapped record.
5. **No duplicates.** No two entities share a verified id; no two steps share an anchor and a place, or sides and a
   place.
6. **Balance.** Every anchored step is element-balanced by ChEBI formulas where both sides have formulas, or says
   why not.
7. **Places.** Every transport joins two different places; no molecule is produced in one place and consumed in
   another without a transport; every place label is stated, database-backed or marked as a default.
8. **Valid SBML.** libsbml reports 0 errors and a second reader loads the file.
9. **No regression.** On the nine showcase pathways, no drawing is worse on crossings, backward arrows, overlaps or
   selfcheck, unless a written reason is accepted by the Opus reviewer.
10. **Stable.** Two replays of one saved run give byte-identical output. For live runs, the consolidated step list of
    two runs of one paper is the same.
11. **Independent review.** A fresh Opus reads each drawing against the paper and the reference and finds nothing
    wrong or missing.

The honest limit: where the paper and the databases are both silent, the correct output says "not stated".

## 9. Risks

| risk | how the plan handles it |
|---|---|
| Rhea ids are charged forms (ATP(4-), biotin anion); our ids are often the neutral form, so id matching misses | OQ-40 matches on a ChEBI family (conjugate acids and bases, tautomers) and reports the anchor rate before building further |
| An organism's enzyme has no UniProt accession (38.6% of proteins have none) | OQ-40 falls back to Rhea text search by enzyme name plus compound match; an LLM may pick only among returned candidates |
| A wrong anchor adds wrong cofactors with false authority | Anchor needs substrate and product on opposite sides AND an enzyme fit; anything less is "not anchored". Zero wrong additions is a hard gate |
| New stages change PWML content and break golden tests | Stages are no-ops without their data; golden-seam tests must pass unchanged. If they cannot, the stage flag defaults off in code and is switched on in the server environment and the kit, and the report says so |
| One night is short | Nothing is dropped (PO, 2026-12-08: "we doing it all"). The schedule slides and the orchestrator keeps going until every task is merged. Gates do not bend: a task that fails review is fixed and re-reviewed, never merged half-checked |
| Parallel workers collide in `drawing_model.py`, `map_ids.py`, `render.py` | Boundaries and merge order in section 6 |

## 10. Records

| what | where |
|---|---|
| task record, dead ends, open questions | `docs/output_quality/results/<ID>.md` |
| live state | one row per event in `docs/output_quality/LEDGER.md` |
| test reports, check output, before and after | `docs/output_quality/evidence/<ID>/` |
| pictures and SBML for the PO | `C:/t/vis-runs/out/oq-1209/` |
| morning report | `docs/output_quality/REPORT-2026-12-09.md` |
