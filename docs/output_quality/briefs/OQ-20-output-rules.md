# OQ-20 (Sonnet, high effort): PathWhiz format rules are filtering our drawing and SBML

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Findings F7 and F8 and design C in
`docs/output_quality/PLAN.md`.
Worktree `C:/t/oq/OQ-20`, branch `oq/OQ-20-output-rules`, cut after wave A is merged.
Scratch `C:/t/vis-runs/scratch/oq/OQ-20/`.

## Defect

Things the paper states never reach the drawing or the SBML, because a rule written for the PathWhiz file format
removed them on the way:

1. **Regulation.** Biotin Stage 1 has "BirA represses the biotin operon". The final payload has no interactions, no
   BirA and no operon.
2. **Proteins with no database identifier**, and every step that needs one.
3. **Proteins the paper names but assigns to no step.** Irinotecan names P-gp, BCRP, MRP2, OATP1B1, OATP1B3 and
   OATP2B1. All six are gone, and the removal report does not list them.
4. **Single enzymes shown as complexes.** "BioW complex", "ADS complex", "iNOS complex" are single proteins. The
   legend calls every enzyme a "complex".
5. A placeholder protein named "Unknown" sits in the entity list.

## Cause (confirm each first; "verified" and "scout" say who looked)

- Verified: `src/t2pw/vision/generate.py` `_kept`. The drawing and the SBML are built from
  `quarantine_and_close(view, strict_db=True, mode=<default export mode>)`. Its docstring: "SBML, SBGN and KGML show
  exactly the reactions PWML shows".
- Scout: `src/t2pw/pipeline/strict_quarantine.py`, about 761-770: under strict mode a protein without an external
  identity is not representable (`protein_missing_external_identity`); about 3840-3846: an interaction with such a
  participant is dropped and stored under `withheld_interactions`; `_prune_entities` (about 2248-2305) then removes
  entities with no remaining reference. Evidence: the biotin run's `quarantine_report.json`, `interactions[0]`.
- Note: the saved runs were frozen in strict mode, so `final_mapped.json` is already missing these rows before
  `_kept` runs. Find where each lost row can still be recovered from a saved run (`withheld_interactions`,
  `quarantine_report.json`, `removed_entity_report.json`, `merged_payload.json`) and where the live pipeline has it
  before the freeze. `src/t2pw/vision/payload.py` (`big_from_run`, `build_big_payload`) is the code that assembles
  the drawing's input from a run directory; read it first.
- Verified: `drop_process_orphan_proteins` in `src/t2pw/pipeline/process_normalizer.py` (about line 2199) drops a
  protein no surviving process references. Scout: it records only a count.
- Scout: `_wrapper_complex_name` in `src/t2pw/mapping/map_ids.py` (about 69-75) appends " complex" and marks the row
  `"generated": True, "generation_reason": "single_protein_pathwhiz_wrapper"`. The "Unknown" protein is PathBank id
  9659 (`src/t2pw/pipeline/entity_identity.py`, about 9-12).
- Verified: `src/t2pw/pipeline/export_mode.py` has a research mode beside the strict one. Find out what it relaxes
  and whether it already is the lighter rule set this task needs.

## Required behaviour

The PWML exporter keeps every rule it has. Our two deliverables get their own rule set:

1. **Kept even without a database identifier:** proteins, the steps they catalyse or carry, and regulation links.
   An entity with no identifier is marked "no database id" in the output model, so the drawing and the SBML can show
   that and write no identity annotation for it.
2. **Regulation the paper states reaches the output model**, including links whose target is a gene or operon.
3. **`mentioned_not_placed`:** entities the paper names with no step are kept in a payload list of that name, each
   with its evidence quote and the reason it has no step. `drop_process_orphan_proteins` records what it drops there
   instead of only counting. (Task OQ-30 makes extraction fill the same list directly; use the same key and shape:
   read its brief.) They are not drawn as nodes; OQ-60 lists them under the legend.
4. **A generated single-protein wrapper is shown as its protein.** In the output model, a complex row marked
   `single_protein_pathwhiz_wrapper` is the protein it wraps, under the protein's own name. The payload row is not
   changed, so PWML is unaffected.
5. **The "Unknown" placeholder never appears** in the drawing or the SBML.
6. Still removed, as now: rows the paper contradicts, rows marked out of scope, a step with an empty side.
7. The drawing and the SBML still come from one and the same filtered payload.

Prefer selecting an existing mode over writing a new filter. If research mode already keeps what items 1 and 2
need, use it for the output path and list exactly what else it lets through.

## Check

- `tests/test_oq_20_*.py`: an unidentified protein and its step survive to the drawing model and the SBML; a
  regulation link with an unidentified regulator survives; an orphan protein lands in `mentioned_not_placed`; a
  wrapper complex is shown as its protein; PWML export of the same payload is byte-identical before and after.
- Replay the four study runs. Report per pathway what now appears that did not: regulation links, proteins,
  `mentioned_not_placed` entries. Biotin should regain BirA's repression if it is recoverable from the saved run; if
  it is not, say exactly why and that the live run (OQ-80) will show it.
- Tests that pin "SBML shows exactly what PWML shows" encode the old rule. Update only those assertions and list
  each one.
- The golden-seam tests must pass untouched: they are about PWML.

## Boundary

`src/t2pw/vision/generate.py`, `src/t2pw/vision/payload.py`, `src/t2pw/vision/drawing_model.py` (entity kinds and
the wrapper rule only), `src/t2pw/clean_model/builder.py` (the same wrapper and "no database id" rule only),
`src/t2pw/pipeline/process_normalizer.py` (`drop_process_orphan_proteins` only),
`src/t2pw/pipeline/strict_quarantine.py` only if a mode switch cannot do it, and then additively. `tests/test_oq_20_*.py`.

## Not yours

How things are placed or merged (OQ-50). How the new items look (OQ-60, OQ-70).

## Added 2026-12-09 (product owner approved; binding like the rest of this brief)

Evidence: the live irinotecan run of 2026-12-09 on `oq/integration` @ `04f31ffc`,
`C:/t/vis-runs/show1209-out/legs/irinotecan/2026-12-09_1224/papers/PMC13246723/strict`. Add it to your replay check.

- **A second removal path.** In that run Stage 1 names 12 proteins and attaches the six transporters
  (P-glycoprotein, BCRP, MRP2, OATP1B1, OATP1B3, OATP2B1) to no transport. They are not removed by
  `drop_process_orphan_proteins` alone: `removed_entity_report.json` lists them at stage
  `pre_export_strict_quarantine` with reason `degree_zero_after_quarantine`. Item 3 must hold for every path that
  removes an unconnected named protein: trace both, and make each one feed `mentioned_not_placed` for the output
  path. PWML export stays byte-identical.
- **Product owner direction on such proteins:** they are shown as implicated, that is named by the paper and
  assigned to no step. The pipeline never attaches one to a transport or reaction the paper does not attach it to
  (the paper only says these six are "implicated"). Each `mentioned_not_placed` entry therefore carries, beside its
  evidence quote, the entity kind and the role word the paper uses when it gives one ("transporter"), so that OQ-60
  can list transporters as "implicated transporters" and not as a bare name.
- Check, on that run: all six are in `mentioned_not_placed` with a quote; none is on a transport.
