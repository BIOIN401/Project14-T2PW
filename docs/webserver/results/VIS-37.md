# VIS-37: payload-first outputs (design note)

Status: design only (R2-4). Tree `vis/vis37-payload-first-1204` @ b60a487b. Scout map: `C:/t/vis-runs/scratch/sm-r2/vis37/SCOUT.md`.
Probes: `C:/t/vis-runs/scratch/sm-r2/vis37/shape_probe.py`, `parity_probe.py` (read-only).

## Goal
PO ruling (SM-R2 addendum, 2026-12-04): one final payload, as filled out as possible, feeds every format. The drawing is
built from it directly, with no pathway or DB ids. SBML carries that drawing. PWML is one optional exporter, and a PWML
refusal must not block any other format.

## Finding
- The pipeline already does its part. `final_mapped.json` is the fullest payload. `batch/driver.py:1872` writes it on
  every path, PWML failure included (biotin has it, 19 keys), and `vision/payload.big_from_run` reads only that file.
  **No change under `src/t2pw/pipeline/`, `service/` or `batch/` is needed.** The batch golden seam
  (`test_batch_driver_seam_golden.py:78,294,304`) stays untouched.
- The coupling is in `vision/`:
  - `generate.py:209` puts every format behind `pwml()`.
  - svg/html draw from the PWML IR (`render.build`).
  - `serve._child` (`serve.py:139-148`) loops pwml first and writes a scope-wide `.refused` on the first refusal.
  - `web_routes.run_dir_of` only serves released runs, and `result.html:45` shows the panel only when a PWML download exists.
- `render.build` reads a small part of the IR: entity key/name/class/ids, states, locations, cell types, reactions,
  transports, interactions and the pathway name. It reads no coordinates. The IR keys entities by `ir._norm(name)` in
  payload order (`_dedupe_named_rows`), and an IR-shaped dict is easy to build from the payload.
- Parity probe: a naive name-keyed adapter versus each pathway's own `pwml_ir.json`, on the fields `render.build` reads.
  - It matches on 6 of the 9: lipid-a, chlorophyll, coenzyme-a, enterobactin, sour-taste and ent-item6.
  - It differs on 3: menaquinone, ceramide and furochromone.
  - Every difference comes from one of four IR resolution rules:
    1. Participant names resolve through entity aliases ("demethylmenaquinone" -> DMK, "serine" -> L-serine).
    2. States match without regard to case ("Lysosome state").
    3. A reaction with no state gets the default state, or `__auto_state__` when the payload has no states.
    4. An enzyme stated as a protein gets a generated "X complex".

## Design per phase
**Phase 1a: biotin draws, and nothing on the 9 changes.**
- New `src/t2pw/vision/drawing_model.py: from_payload(kept, pathway_name) -> (dm, report)`. It builds `render.build`'s
  input from the quarantine-kept payload (the same `kept()` that SBML/KGML/SBGN use). Entities are keyed `cmp_N/prot_N/pc_N` in
  payload order, grouped by `pwml.ir._norm` (imported, not changed). Participant names resolve by name, then by alias.
  - Same-name rows: the first row survives, as in the IR. Later rows fold into it. Each fold is listed in
    `report["merged_named_rows"]` and in `dup_rows` on the survivor. `render.build.inst` shows a fold as a node note
    ("N rows in data share this name"), the way it already does for duplicate steps (`J.merge_note`). The 9 have no such
    rows, because the IR refuses them, so their bytes do not change.
  - The drawing still makes one node per (entity, compartment). Side-molecule and enzyme copies follow the existing `inst` rules.
  - The pathway name comes from `service.final_payload.effective_pathway_name(kept, opts.get("pathway_name", "Generated Pathway"))`,
    as `run_pwml_export` does.
  - A reaction or transport carries `payload_index`. `render` ignores it, and Phase 2 uses it.
- `generate.generate` changes per format:
  - `pwml`: unchanged, and still raises `GenerateError` on refusal.
  - `sbml`/`kgml`: `kept()` only, with no `pwml()` call.
  - `sbgn`: `ir` is passed only when `pwml()` exported; otherwise `ir=None` (`export_sbgn` supports that).
  - `svg`/`html`: the IR when `pwml()` exported (bytes unchanged), else `from_payload(kept())`.
  - A quarantine refusal of the whole view still raises for every format except json.
  - Cache keys stay the same: the drawing source is a pure function of the view and the controls already in the key.
- `serve._child` collects per-format refusals:
  - If every format refuses, it writes `<slug>.refused` and exits 2, as today. This keeps
    `test_child_remembers_only_a_genuine_export_refusal` unedited.
  - Otherwise it writes `<slug>.<fmt>.refused` for each refusing format and exits 0.
  - `run_generate.cached()` checks both markers.
  - `CACHE_VERSION` goes to "2", so the old scope-wide `.refused` markers for PWML-refused views are dropped.
  - Biotin's message (`PWML export failed: PWML_IR_DUPLICATE_NAMED_ROW ...`) has to be classed as genuine: add that
    prefix to `_GENUINE` if the child reports it as an error.
- Web:
  - `web_routes.run_dir_of` also accepts a run whose result is `stage == "pwml_export"` failure, with `final_mapped.json`
    present. The Stage-3 gate has already passed on such a run. This is Open question 1.
  - The panel lists each format and shows the per-format refusal next to PWML.
  - `result.html:45` shows the panel when `vision` is available, not only when a PWML download exists.

**Phase 1b: one drawing source, the adapter.** Port the four IR rules into `drawing_model.py`. Acceptance: for all 9,
the projection `render.build` reads from `from_payload(kept())` equals the one from `generate`'s own `_export_pwml` IR
(not the show-dir file). That makes the SVG/HTML byte-identical. Only then does svg/html stop calling `pwml()` and drop
the IR branch. If a pathway cannot be matched, stop and report; do not accept a drawing diff (Open question 2).

**Phase 2: SBML Layout + Render.**
- Coordinates come from the renderer's own choice: `diagram._draw(dm)` -> `(style, svg, m, lay)`. A new read-only
  `render.geometry(m, lay)` returns node boxes, compartment boxes and the `route_edges` polylines that `draw_view` draws.
  The SVG bytes must not change.
- New `clean_model/export/sbml_layout.py` emits `layout:listOfLayouts`: compartment, species, reaction,
  speciesReference and text glyphs, with curves as LineSegments. It also emits one local `render:renderInformation`,
  with styles by glyph role taken from the renderer's palette.
- `sbml.sbml_text(model, layout=None)`: without `layout` the bytes are exactly today's. With it, the exporter adds the
  two package namespaces with `required="false"` and appends the layout.
- Id mapping goes through new exporter lookups:
  - A node is an (entity name, location). Its species id is the exporter's `sp(entity(name), ck(location))`.
  - Several glyphs may point at one species: side-molecule copies, enzyme copies, and drawing boxes that SBML merges as
    synonym compartments. Each drawing box gets its own compartmentGlyph on the merged compartment id.
  - A reaction or transport maps by `payload_index` to the exporter's reaction id. Identical steps that `render.build`
    merges (`J.merged`) each get a reactionGlyph at the same junction.
- `generate` passes the geometry only for `sbml`, and `CACHE_VERSION` goes to "3".

## Files touched
| path | what | phase |
|---|---|---|
| `src/t2pw/vision/drawing_model.py` (new) | payload -> render.build input, fold report | 1a, rules 1b |
| `src/t2pw/vision/generate.py` | per-format decoupling; drawing source; sbgn ir optional; sbml geometry | 1a, 1b, 2 |
| `src/t2pw/vision/serve.py` | per-format refusal markers, `_GENUINE`, `CACHE_VERSION` | 1a, 2 |
| `src/t2pw/vision/web_routes.py`, `web/templates/result.html`, `_vision_panel.html` | serve pwml_export-failed runs; per-format messages | 1a |
| `src/t2pw/vision/diagram/render.py` | `inst` fold note (1a); `geometry(m, lay)` read-only (2) | 1a, 2 |
| `src/t2pw/vision/diagram/__init__.py` | `drawing_geometry(dm)` via `_draw` | 2 |
| `src/t2pw/clean_model/export/sbml_layout.py` (new), `sbml.py` | Layout + Render, id lookups, `layout=` arg | 2 |
| `tests/test_vision_drawing_model.py` (new), `test_vision_generate.py`, `test_vision_web.py`, `tests/test_sbml_layout.py` (new) | focused tests | 1a, 1b, 2 |

Nothing under `pipeline/`, `pwml/`, `mapping/`, `rag/`, `curation/`, `llm/prompts/`, `service/` or `batch/`.

## Invariants and proofs
- **Golden seams:** the four seam files pass unedited, and suite2 runs on a clean tree.
- **Phase 1a, the 9 pathways:**
  - `regen.py`, extended to svg and html, on the 9 gives PWML, SBML, KGML, SBGN, SVG and HTML byte-identical to b60a487b.
  - SBML and KGML are now made without a prior `pwml()` call in the same process, so this run also proves that `kept()`
    does not depend on the export's side effects.
- **Phase 1a, biotin:** pwml raises the duplicate-row message, while sbml, kgml, sbgn, svg and html return bytes.
  `diagram.selfcheck` is ok. Kit metrics are recorded as the new baseline.
- **Phase 1a tests:**
  - New fixture tests: id-less compounds draw; two same-name rows give one node plus a fold note and a report entry;
    a refused PWML leaves every other format intact.
  - `test_vision_generate.py::test_refused_export_produces_no_format` asserts the overruled coupling. It is not a seam
    file, so it is rewritten to the new contract: pwml raises, the other five return bytes.
- **Phase 1b:** a parity test on the repo fixtures checks the adapter projection against the IR projection, and the
  9-pathway parity probe is committed under `docs/webserver/evidence/VIS-37/`. With identical bytes, the kit metrics are
  identical by construction; they are run anyway.
- **Phase 2 (SBML bytes change on all 9):**
  - Stripping `layout:`/`render:` elements and namespaces gives back today's bytes exactly.
  - libsbml `checkConsistency` reports 0 errors, package checks included.
  - Every species, reaction and compartment has at least one glyph.
  - Glyph boxes equal the SVG node boxes from its `data-*` attributes.
  - A viewer shows the drawing (Open question 4).
  - The SVG stays byte-identical.

## Risks
1. Two resolvers: the 1b port duplicates IR resolution rules that live in `build_pwml_ir` closures, which cannot be
   imported. The two can drift apart; the parity test is the guard. Sharing one resolver would mean editing `pwml/ir.py`,
   which needs a PO ruling.
2. `run_pwml_export` may reshape the payload before `build_pwml_ir` (name, prefreeze). The 1b acceptance must therefore
   compare against `generate`'s own IR, not the show-dir file. The probe above used the show-dir file.
3. Phase 2 packages: layout/render v1 on SBML L3V2 core has to be accepted by libsbml 5.21.1 and by the viewer. Probe a
   minimal document first. Each SBML now needs a full render, so SBML is slower (the candidate loop), still well inside
   `serve.TIMEOUT_S`.

## Open questions (PO)
1. **Web: should a run that failed only at PWML export show the panel?**
   - (a) Yes, labelled "PWML refused: <reason>; other files built from the same payload". Default; about 20 lines; the
     non-PWML formats get served without a release verdict.
   - (b) Only after a reviewer marks the run. New state; about a day.
   - (c) No. Biotin draws only offline, and the ruling is not met on the web.
2. **PWML conventions in the drawing:** generated "X complex" enzyme names, default and auto states.
   - (a) Copy them. Byte-identical on the 9; default.
   - (b) Draw the paper's own names. 3 of 9 SVGs change, the kit metrics must not get worse, and the PO has to waive
     byte-identity.
3. **Layout in SBML:**
   - (a) Always on. All 9 SBML files change, proved by strip-equality; default.
   - (b) A separate "SBML with layout" download. The old bytes stay; one more format, cache key and UI row.
4. **Which viewer is the acceptance check for Phase 2?** COPASI reads Layout and Render (manual install, about 1 h);
   SBMLNetwork needs a new pip dependency; CellDesigner reads only its own layout.
