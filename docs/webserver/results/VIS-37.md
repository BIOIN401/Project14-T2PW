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

---

# Phase 1a result (R2-5, code commit 843ee38c)

Tree `C:/t/vr2-37`, branch `vis/vis37-payload-first-1204`. Evidence: `docs/webserver/evidence/VIS-37/p1a/`.

## What changed
| file | change |
|---|---|
| `src/t2pw/vision/drawing_model.py` (new, 295 lines) | `from_payload(kept, pathway_name) -> (dm, report)`; entities keyed `cmp_N/prot_N/pc_N` in payload order, name then alias resolution, state resolution by name, alias, location, then default state (or `__auto_state__`), reactions, transports, interactions with `payload_index` |
| `src/t2pw/vision/generate.py` | per-format decoupling as designed; `_fallback_drawing` puts the fold list in a `<metadata id="t2pw-drawing">` element of the SVG (inside the page for html) |
| `src/t2pw/vision/serve.py` | `<scope>.<fmt>.refused` markers, `<scope>.refused` only when every format refused, `"PWML_IR_"` added to `_GENUINE`, `CACHE_VERSION` "2", `refusals(run_dir, scope)` |
| `src/t2pw/vision/web_routes.py` | `run_dir_of` accepts `status == "fail"` and `stage == "pwml_export"` runs; `_panel` carries a per-format `refused` text |
| `src/t2pw/web/views.py` (+1 line) | `pwml_refused` flag in `item_view`; not in the brief's file list, but the template has no other way to see the result stage |
| `src/t2pw/web/templates/result.html`, `_vision_panel.html` | panel shown for a `pwml_refused` run; "PWML refused: <reason>; the other files are built from the same payload"; a refused format is listed as "not made, refused (...)" instead of a link |
| `src/t2pw/vision/diagram/render.py` (+2 lines) | `inst`: a node whose entity has `fold_note` gets it as `n.note` and in its `<title>` tooltip |

Nothing under `pipeline/ pwml/ mapping/ rag/ curation/ service/ batch/ llm/prompts/`. No golden-seam file touched.

## Proofs
1. **The 9 pathways, 54 files:** `regen9.py` (regen.py plus svg and html) on `C:/t/vr2-base/src` (b60a487b) and on this tree: **54 of 54 byte-identical** (pwml, sbml, kgml, sbgn, svg, html for menaquinone, enterobactin, lipid-a, ceramide-sphingolipid, chlorophyll, coenzyme-a, sour-taste, furochromone, ent-item6). Table with sizes and hashes: `identity_54.md`. Both runs through the queue, BW_EXIT=0, 0 survivors (`vis37-base9.log`, `vis37-after9.log`). SBML and KGML are now made with no prior `pwml()` call in the process, so this also shows that `kept()` does not depend on the export's side effects.
2. **Biotin** (`.../biotin/2026-12-04_1652/papers/PMC12642757/strict`, queued run `vis37-bio2`, BW_EXIT=0, 0 survivors; `biotin_proof.json`):
   - `pwml`: raises `PWML_IR_DUPLICATE_NAMED_ROW` (KAPA, `/entities/compounds/2` and `/7`).
   - Bytes returned: sbml 59 658, kgml 8 078, sbgn 13 955, svg 27 343, html 27 973.
   - SBML: libsbml 0 read errors, 0 consistency errors.
   - `diagram.selfcheck`: ok on the `generate` SVG and on all four styles (auto picks spine; bands, cell, spine drawn).
   - Drawing model: 7 compounds, 4 proteins, 5 complexes, 9 reactions, 4 transports, 0 interactions; 0 unresolved names, 0 defaulted states, 0 withheld transports.
   - **Folds: `7-keto-8-aminopelargonic acid` (rows 2 and 7) and `dethiobiotin` (rows 4 and 8), as expected.** Neither carries conflicting ids (KAPA has none on either row; dethiobiotin carries the same ids twice), so neither note says "different ids".
   - Kit (`drawkit_v34.py`, `biotin_kit_summary.txt`): auto -> spine W1483 H712, 2 crossings, 0 overlaps, score 27.63; bands 54.18; cell 60.46; spine 27.63. Baseline for later phases.
3. **`biotin_show` ready: yes**, `C:/t/vis-runs/scratch/sm-r2/biotin_show/` (`pwml_ir.json` = the drawing model, `final_payload.json`, `replay.json`, `drawing_report.json`). `build_big_payload(final_payload.json) == big_from_run(rd)` is true, and the kit read it and drew all four styles. The script is `biotin_show.py` (committed copy; not part of the package).

## Tests
- Final run `vis37-t2` through the queue: **319 passed, 2 skipped, 0 failed, EXIT=0, BW_EXIT=0, survivors 0** (`focused_tests_t2.log`). Files: the brief's list plus `test_web_diagram_viewer`, `test_web_review_reasons`, `test_web_svg_result`, `test_web_browser_fixes`, `test_web_design_system`, `test_web_jobs` (they render `result.html` or `item_view`).
- New: `tests/test_vision_drawing_model.py` (id-less compounds draw and pass `selfcheck`; alias resolution; same-name fold gives one node, a tooltip note and a report entry; different ids say so explicitly and the same id twice does not; unknown names and unknown states; no-states payload; refused PWML leaves sbml, kgml, sbgn, svg, html intact while pwml raises; the real duplicate-row refusal with and without conflicting ids; quarantine refusal still raises for every format but json; the child writes per-format markers and `run_generate` honours them). Two appended tests in `test_vision_web.py` (a `pwml_export` failure gets the panel with PWML marked refused; an earlier failure gets none).
- **Existing-test edits:** only `tests/test_vision_generate.py::test_refused_export_produces_no_format`, rewritten to the new contract (pwml raises, the other five return bytes), as the design note says. `test_child_remembers_only_a_genuine_export_refusal` is unedited and passes.

## What failed, and dead ends
- First test run (`vis37-t1`): 145 errors, all `FileNotFoundError`, because `C:/t/vis-runs/bt/sm-r2/` did not exist (`focused_tree.sh` only creates `bt/`). Not a regression; created the parent and reran as t2. It also showed one real failure: my first "real refusal" fixture appended a same-name row with other ids and an upper-case name, which the pre-freeze step absorbs, so PWML did not refuse. A same-name row with no ids, or with a different `db_id` and the same spelling, does refuse (probe `dup_probe.py`); the test now uses those two.
- Two queue jobs I started (`vis37-bio1` and its wrapper) waited behind another session's live legs for over an hour; I stopped `bio1` by PID (its own bash tree) and ran a quick direct biotin render for iteration, then re-ran the proof properly through the queue (`bio2`).
- Node notes: compound and protein nodes draw no badge (only junctions do), so the "N rows in data share this name" note is the node's tooltip (`<title>`), plus the SVG `<metadata>` list and `report["merged_named_rows"]`. A visible badge would mean changing node drawing in `render.py`, which the brief ruled out for 1a.

## Findings the PO should see
1. **SBML lists both folded names under `t2pw:unusedEntities`** (KAPA `e_3`, dethiobiotin `e_5`, 5 unused in all). The cause is not in `vision`: the SBML builder (`clean_model`) keeps each same-name row as its own entity, and a reaction uses only the first row's species, so the second row is "an entity no reaction uses". It is true as the builder counts it, but it is the same duplicate the drawing folds. Fixing it means folding same-name rows in `clean_model/builder.py` (not in this task's boundary; no effect on the 9, which have none). Same builder also makes separate species for the paper's typos in biotin's reactions (`7-keto-8-aminopelarogonic acid` s_18, `dethibiotin` s_19), which the drawing model resolves by alias; the SBML builder does not.
2. **Biotin's transports name `cargo: glycogen`** while their `elements_with_states` say `biotin`. `generate`, SBML, SBGN and the IR all read `cargo`, so the drawing and the SBML show glycogen crossing the membrane. That is a payload (mapper) fault, not a drawing one; nothing here changes it.

## Open questions
1. **SBML duplicate rows (finding 1).** (a) Leave it: SBML says what the builder sees; 0 cost. (b) Fold same-name rows in `clean_model/builder.py` the way the drawing does: about half a day, changes SBML for any payload with a duplicate row (none of the 9), needs a decision on which row's ids win. Default (a) until the PO decides.
2. **Visible badge on a folded node** instead of the tooltip: about 20 lines in `render.node_svg` plus a legend line; changes SVG bytes only for a payload with a fold. Default: tooltip.
3. **Panel wording and the release gate (Open question 1 of the design, default (a) taken):** a `pwml_export` failure now serves non-PWML files without a release verdict. If the PO prefers (b) or (c), the change is confined to `run_dir_of`.


## Phase 1a fix round (R2-8, code commit 7bee8bc6)

Opus review of 03f690e1 rejected it (one blocking item). All four items fixed. Evidence: `docs/webserver/evidence/VIS-37/p1a-fix/`.

1. **BLOCKING, the `pwml_export` stage covers many non-PWML failures.** New `src/t2pw/vision/refusal.py`: `pwml_only_refusal(message)` is true only for a `PWML_IR_` code or "PWML IR validation failed" (after the service layer's "PWML export failed:" prefix); `pwml_only_result(res)` adds status fail and stage `pwml_export`. `generate()` calls `pwml()` first for every non-json format and raises `GenerateError` unless it succeeded or the refusal is PWML-only; so a quarantine refusal, changed decision controls, the Stage-3 revalidation, the required-field gate, pre-freeze, an exception and "review step not reached" give no format. `web_routes.run_dir_of` and `web/views.item_view` import `pwml_only_result` (the duplicate in web_routes was deleted). Tests: 8 non-PWML-only errors raise for all six formats and json still parses; 3 PWML-only messages build sbml, kgml, sbgn, svg, html; predicate unit test; web: 5 non-PWML-only `pwml_export` failures get no panel, no view (404), no download (404); the PWML_IR failure still gets the panel.
2. **Panel wording.** The "PWML refused ... built from the same payload" line and the error styling are gone. The panel shows the drawing and the other formats as normal; PWML is a muted line "PWML: not available for this run (<reason>)" and other refused formats keep "not made, refused". The drawing caption for such a run is "The view as drawn from the pathway data." The SVG metadata no longer says "PWML refused" (`drawing_source: payload`). The two PWML phrases in `render.py` were the only ones in the drawing: legend "paler = in the text, withheld from the PWML export" is now "... withheld from the export", and the regulation line "N written to the PWML, M withheld" is now "N exported, M withheld". A test asserts `PWML` is absent from a fallback SVG and HTML.
3. **Biotin false "unused" entries.** `sbml.py` `_entities`: a row whose (kind, `_lkey(name)`) is already registered is skipped, and a `t2pw:omission` records it ("row repeats the name of an earlier row of the same kind; the two rows are one entity (the first is kept)"). Biotin: `t2pw:unusedEntities` now holds only BioA and BioB (proteins) and the unit, none of KAPA or dethiobiotin; the two omission entries are present; the extra undeclared species fell from s_18/s_19 to s_16/s_17 (the two typo spellings, which need synonym resolution in the SBML builder: still open, as before). Test `tests/test_vis37_sbml_repeated_rows.py`.
4. **Nits.** The rewritten generate test is now `test_pwml_exporter_refusal_blocks_pwml_alone_and_the_other_formats_are_bytes` and parses the XML. A folded row's synonyms now register on the survivor (test). An enzyme or transporter name that resolves to a compound gets `report["actors_not_proteins"]` (also in the SVG metadata) instead of a silent drop (test).

### Proofs
- **9 pathways, 54 files** (`identity_54.md`, regen on this tree vs `base9`): **pwml, sbml, kgml, sbgn 36 of 36 byte-identical.** svg and html: 12 of 18 changed, 6 identical (sour-taste, furochromone, ceramide-sphingolipid: none carries the changed legend text). The only differences are the two legend strings of item 2, e.g. `1 inhibit; 1 written to the PWML, 0 withheld` -> `1 inhibit; 1 exported, 0 withheld` and `paler = in the text, withheld from the PWML export` -> `... from the export`. In lipid-a, chlorophyll, coenzyme-a and ent-item6 the shorter text also shifts the x of the legend items that follow it (`×N in data ...`, `compartments a transport joins`); nothing else changed. Full line diffs are in `identity_54.md`.
- **Biotin** (same call as phase 1a, queue `vis37-t4`): pwml raises `PWML_IR_DUPLICATE_NAMED_ROW`; sbml 58 842, kgml 7 685, sbgn 13 955, svg 27 355, html 27 985 bytes; libsbml 0 errors; unused-listed for KAPA / dethiobiotin: 0; merge note present (2 omission entries); selfcheck ok; 4 styles drawn (auto = spine); folds: KAPA and dethiobiotin, no different ids; 0 unresolved names, 0 actors not proteins.
- **Tests** (queue, `vis37-t4`, the phase-1a file list plus `test_vis37_sbml_repeated_rows`, `test_web_postrun` and the six web files): **359 passed, 2 skipped, 0 failed, BW_EXIT=0, survivors 0** (`proofs_and_tests_t4.log`; the earlier `focused_tests_t3.log` was 292 passed on the narrower list).

### Existing-test edits
`tests/test_vision_generate.py::test_refused_export_produces_no_format` renamed and given a PWML-only error text (it must be one, now). `tests/test_vision_web.py::test_a_run_that_failed_at_pwml_export_gets_the_panel_with_pwml_marked_refused`, my own phase-1a test, updated to the quiet wording. `tests/test_vision_drawing_model.py` (my own phase-1a file): one assertion that expected "payload (PWML refused)" in the metadata. No golden-seam file.
