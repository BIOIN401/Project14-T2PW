# VIS-34: new-pathway live runs, drawings and served SBML (2026-12-04)

Sub-orchestrator SM-V34 (brief `C:/t/vis-runs/briefs/SM-V34-1204.md`). Branch `vis/vis34-1204` (fast-forwarded to
`b434b767`, the batch-5 tip; docs-only commits on top). PO direction, 2026-12-04: the deliverables are our internal
renderings (`vision/diagram/render.py`, 4 styles + hi-res PNGs) and the served SBML. PWML is not a deliverable; a PWML
failure is not a pathway failure (payload-first outputs: VIS-37, sub-orchestrator R2).

Evidence: `docs/webserver/evidence/VIS-34/` (per pathway: `ASSESSMENT.md` by a fresh Opus assessor, `summary.txt`
metrics, `sbml_report.json`, `inputs.json`, `HEAD.txt`; best-style PNGs in `png/`; the kit in `kit/`; the biotin PO
question; the replacement pick note; a copy of the status file). All PNGs (4 styles, device scale 2, full native size):
`C:/t/vis-runs/out/vis34/png/` (`<slug>_<style>.png`, best style as `<slug>.png`).

## 1. Legs

Run tree `C:/t/vis34` at `dcf2177e` (pipeline and drawing code identical to b434b767). `night.sh` settings: queue.sh,
strict, `--timeout 5400` per paper, `--deadline 1.7`, wrapper 7200 s, MINGB 4. Drawing and SBML from `C:/t/vis34-sbml`
(`b434b767`). Every job BW_EXIT=0 with 0 surviving processes.

| pathway | PMCID | result | time | files written | drawn |
|---|---|---|---|---|---|
| artemisinin (1st) | PMC12022088 | FAIL: timeout, budget_exhausted at 5400 s (operational) | 90 min | none | - |
| artemisinin retry | PMC12022088 | PASS (with warnings) with `--timeout 7200`, outer bound 9000 s | 104 min | final_mapped, merged_payload, pwml_ir | yes |
| biotin | PMC12642757 | PWML step refused `PWML_IR_DUPLICATE_NAMED_ROW` (two KAPA rows, two dethiobiotin rows) | 32 min | final_mapped, merged_payload | **waiting for VIS-37** |
| irinotecan | PMC13246723 | PASS (with warnings) | 16 min | final_mapped, merged_payload, pwml_ir | yes |
| jak_stat | PMC13705232 | FAIL Stage 1 `ambiguous_review_scope` (multi-example review, no selected example; by-design guard) | 1.3 min | none | - |
| urea_cycle (1st) | PMC13252948 | FAIL `scope_conflict`: Stage 0 read "Urea cycle in NAFLD/NASH" vs topic "Urea cycle in NAFLD and NASH" | 34 min | merged_payload | - |
| urea_cycle retry | PMC13252948 | PASS (with warnings), topic line "Urea cycle" (run setting, no code) | 46 min | final_mapped, merged_payload, pwml_ir | yes |
| ifn_lambda (replaces jak_stat) | PMC13399965 | FAIL: timeout at post_pipeline ("audit and DB mapping ran past the time budget"), 5352 s | 89 min | final_mapped, merged_payload | - |

No leg writes `final_payload.json` into its run dir; the kit builds SBML from `final_mapped.json` (`big_from_run`, the
web server's way) and draws from `pwml_ir.json`.

Waits and interruptions: RAM below the 4 GB floor while the PO's other repo ran research-platform containers (artemisinin
waited 84 min, biotin 76 min). The machine rebooted at 18:46:43 (LastBootUpTime) and killed `night.sh` while irinotecan
was still queued; the last 3 legs were restarted at 18:50 with a copy of night.sh limited to those slugs
(`kit/night_rest.sh`).

## 2. Drawings and SBML (code b434b767)

| pathway | best style (auto drew) | crossings | backward | overlaps | selfcheck | empty % | SBML err / warn excl 80601 / unconfirmed `is` |
|---|---|---|---|---|---|---|---|
| irinotecan | bands (bands) | 4 | 1/6 | 0 | ok | 47.2 | 0 / 2 / 0 |
| urea_cycle | cell (bands) | 2 | 1/40 | 0 | ok | 54.1 | 0 / 3 / 0 |
| artemisinin | cell (spine) | 2 | 0/12 | 0 | ok | 48.2 | 0 / 5 / 0 |

All 4 styles: overlaps 0/12, selfcheck 12/12, truncated labels 0, jargon 0. SBML model name = paper title 3/3. The
remaining warnings are all 80501 (compartment size unset, known S6).

- **irinotecan**: bands is best (fewest crossings, each enzyme next to its step). It reads well as a liver chain. But
  the 6 liver->bile and liver->gut-lumen transports are drawn as "same place" self-loops (spine labels them
  "cell -> cell"), and the gut-lumen step R5 sits in the liver region: tissue is dropped from the compartment key. The
  SBML has the same fault (transports t_1..t_6 move a species onto itself).
- **urea_cycle**: cell is best: the only style where the mitochondrion/cytosol split per cell type is plain; 2
  crossings. Its weak point is the page shape (6574 x 1244). Auto picked bands, which alternates mitochondrion and
  cytosol bands and draws a 2607 px transport line. The cycle does not close in any style because the data has no
  ornithine transport back into the mitochondrion (drawing faithful; data question). One contradiction in spine only: the
  carbamoyl-phosphate line runs through R23 and along the guanylate-cyclase line. The SBML puts hepatocyte, macrophage and
  stellate-cell cytosol into one compartment.
- **artemisinin**: cell is best: 2 crossings, main row ends on artemisinin, artemisinic aldehyde is a clear three-way
  fork. Auto drew spine, whose main row ends on artemisinic acid. The DBR2 main route reads clearly in bands and cell;
  the DHAA-dehydrogenase route reads backwards in every style (the reverse step looks like the forward one). The region
  label "cell · cell line" is borrowed from a state that has no reaction. In the SBML, artemisinin lands in the
  unspecified-location compartment (two payload states share the name "glandular trichome state").

## 3. Candidate VIS tasks (not fixed here; for the rendering sub-orchestrator). VIS-37 is taken (payload-first, R2).

| id | pathway(s) | defect | evidence | proposed fix | size |
|---|---|---|---|---|---|
| VIS-35 | irinotecan, urea_cycle | Tissue / cell type dropped from compartments: tissue-only moves drawn and exported as same-place self-loops; SBML merges cytosols of different cell types | `irinotecan/ASSESSMENT.md` C1/C2/N1, `urea_cycle/ASSESSMENT.md` N5 | key compartments on location + tissue/cell type in drawing and SBML | M |
| VIS-36 | urea_cycle, artemisinin | Auto picks a worse style (2 of 3): score ignores compartment band order, very long lines, and which node ends the main row | `urea_cycle` N3, `artemisinin` best-style section | add those terms to `layout_score` | M |
| VIS-38 | urea_cycle, artemisinin | Spine routing: lines pass through reaction nodes and along other lines; an enzyme sits over a step it does not catalyse; line hops sit on arrowheads; selfcheck and metrics read 0 | `urea_cycle` C1/N2, `artemisinin` N2/N3 | treat nodes and edges as router obstacles in spine; make selfcheck fail on line-through-node | M |
| VIS-39 | artemisinin | A reversible pair / reverse step is drawn as the forward one (the DHAA route reads backwards) | `artemisinin` N5 | orient the main row by the forward step; draw the reverse step as a return arc | M |
| VIS-40 | artemisinin, irinotecan, urea_cycle | Region labels: label borrowed from another state at the same location; cell style prints "cell" twice; mitochondrial transports drawn on a dashed top line that reads as the plasma membrane | `artemisinin` N1, `irinotecan` N5, `urea_cycle` N4 | label each region from its own state; draw organelle transports on the organelle edge | S-M |
| VIS-41 | artemisinin, irinotecan | SBML compartments and notes: same-name states send a species to unspecified location; enzymes in unspecified location while reactions are in "cell"; r_1 notes repeat evidence lines | `artemisinin` N4 (`sbml.py:247-256`, `:330-334`), `irinotecan` N6/N7 | resolve states by key, not name; place modifiers with their reaction; dedupe notes | S |
| VIS-42 | irinotecan, urea_cycle | Small layout: transport label up to 390 px from its loop; an 880 px catalysis detour; one molecule in two compartments with no transport drawn as two unrelated nodes | `irinotecan` N2/N3, `urea_cycle` N6 | anchor labels to loops; route catalysis to the near side; optional cross-reference badge | S |

Not a product defect: the kit's "auto picks X" note (from `pick_style(metrics(ir))`) can differ from the style
`render_svg` draws. The same happens on the 9 (menaquinone), so it is a kit artefact.

## 4. Open questions for the PO

1. **Biotin (drawing + SBML blocked)**, full write-up in `evidence/VIS-34/PO_QUESTION-biotin.md`. The IR builder refuses
   duplicate named rows (`pwml/ir.py:1598`, hard-coded) and `vision/generate.py:209` gates every format behind it, so
   there is no drawing and no served SBML. There are two duplicate pairs, both added by audit repair: KAPA (no ids) and
   dethiobiotin (identical ids). Options:
   - **A (recommended, S-M, `vision/` only):** after this exact refusal, display-merge rows that share name, ids and
     state.
   - **B (S):** SBML skips the gate. It still has no drawing and lists both used rows as "unused".
   - **C (M, rejected):** draw the second row as its own node. It would sit unconnected and needs `pwml/ir.py`.
   - **D (M-L, biology path):** stop audit repair adding a same-name row.

   Ruling needed: is a display-only merge of the id-less KAPA rows acceptable under D-035? Now superseded in part by
   VIS-37 (payload-first); biotin is waiting for VIS-37.
2. **ifn_lambda** timed out at post_pipeline at 89 min. Options:
   - Rerun with `--timeout 7200` (an argument, as for the artemisinin retry, which then passed at 104 min): about 2 h
     of heavy lock.
   - Leave the human-signalling slot empty for now.
3. **Default per-paper budget:** 2 of 6 real legs needed more than 90 min (artemisinin 104 min; ifn_lambda ran out).
   Should the night default be `--timeout 7200` (an argument in night.sh, no code change; wrapper bound above it)? The
   cost is up to 30 more minutes of lock per slow leg.
4. **Urea cycle data:** there is no ornithine transport back into the mitochondrion, so the cycle cannot close in any
   drawing. Accept this, or treat it as an extraction question?
5. **Data notes from the assessors** (not acted on):
   - artemisinin: artemisinol and artemisinic alcohol are two nodes for one molecule; DHAA carries dehydroascorbic acid
     ids (`isRelatedTo` only).
   - biotin: the BioB reaction outputs glycogen.

## 5. What failed, dead ends, process notes

- **Subagent background jobs die when the subagent's turn ends.** The first leg runner (haiku) started night.sh in the
  background and ended; night.sh and an earlier kit selftest never ran. From 12:41 the sub-orchestrator owned every long
  job itself (Bash run_in_background) and workers only analysed or assessed. Deviation from "run no long jobs
  yourself", made so the jobs survive.
- **Draw jobs vs legs on the heavy lock.** A PAUSE file between legs let each draw take the lock before the next leg.
  During the retries, urea_cycle and artemisinin were drawn as single quick renders through `bounded_run.py` without
  `--heavy-lock` (allowed by COMMON_RULES for a single quick render; about 1 min each; 0 survivors).
- **Kit:** `C:/t/vis-runs/v34kit/` (copy in `evidence/VIS-34/kit/`). Selftest on menaquinone: all 4 styles MATCH
  vis26-3 and the SBML MATCHES VIS-31's `validate.json`.
- **Seeding:** artemisinin and urea_cycle failed on the first try and were OK on the retry.
- **Rule slips:** none by the sub-orchestrator. The irinotecan assessor printed one SBML excerpt with an inline
  `python -I -c` (no stdin, no heredoc); every other check ran from script files.

## 6. Addendum 2026-12-05: ifn_lambda retry and manager rulings

- **ifn_lambda retry** (PMC13399965, `--timeout 7200`, outer bound 9000 s, MINGB 4, script `kit/retry_ifn.sh`): FAIL
  again. Timeout at post_pipeline ("audit and DB mapping ran past the time budget"), 7128 s, 00:01-02:00. Only
  `merged_payload.json` was written (no `final_mapped`, no `pwml_ir`), so nothing was drawn. BW_EXIT=0. Per the
  manager, there is no third try: the human-signalling slot stays empty.
- **Rulings:**
  - 7200 s is this track's per-paper budget for live legs (kit level only).
  - The urea cycle not closing is a data matter: a PO note, no action.
  - Biotin is superseded by VIS-37 (payload-first; SM-R2 draws it).
- **Renumbering of section 3:**
  - VIS-35 (tissue / cell type) is folded into VIS-37.
  - VIS-36 (auto style) becomes VIS-43.
  - VIS-38, 39, 40 and 42 go to a new SM-R3.
  - VIS-41 goes to SM-R2 after VIS-37.
