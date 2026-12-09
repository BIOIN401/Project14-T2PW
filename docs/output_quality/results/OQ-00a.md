# OQ-00a: the check kit

Branch `oq/OQ-00a-check-kit`, base `2ab0f09a`. Code and tests in commit `1ae564eb`; this record and the evidence in the docs commit after it.

## What was built

| piece | where |
|---|---|
| checks module (pure functions: `model_vs_drawing`, `drawing_vs_sbml`, `names`, `invariants`, `score`, `load_reference`, `run_all`) | `src/t2pw/vision/checks/output_checks.py` (new, no existing source file changed) |
| focused tests, 32, one passing and one failing payload per check | `tests/test_oq_00a_output_checks.py` |
| kit (outside the repo) | `C:/t/vis-runs/oqkit/`: `oq.sh`, `oq_inner.sh`, `oq_run.py`, `oq_shoot.py`, `oq_summary.py`, `oq_compare.sh`, `oq_compare.py`, `oq_one.sh` (no heavy lock, for one or two pathways while developing), `runs-study.tsv`, `README.md`. A copy is in `evidence/OQ-00a/oqkit/` |
| output | `C:/t/vis-runs/out/oq/<label>/` (see the README); base run `oq-base`, repeat `oq-base2` |

## Result of the base run (`oq-base`, unchanged code at `2ab0f09a`)

Every pathway: `summary.md` in `evidence/OQ-00a/oq-base/`. Totals: drawing vs SBML 98 errors, duplicate steps 10, place gaps 9,
place labels 4, names 8 errors, no payload-vs-drawing error (33 warnings: entities no step uses), SBML libsbml 0 errors, layout glyphs complete.

| known defect | caught | number (checks.json) |
|---|---|---|
| biotin "glycogen" name | yes | `names` error: displayed 'glycogen', paper's name 'biotin' (1); `invariants:duplicate_step*` text also shows 'glycogen' |
| biotin duplicate steps | yes | `invariants:duplicate_step` 5 errors (3 reactions BioF, BioA, BioD; 2 transport pairs), `duplicate_step_main` 2 warnings |
| biotin "dethibiotin" beside "dethiobiotin" in SBML | yes | `drawing_vs_sbml` 2 errors (also the KAPA misspelling), `near_duplicate_names` 2 warnings, `names` 2 warnings (species no row declares) |
| biotin transports without transporter | yes | `transport_without_transporter` 4 |
| irinotecan drawing and SBML disagree on the place of the liver reactions | yes | `drawing_vs_sbml` 36 errors: substrates, products, catalysts of r_1 to r_8 drawn in liver, SBML in "unspecified location", blood or cell |
| irinotecan one drawn molecule is several SBML species | yes | irinotecan drawn in bile, gut lumen and liver, "the SBML has 5 species of it" (and 4 for two more molecules) |
| urea duplicate steps | yes | `duplicate_step` 3 errors (OTC, ARG1, citrulline transport), `duplicate_step_main` 2 warnings (NAGS, CPS1) |
| urea ornithine made in cytosol, used in the mitochondrial matrix, no transport | yes | `place_gap` on "molecule ornithine": used in 'mitochondrial matrix (hepatocyte)' and 'mitochondrial matrix', made only in cytosol (3 findings: stellate-cell cytosol, matrix of the hepatocyte, matrix; the SBML repeats them) |
| zero stated stoichiometry, all four | yes | `stoichiometry_not_stated` 0 of 27 (biotin), 28 (irinotecan), 87 (urea), 25 (artemisinin) |

Not asked for but found: artemisinin has 57 `drawing_vs_sbml` errors (drawn in "glandular trichomes", SBML species in "cell",
"cell line" or "unspecified location"); each pathway has one place label no quote supports (`place_label`: biotin state
"extracellular" shown as "cell", urea "liver", irinotecan "cell", artemisinin "glandular trichomes").

Two kit runs on one tree: `checks.json` byte-identical for all four pathways (`cmp`, and `compare-oq-base-vs-oq-base2.md`).

## Decisions I took (the brief left them open)

- `kept` (the strict-quarantine result the drawing and SBML are built from) is a separate input to the checks; `payload` is the final payload after the stages.
  A row in the payload but not in `kept` is an error "dropped before drawing".
- A transport's source place is not a "use" for `place_gap`: it is the movement itself. Without this, an imported molecule that is also made inside the cell was flagged.
- A transporter's own place is not compared between drawing and SBML (the drawing puts it on a membrane pill that depends on the style).
- Currency molecules are exempt from `place_gap`. Unknown places are a wildcard.
- `duplicate_step` (error): same substrates and products and place. `duplicate_step_main` (warning): same after cofactors are ignored.
- Balance is `info` only: stoichiometry is not stated anywhere yet, so every step counts each molecule once.
- `names` compares the displayed name with the row's `raw_name` (the paper's name) and the names the mapped record carries. SBML species no entity row declares is a warning.
- `score` is taken on `kept`. Names shown in the drawing and the SBML count for `must_not_appear`.
- `apply_output_stages` is imported defensively in `oq_run.py`. In this tree it does not exist: `stages.json` says `applied: false`.

## Open questions

1. The renderer has no named list of hidden entities (PLAN item 2 mentions "the drawing's named hidden list"). The check reports an entity no step uses as a
   warning ("not drawn"); 33 in the base run. A hook in `render.py` or `drawing_model.py` that names them would turn these into an exact check. Not done (boundary).
2. Reference file format: the check reads the shape of the OQ-00b brief (`molecules`, `steps[].stated/complete`, `regulation`, `pathway_place`, `must_not_appear`).
   `score` could not be run on real data because no reference exists yet; it is tested on a tiny hand-made reference only. A real reference may expose mismatches in
   matching (place wording, enzyme names).
3. `completion` has one bucket the brief does not name: `partial` (the step matches the reference but misses completed participants, none wrong).
4. The place names "cytosol" and "cytosol (hepatocyte)" are different places to the check (the drawing draws them as different states). Some urea `place_gap` findings
   come from that split; whether they are one place is a data question.

## What I did not verify

- `score` on a real reference (none exists). - The kit with `apply_output_stages` present (OQ-02 not in this tree).
- The PNGs by eye (they are written; I did not view them). - The full SMOKE suite (only the new focused file ran: 32 passed).
- The kit on any run other than the four study runs.

## Rule slips

None that changed anything. One scratch file (`imp.py`) was created with a heredoc into `cat`, not into python.
