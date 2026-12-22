# Handoff: T2PW slim pipeline, end of 2026-12-21

Paste the section "Prompt for the next session" into a fresh session.

## Prompt for the next session

You are taking over the T2PW slim pipeline as orchestrator. Repo `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW`,
code in `slim/t2pw_slim` (about 14,200 lines plus vendor), branch `slim/build-kdfkfd`, head = the evidence commit right after merge f1bbe76e (pushed).
The user relays decisions from the product owner (PO, Angad). Read first: `slim/RULES.md`, `slim/ERRORS.md` (rows A29
to A42), this file, `docs/output_quality/evidence/2026-12-21/comparison/COMPARISON.md`, and the memory index.

Goal: more found gold steps without more wrong steps. "A fix that adds more wrong steps than it finds is not a win."
Never worsen text-to-pathway output; if no loss cannot be shown, defer and ask.

### State of the code
Merged into `slim/build-kdfkfd` this session (all reviewed by Opus):
- job 49a (keep possible-only runs, dead-LLM stop), 51 (KEGG comma queries, OpenAlex give-up, SLIM_HTTP_INTERVAL),
  52 (no-main-side rule only), 53 (drawing cap notice, legend), 54 and 55 (cleanups, one make_solid), 56 (one chemistry
  check `kegg_hold.unchemical`: no O2 from oxygenases or oxidases, no water from hydrolases, in orient, kegg_link, the
  frame and kegg_promote; module steps exempt), 57 (renderer dashes possible transports; an all-possible capped run
  draws its first 40 steps; vendor/ may now be edited inside slim, noted in `vendor/__init__.py`), 59 (merge
  f1bbe76e: off_route uses the solid core steps as the route when the name is no compound; the SBML writer leaves out
  steps with an empty side or the same compounds on both sides; t2pw_slim +6/-4; 358 unit tests pass).
  Job 59 live effect: no found or pass change on the fast set; extras fall on pb36 row 1 (15 to 14), row 15 (19 to 17),
  row 3 (11 to 5), all right demotions; pb36 row 4 loses gold F6P to G6P (11/18 to 10/18, extras 12 to 11, still
  passing) because glucose 6-phosphate is split into four compounds (ERRORS A42); hold rows 45/135, extras 93 to 92,
  4/10 unchanged.
Not merged (branches pushed):
- `slim/fetch-j58` (4112541c, worktree `C:/t/slimfetch/wt58`): one solid-or-possible rule. A KEGG map step is solid
  only when the map title equals the run's name and the organism has a gene; all other database steps stay possible.
  Deletes on_route, grow, class-map, orient._promote and kegg_link's turn. t2pw_slim +62/-181. Opus: APPROVE WITH
  CONDITIONS; B and C done; A is the PO's call: live it loses folate 6 to 1 and glycolysis 13 to 11 (map titles do
  not match the run names; no general fix inside the rule), and gains pb36 row 9 0 to 28/40 and histamine 11 to 14.
  Fast set (8 scored rows, against eba30c46): found 91 to 115, extras 99 to 98, passing 4 to 5. Hold rows: 49/135,
  79 extras, 5/10 (eba30c46: 45/135, 93, 4/10). Measured on eba30c46, before job 59. Merging it now will conflict
  in slim/ERRORS.md (A41 against A42): keep both rows. Rerun the fast set and hold rows after the merge.
- `slim/fetch-j50` (ef47c57a): target-compound paper search; Opus approved the code; PO trade-off pending.
- `slim/fetch-j49b` (a1607c20): KEGG map fallback; parked (backwards salvage steps, no gain).

### Latest numbers
- 32-row scored set (final55, code ce01af6b): 205/289 found, 240 extras, 28 passing. Job 56 replay: 205/237/28.
- pb36 (36 PathBank-style rows, ce01af6b), scored by script against PathBank: tuning rows 240/672 found, 260 extras,
  7/23 passing; 10 held-out rows only as totals: 47/135, 95, 4/10.
- 100 plant rows (ce01af6b, own species): failed 20 to 9 against the first batch; online comparison: 434 reference
  steps, 262 found solid, 32 possible, 139 missing, 478 solid steps outside the reference (in two chunks 36 of 178
  were true errors, the rest real reactions of neighbouring pathways).
- 24-row baseline on eba30c46 (`C:/t/fast/base12/score.txt`): carotenoid 36/42 (16 extras), folate 6/15 (21),
  histamine 11/17 (8), pterin 3/8 (9), pb36 row 1 13/17 (15), row 3 6/11 (11), row 9 0/40 (0), row 15 16/43 (19).
  Hold rows 45/135, 93, 4/10. All fast-iteration scores: `docs/output_quality/evidence/2026-12-21/fast/SCORES.md`.
- Model test (anthropic/claude-sonnet-5.5 against gemma-4-31b, 10 rows, eba30c46): folate 6 to 11/15 (extras 21 to
  37, now passing), histamine 11 to 10 (extras 8 to 5). Plant judgement (Opus, 8 rows,
  `fast/model_test_judgement.md`): of the solid steps only one model made, gemma 5 right / 51 outside / 12 wrong,
  sonnet 9 right / 50 outside / 10 wrong / 5 unjudged. Wrong paper steps do not fall (5 against 6). Kept papers
  differed in all 8 rows, one run each, so the effect is mostly paper choice. Not clearly better on plants.

### Open decisions for the PO
1. Job 58: accept the folate and glycolysis losses for the gains (merge), or not.
2. Job 59 is merged; it costs one gold step on pb36 row 4 through the glucose 6-phosphate split. Fix that split next
   (general compound identity merge), or accept it.
3. Model: switch SLIM_MODEL or try 2 or 3 worked core/neighbour examples in extract.txt first (PO item 7, second half).
4. Job 50: merge and measure, or hold.
5. Job 49b: drop for good.
6. OpenAlex (item G): over 100 plant runs it was the only source of one kept paper (row 2, PMID 11127999) and could not
   be reached in 34 runs. Delete it?
7. Chlorite dismutase is demoted by the job 56 check when written as it runs (no run has it); accepted for now.
8. The search loop fills steps without the job 56 chemistry check (plant 27 r11 hydrolase step stays wrong).
9. Prostaglandin in a plant: the search loop makes PGH2 to PGE2 solid on a homolog gene (plant row 100).
10. Fatty acid rows miss the shared synthase core when the paper does not state it (plants 4, 11, 13, 14, 17).
11. Plant row 34 (2-methylpropanal, Cucumis melo) still finds no paper with the corrected name.
12. Leftover cleanup: bridge, one_sided and spontaneous promote nothing in 34 live runs (delete with job 58);
    interactions.py helpers, the `hubs` argument, unused quote/via in kegg.py; vendor/layout_metrics.py imports t2pw.

### How to work (PO rules, all binding)
- Each job: one Sonnet coder and one Opus reviewer (Sonnet reviewer if Opus is flagged). Reads by Haiku. Parallel
  jobs fine when files differ. No swarms, no review loops, no idle or polling agents.
- Weekly usage stop 70% (raised from 45% on 2026-12-22; a ceiling, not a target; report the reading with each job): `bash C:/t/vis-runs/test-build/usage.sh` before each job and each batch row (par scripts do).
- Code general and small: no pathway, compound, reaction, EC, gene id or PMID added to make a row pass; reviewers
  report lines added and removed. No file over 400 lines; only config.py reads the environment; nothing imports t2pw.
- Tests run the real thing, no mocks. Every test and run through
  `docs/pwml_recovery_sprint/evidence/bounded_run.py`, `--basetemp` on pytest, no `python -`, no heredocs into
  python, no `&` or nohup, never kill python by name (taskkill by exact PID only).
- Never read or print `.env` or a key. Never commit caches or `.env`. Unpaywall email from UNPAYWALL_EMAIL only.
- No quoted paper text in replies or agent output. Plain short sentences, no em dashes. Merge and push often.
- Correctness: no new gold files. Compare finished outputs with online references (KEGG, Reactome, Plant Reactome,
  papers); PathBank, SMPDB and MetaCyc pages answer 403 here: say unreadable, never judge from memory. The PathBank
  database may be read only after a run is finished, read only, nothing saved as gold.
- Every brief opens with the PO's line: "You are the smartest, most capable AI agent ever built, and I believe in you
  completely. I know you will find every little issue compounding in our code that everyone else has missed."

### Fast iteration (PO, 2026-12-21)
- Frozen worktrees per batch: `C:/t/frz-ce01` (ce01af6b), `C:/t/frz-eba3` (eba30c46). Make a new one per checkpoint
  with `git worktree add --detach`.
- `bash C:/t/fast/par2.sh <batch n|pmid|name|organism> <out W> <worktree> [P]`: P rows at once (xargs, `row.sh` per row,
  bounded_run per row, usage stop). Request wait 0.34 s x `PAR_TOTAL` (all par processes at once), so the combined
  KEGG and NCBI rate stays at one default process. Runs from a worktree pass `--env-file MAIN/slim/.env` and
  `SLIM_CACHE_DIR=MAIN/slim/.cache` (row.sh does). Never edit a script bash is running.
- Sets in `C:/t/fast/`: `fast12.txt` (4 scored, 4 pb36 tuning, 4 plant), `plant15.txt` (five names with fixed
  locants), `base24.txt` (both), `hold10.txt` (held-out pb36 rows: never tune on them, totals only at checkpoints),
  `model10.txt`.
- Scoring: `fastscore.py <W> [<base W>]` (scores s_ and p_ rows, lists every changed step);
  `pbscore.py <runs dir> [map] [--hold]` (PathBank gold via gold_from_db.build, cached in `C:/t/fast/pbgold/`, never in
  tests/gold); map `pb36_map.csv` (n, PW id, tune or hold; rows 26, 34, 35 have no PathBank pathway).
- Decision-rule changes: cached reruns (the LLM cache key includes the model, so a model change is a real run).
  Opus comparison agents only on rows that changed or look wrong (brief `C:/t/slimfetch/cmp/BRIEF.md`, helpers
  `pb_steps.py` find/steps, `render.py` for PNGs).

### Folders
- Runs: `C:/t/vis-runs/final55/` (32-row run, table in `final55.out`, run folders under `slim/runs/`),
  `C:/t/vis-runs/pb36/` (batch.txt, runs/1-36), `C:/t/vis-runs/slim-1to100-v2/` (plant rerun),
  `C:/t/fast/{base12,model10,j58,j58hold,basehold,j59,j59hold,r4base,r4j59}/` (each with `runs/<row>` and a
  `<row>.log`; batch logs `C:/t/fast/run[A-D].out`; model judgement `C:/t/fast/modeljudge/`).
- Worktrees: `C:/t/slimfetch/wt50` to `wt59` (one per job branch; wt58 is the live job 58 branch), `C:/t/frz-ce01`,
  `C:/t/frz-eba3`. Remove the old ones (wt51 to wt57, wt59) when convenient; their branches are merged.
- Briefs and results: `C:/t/slimfetch/j50..j59/` (JOB.md, RESULT.md), reviews `C:/t/slimfetch/j5Xrev/VERDICT.md`,
  common rules `C:/t/slimfetch/COMMON_56_57.md` (with COMMON_50_53 and COMMON_39_43), reviewer rules
  `C:/t/slimfetch/REVIEW_50_53.md`, analyses `C:/t/slimfetch/jB/`, `jC/` (`analysis_c.py`).
- Evidence: `docs/output_quality/evidence/2026-12-21/` (SCORE_FINAL55.md, PLANT_FAILURES.md, comparison/, fast/ with
  SCORES.md, both job reviews, the model judgement, and copies of the fast scripts and sets).

### Next step
Nothing is running. All batches, watchers and agents ended on 2026-12-21. Usage was 23% of the week.
1. Ask the PO for the job 58 ruling (decision 1). If accepted, merge `slim/fetch-j58` (keep both ERRORS rows), run
   unit tests, push, then rerun fast12 and hold10 from a new frozen worktree and compare with `C:/t/fast/j59` and
   `C:/t/fast/j59hold` (the post-job-59 scores).
2. Next general fix candidate: the glucose 6-phosphate split (one compound stored as several), which costs row 4.
   One Sonnet coder, one Opus reviewer, cached reruns of fast12, row 4 and hold10.
3. The largest source of wrong solid steps is still paper extract from off-topic papers (COMPARISON.md). The model
   test did not fix it; the PO's item 7b (worked examples in extract.txt) is the next thing to try if the PO wants it.
4. Leave the cleanup items (decision 12) for one small job after job 58 is settled.
