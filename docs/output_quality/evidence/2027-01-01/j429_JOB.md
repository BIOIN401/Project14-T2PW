# Job 429: the KEGG organism map client (Angad ordered it, 2027-01-01). Code job
Worktree C:/t/slimfetch/wt403 (reused, do not create or remove any worktree), branch slim/fetch-j429 (from slim/loop 69e6c4ab). Scratch C:/t/slimfetch/j429/. Common rules: C:/t/slimfetch/ROUND5_COMMON.md (read it first; the measurement rule, runners, scorers, spend cap are there). Also read: repo CLAUDE.md, slim/RULES.md, C:/t/slimfetch/COMMON_LOOP.md KEGG section (one limit for the whole machine), docs/output_quality/evidence/2026-12-31/STANDARD.md.

## Question (from jobs 421 and 422)
A dashed step that a paper states but no database record backs (job 417's group A) stays out of the SBML. Job 421 route 1 found, for such steps, the KEGG reaction by the step's complete EC (and, where every listed main compound has a KEGG id, by the compound set: the reaction must link to every one), then an organism gene in the reaction's KEGG orthologs. It backed 6 of the 20-step sample (all group A), 0 wrong, 2 of them repeats of a step already there. Does that route, built into the pipeline, make right paper steps database-backed without adding wrong ones or repeats?

## Saved case that shows the fault
gemma@o1 row 520 (ergothioneine, M. smegmatis) steps r10 (histidine to N-alpha-trimethylhistidine, EgtD, EC 2.1.1.44) and r3 (EgtB, EC 1.14.99.50): dashed, paper only, though KEGG has R01169 and R11013 with msm genes MSMEG_6247 and MSMEG_6249. Facts: C:/t/slimfetch/j421/steps20.json, sample20.json, route1.py, route1.json, RESULT.md. Runs: C:/t/r4/out/gemma@o1/runs/<row>/pathway.json.

## What to build (small, general)
- Find where a paper-only step is left without a database record and where the pipeline decides solid or dashed (start at lookup/kegg_solid.py, build/scope.py, build/rejoin.py; trace it, do not guess). Add the route there so the existing rules decide the step's status. Do not add a second solid rule.
- Reuse the existing KEGG helpers (lookup/kegg_link.py `links`, lookup/kegg.py, organism_code) and the machine-wide fetcher. No new KEGG path around the limit.
- A complete EC only (no partial EC, no "-"). A compound-set match needs every listed main compound (no water, oxygen, currency) to link to the reaction.
- Repeat guard: if the found KEGG reaction is already on another step of the pathway, do not back this step with it (write a note instead).
- The gene must be the target organism's. No homology, no other species.
- Every backed step gets a note naming the reaction id, the KO and the organism gene.
- No pathway, compound, reaction, EC, gene id or PMID in code, list, regex or prompt. No file over 400 lines. Report lines added and removed, t2pw_slim and tests apart. One unit test per new pure function on literal inputs, no mocks.

## Marks (fixed now; not changed after any result)
1. Sample replay: on the 20-step sample (saved runs, gemma@o1), the built client backs at least 4 steps, 0 wrong by record, does not back steps 5 or 10 (repeats of step 7), and backs none of group C (steps 11 to 20) unless the record shows the step is right for the species. Replay through the real code, not route1.py.
2. Old standard 30 rows (501-525, 401 403 408 411 412), two pairs by the measurement rule: fix from a copy of gemma@b1's cache (pair a) and gemma@b2's (pair b); base = frz-7803b on a copy of each fix run's finished cache (0 live model calls). Pass per STANDARD.md as written (it is unchanged): backed share not below base on the mean of the two pairs; pieces and title made not worse; largest gap and gaps over two not up. Every solid step gained or lost, labelled from its record: right, real but another pathway, a repeat, wrong, unclear. 0 wrong is required.
3. New standard 30 rows (526-555, list in docs/output_quality/evidence/2026-12-31/standard/ on branch slim/fetch-j426, key C:/t/r4/kgold2.json, scripts in C:/t/slimfetch/j426/), two pairs the same way from copies of gemma@w1 and gemma@w2. Same marks as 2. Report the two sets apart, never averaged.
4. Unit tests pass on the branch (tests/unit), 0 surviving processes.
Also report, beside the marks and not as a mark, each pair under job 427's proposed mark (C:/t/slimfetch/j427/RESULT.md: no added step wrong, backed count not lower than base). The mark is Angad's open decision.
"No": the client backs a wrong step in the replay or in any pair, or confirms a repeat. Then stop and report; do not tune.

## Scoring rule (new, Angad 2027-01-01)
The precision scorer reads whatever KEGG answers are cached and can make live requests, so a score depends on when it ran. Any two numbers you compare must come from the same scoring pass: score the base and fix runs of a pair together, in one pass, after both runs finish. Score each pair with the slim/loop scorer (tests/set/backed.py in frz-7803b). Do not mix rows from earlier jobs' rows folders.

## Runs
Fix tree: move the frozen C:/t/frz-0030c (job 425, closed) to your committed fix sha with `git -C C:/t/frz-0030c checkout --detach <sha>`, after the unit tests pass, and run fix runs from it. Base tree C:/t/frz-7803b: never move it. Runner templates: C:/t/slimfetch/j423/ (play423.py, row423.sh, std423p.sh) and C:/t/slimfetch/j426/ (play426.py for the new set). Copy into j429 and change paths only. At most 2 rows at once for this job. Before starting any batch, check no other play*.py runner of this job is alive. Read `bash C:/t/vis-runs/test-build/usage.sh` before each batch; round spend is in C:/t/r4 logs (DONE cost total, about 8.23 of 9.00 now); stop and report if a batch would pass 9.00.

## Report
RESULT.md in scratch, written as you go. Commit code and test on slim/fetch-j429 (stage by name, `git commit -F`), push that branch only. Final report at most 15 lines: verdict per mark, lines added and removed, sha, paths.
