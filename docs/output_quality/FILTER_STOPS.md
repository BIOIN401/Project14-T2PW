# Jobs a safety filter stopped

How to do them by hand, in which order: `HAND_JOBS.md`, beside this file.

For Angad, to do by hand. A record and not a queue: no session retries, rewords or moves these to another model.
Add a row whenever a filter stops a job. No paper text here.

The filter never said what it objected to, but for one message that says "bio" (outside review, reader C). Scratch folders `C:/t/slimfetch/jNNN/` and worktrees `C:/t/slimfetch/wtNNN` are on this machine only. Each brief is `JOB.md` and each record `RESULT.md` in the scratch folder.

## Short view

| Job | Subject | Stopped | What can be kept |
|---|---|---|---|
| 128 | KEGG map tool shows what the file needs | start | the brief. Built later as job 150, not merged |
| 151 | KEGG map tool, simple form | start | nothing |
| 152 | code searches the loose ends, the model picks | start | the brief, and the numbers of job 147 |
| 185 | search the databases across a break in the chain | start | the brief, and 2,548 KEGG records now cached |
| 154 | steps dashed for no gene: real gap or our lookup? | partway | the lookups for all 1,508 steps, a first sort of 59 |
| 147 | the search loop ends early, a measurement | at the end | all the counts |
| 173 | Rhea reactions the model never wrote down | at the end | the counts, and an answer: no |
| no number | why the thin plant pathways are thin | not recorded | the run table |
| no number | Sonnet and Gemma compared | partway | seven of ten pathways |
| 226, human part | blind reading of ten new human pathways, old code against new | start | the runs, the blind folders and the script counts |
| outside review, reader B | an expert's own account of six pathways, before seeing ours | start | nothing; its six pathways are left out of the review |
| outside review, reader A | an expert's verdict on four of our finished pathways | partway | its own account of the four, written before it saw ours; no verdict |
| outside review, reader C | an expert's verdict on the last two pathways, and the end of the review | partway | the 12 rendered pathways and the readers' own accounts; no verdict |

If only one is done by hand, the map listing (128 and 151) decides the most missing steps.
Added 2026-12-26: for closing gaps, 154 decides the most (33 of 76 real gaps in job 201).

## Stopped at the start

**128. KEGG map tool.** When the search opens a KEGG map it shows only the first 20 reactions. The job was to show the ones the pathway needs, and to say how many were left out.
- Files: `slim/t2pw_slim/llm/agent_map.py`, `slim/t2pw_slim/llm/agent_tools.py`. Branch `slim/fetch-j128`, empty.
- Got to: reading the code. No edit.
- Left: the listing. Job 150 later built this same brief without being stopped (branch `slim/fetch-j150`, three commits). It was not merged: on 48 pathways it offered 48 known steps against 80 today, and it lost a right step. Start from 151 instead.

**151. KEGG map tool, simple form.** Show every reaction on the map that the organism has a gene for, with no other test.
- Files: the same two. Branch `slim/fetch-j151`, empty. There is no `JOB.md`; the line above is the whole idea.
- Got to: reading the code. No edit.
- Left: all of it. Then count known steps offered against today's 80 on the same 48 pathways.

**152. Code searches, the model picks.** When the search loop stops with calls left, code looks up each loose end once and puts the results in front of the model.
- Files: `slim/t2pw_slim/llm/agent.py`, about 25 lines, and `slim/t2pw_slim/llm/agent_pick.py`. Branch `slim/fetch-j152`, empty.
- Got to: reading saved runs. No edit. It did settle that no real run ends on a failed model call.
- Left: the build and a live test on two pathways. Job 147 estimated about 34 known steps offered among about 212 others.

**185. Search across a break.** When the chain breaks between two molecules, look for one to three database reactions that join them.
- Files: `slim/t2pw_slim/lookup/kegg_link.py` joins by one reaction today. Branch `slim/fetch-j185`, empty. Script `fetch.py` in the scratch folder.
- Got to: the missing KEGG records are fetched and cached. No count was made.
- Left: choose three saved cases, write down the tests, count, label, then build if the count is good. The half that searches papers was never started.

**226, human part (2026-12-26).** A blind reader labels the steps of ten new human pathways and compares two builds of each. The runs themselves were not stopped.
- Files: brief `C:/t/slimfetch/read10/JOB.md`, folders `h01` to `h10` beside it, key `C:/t/slimfetch/j226/key.json` (do not open it before labelling).
- Got to: some reference pages were fetched. No label was written.
- Left: all ten rows. Six of them have no solid step on either build, so only h01, h04, h08 and h09 hold steps to label.
- Exposure, 2026-12-26: wide scans of jobs 244 and 245 opened job 226 files (27 and 30 pathway files; names, organisms, step counts, routes and the build folder were read, and five name lines of its row list). No answer key was seen. One step of one row was labelled for its place. The rows are out of both jobs. Agents and the main session of that day should not be the blind reader.

**No number. Outside review, reader B (2026-12-29).** One of four readers was to write what a proper account of six named pathways holds, from databases and its own knowledge, before seeing our files: acetaminophen (human), NAD (yeast), creatine (human), allantoin (E. coli), uridine and plastoquinol-9 (Arabidopsis).
- Files: `C:/t/slimfetch/orev/SAMPLE_RULE.md`, `sample.json`. No branch.
- Got to: the database lookups were done, the answer was stopped. The notice names no pathway and no reason.
- Left: all six, for every reader, because nobody can tell which one it was. The review goes on with the other six.

## Stopped partway

**154. Steps dashed for no gene.** Find out whether the organism really lacks the gene or our lookup missed it.
- Files: `all.json` (the steps), `rall.json` (the answers), `k59.json`, `p60.json` and the scripts in the scratch folder. Branch `slim/fetch-j154`, no change.
- Got to: all 1,508 dashed steps looked up, some without their KEGG answer. The 59 known steps sorted once, not checked: 21 real gaps, 17 our lookup missed a gene, 14 no EC number, 4 no enzyme, 3 another organism.
- Left: check that sort, sort the 60 plant steps, then try each way of finding a gene on 30 random steps and label them. No fix was measured.
- How much it decides (job 201, 2026-12-26): 33 of the 76 real gaps seen in the labelled ends are held by such a step, 19 with no gene, 14 with no EC number to look one up by. It is the largest single group. Job 201 only counted them.

**No number. Sonnet and Gemma compared (2026-12-23).** The filter ended some Sonnet runs and some of the marking.
- Files: `docs/output_quality/evidence/2026-12-23/MODEL_COMPARISON.md`.
- Got to: seven of ten pathways marked.
- Left: marking of dev24_114 and dev24_121. dev24_120 was not sent for marking. On 112 Sonnet may be scored low, because its search was cut short.

**No number. Outside review, reader A (2026-12-29).** The reader was to judge four finished pathways: caffeine and tyrosine (human), anhydro-MurNAc recycling (E. coli), 5-aminolevulinic acid (Arabidopsis).
- Files: `C:/t/slimfetch/orev/SAMPLE_RULE.md`, `C:/t/slimfetch/orev/saved/A_stage1.md` (its own account). No branch.
- Got to: the four texts and some of the pictures were opened. No verdict was written. The notice names no pathway and no reason.
- Left: the verdicts on all four, for every reader, because nobody can tell which one it was. Biotin and sucrose go on with two other readers.

**No number. Outside review, reader C, and the end of it (2026-12-29).** The reader was to judge biotin (E. coli) and sucrose (Arabidopsis), the last two of 12.
- Files: `docs/output_quality/evidence/2026-12-29/OUTSIDE_REVIEW.md`, pages in `C:/t/slimfetch/orevread`. No branch.
- Got to: judging, nothing handed in. This message does give a kind: biology.
- Left: the whole review. Reader D, on the same two, was stopped by the main session.

## Stopped at the end

**147. The search loop ends early.** A measurement of what code would find if it searched the loose ends itself.
- Files: `RESULT.md`, `measure.py`, `rows.json`, `tab.txt`, `hand.json`. Branch `slim/fetch-j147`, one docs commit. ERRORS row A141.
- Got to: all the counts. Code that adds steps by itself brings mostly noise.
- Left: the hand check has its sample in `hand.json`, but the verdict for each step was not written down. The next step was job 152.

**173. Rhea reactions the model never wrote down.** Check whether reactions a search listed, and the model ignored, are worth picking up.
- Files: `RESULT.md`, `count.py`, `count.json`, `count.txt`. Branch `slim/fetch-j173`, no change. ERRORS row A168.
- Got to: the count and the answer. 1 right and new step where the mark needed 4, so nothing was built.
- Left: 77 of the 159 candidates had no cached record and were never labelled. Low value: such a step could not become solid with today's rules.

**311. Outline first (2026-12-30).** The model writes the route it expects before the search loop, as a guess the loop then checks.
- Files: `C:/t/slimfetch/j311/JOB.md`. Branch `slim/fetch-j311`, no change.
- Got to: the first reading, after the saved run h_247. The filter gave no reason. No code, no run.
- Left: all of it. Job 312 (311 together with 310) needs it and is not started.
- Stopped again 2026-12-30 as 311b (worktree `C:/t/slimfetch/wt311b`, no change), while the coder was reading. Dispatched by mistake from a request to have subagents do HAND_JOBS.md. 310b, 154b and the thin-plant tally were sent the same way and stopped by the main session before any result; their scratch holds `STOPPED.md`.

**310. Target first (2026-12-30).** Count how often a database shows a reaction with a gene that makes the title molecule, and whether the backbone took a pathway that holds it.
- Files: `C:/t/slimfetch/j310/JOB.md` (question and marks), the coder's scripts, and raw answers in `out/`, unreviewed and not read by the main session. No branch, no code.
- Got to: the database lookups. The filter gave no reason. No `RESULT.md`, so no mark is known.
- Left: the count, then the build and its test. Job 313 (the enzyme names of that reaction in the paper query) needs it and is not started.

## Stopped, point not recorded

**No number. Why the thin plant pathways are thin (2026-12-23).** Some plant pathways end with under 3 solid steps: 38 in one set, 49 in the other.
- Files: `docs/output_quality/evidence/2026-12-23/PLANT_RUNS.md`, runs in `C:/t/plant100/p1/runs` and `C:/t/plant100/n1/runs`. No branch.
- Got to: the table of counts and the main reasons steps were dashed.
- Left: open the thin ones and say why each is thin.

## Not on this list

**150** was not stopped by a filter. It was built and then not merged because it did worse than today.
