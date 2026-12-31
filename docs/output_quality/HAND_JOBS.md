

This page gives the starting points: the idea, the files, the lines of code and what to check. It does not hold finished code for the unfinished jobs, because none was written before they ended.
Written 2026-12-29 by two AI sessions from the log and the code. File paths and line numbers were checked at commit `441a7666`. The unfinished jobs' data was not opened.
Checked again 2026-12-30 at 97089ac0: every code path and line number below still holds. Jobs 310 to 313 were added that day.

## Where to start

The numbered ones need code and database lookups. They do not need you to know if a pathway is right.

| Order | Job | What you do | Needs pathway knowledge | Worth it? |
|---|---|---|---|---|
| 1 | 310 | Find the reaction that makes the title molecule first, then take the pathway that holds it | No for the count, some for the labels | It aims at the biggest fault we could name: 95 of 185 pathways do not make their own molecule. Not measured |
| 2 | 154 | Look up whether the organism has the gene | No | Best one. 33 of the 76 real gaps job 201 looked at are held by such a step |
| 3 | 311 | Let the model write the route it expects, as a guess the search loop checks | Some for the labels | Never tried. Small build |
| 4 | 313 | Use the enzyme and gene names of that reaction in the paper search | Some for the labels | After 310 |
| 5 | 312 | 310 and 311 together | Some for the labels | After both |
| 6 | 151 | Change what a KEGG map shows the model | No | Maybe. Many missed steps stand on maps, but the wider form (150) did worse than today |
| 7 | 185 | Look for a database reaction across a break | No for the count, some for the labels | Maybe. Never measured |
| 8 | 152 | Let code search the loose ends when the model stops | No | Reverted 2026-12-30. Low. About 34 known steps offered among about 212 others |
| Skip | 128, 147, 173 | Little left to do | No | See "Mostly answered" |
| Hand to someone | 226, outside review, model comparison | Read and judge pathways | Yes | See "The reading jobs" |

### What is already there

| Job | Brief | Marks | Scripts and data |
|---|---|---|---|
| 310 | `evidence/2026-12-30/hand/310_JOB.md` | in the brief, G1 and G2 | the coder's lookup scripts and raw answers in `C:/t/slimfetch/j310`. Unreviewed, and nobody has read the answers |
| 311 | `evidence/2026-12-30/hand/311_JOB.md` | in the brief, B1 to B4 | none, nothing was written |
| 312, 313 | one line each in `evidence/2026-12-30/IDEAS.md` | the shared marks there, W1 to W6 | none |
| 154 | `C:/t/slimfetch/j154/JOB.md` and `RESULT.md` | suggested below | `lookup.py`, `collect.py`, and the files named below |
| 151 | no brief, only `C:/t/slimfetch/j151/RESULT.md`. The wider form, 150, has both in `C:/t/slimfetch/j150` | none of its own | 150's scripts |
| 185 | `C:/t/slimfetch/j185/JOB.md` and `RESULT.md` | none for the count: write one first | `fetch.py`, `g.json` |
| 152 | `C:/t/slimfetch/j152/JOB.md` and `RESULT.md` | see the brief | `six.py` |

Paths under `C:/t` are on the laptop only, not on GitHub.

**The live test for 310 to 313** is ready: `evidence/2026-12-30/hand/`, same files as `C:/t/plant50/ideas`. `arm.sh` runs one side over a list of names, `cmp.py` compares old and new per pathway, `count.py` counts the faults of a saved run. They hold fixed laptop paths. The rule for the ten names and the marks are in `IDEAS.md`.


## Setup

Work on your own branch in your own folder, so nothing reaches `slim/loop` by accident and other sessions are not disturbed:

```bat
cd C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW
git fetch origin
git worktree add -b hand/j154 C:\t\hand154 origin/slim/loop
cd C:\t\hand154\slim
set PYTHONPATH=C:\t\hand154\slim
set PYTHONUTF8=1
C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW\slim\.venv\Scripts\python -m pytest -q tests/unit
```

- `PYTHONPATH` must name your folder, or the main checkout is tested instead.
- The scratch folders are only on this laptop: `C:/t/slimfetch/jNNN/`. `JOB.md` is the brief and `RESULT.md` is what was found, where they exist.
- KEGG refuses this machine when many requests go out at once. Ask it through our own code, one request at a time.
- To score one saved run: `python tests/set/score.py <run>/pathway.json <gold file>`. Compare before and after on the same runs. Two equal runs can differ, so rerun before you believe one.
- Keep a change only if it gains right steps and adds almost no wrong ones.

## The code jobs

### 310. Target first

**Outcome 2026-12-30:** closed, no. W1, W3 and W4 failed; not merged. Record: `evidence/2026-12-30/HAND_RESULTS.md`, ERRORS A234, `C:/t/slimfetch/j310c/RESULT.md`.

Find the reaction that makes the molecule of the title before a pathway is picked, then take the pathway that holds it. Today the pathway is picked by its title.

- **Code today:** `target_of` in `slim/t2pw_slim/inputs/target.py`, line 20, and `backbone` in `slim/t2pw_slim/lookup/backbone.py`, line 53.
- **Ready:** the question and two marks are in the brief: at least 8 of the 44 finished plant rows, and 9 in 10 right. The ten-name test is in `evidence/2026-12-30/IDEAS.md`, its scripts beside it in `hand/`.
- **Why it matters:** in 95 of 185 saved synthesis pathways no confirmed step makes the title molecule.

### 311. Outline first

**Outcome 2026-12-30:** closed, no. Ten-name test W1, W3, W4 each -1; not merged. Record: `C:/t/slimfetch/j311c/RESULT.md`, `evidence/2026-12-30/HAND_RESULTS.md`, `C:/t/slimfetch/j311crev/VERDICT.md`.

Ask the model for the route it expects, and show it to the search loop as a guess to check. The loop's prompt is built by `_system` in `slim/t2pw_slim/llm/agent.py`, line 69.

### 313. Paper search by enzyme and gene name

**Outcome 2026-12-30:** closed, no. Useful papers were 9.7 percent of the extras. Record: `C:/t/slimfetch/j313a/RESULT.md`, ERRORS A234.

Add the names of the enzyme and gene that 310 finds to the paper query, beside the title. **Code today:** `find_papers` in `slim/t2pw_slim/inputs/search.py`, line 231. The papers are searched before the backbone runs, so the lookup of 310 has to come first.

### 312. Both together

**Outcome 2026-12-30:** falls with 310; 311 is also closed, so nothing is left. Record: `C:/t/slimfetch/j310crev/VERDICT.md`.

310 and 311 in one build, after each has been tested alone.

### 154. Is the gene really missing, or did our lookup miss it?

**Outcome 2026-12-30:** merged, `6a62edf5`. 6 of 14 misses backed, 20 solid steps gained and 9 lost. Record: `evidence/2026-12-30/HAND_RESULTS.md`, `C:/t/slimfetch/j154frev/VERDICT.md`.

A step is faded when we find no gene for it in the organism. In a first sort of 59 known steps, 17 looked like our lookup's fault, 21 were real gaps, 14 had no EC number, 4 no enzyme and 3 came from another organism. Nobody has checked that sort.

- **Code today:** `slim/t2pw_slim/llm/agent_tools.py` line 101 (`organism_reason`) and line 130 (`_ecs`). The KEGG call is `genes` in `slim/t2pw_slim/lookup/kegg.py`, line 119. It takes EC numbers.
- **Files:** in `C:/t/slimfetch/j154`: `k59.json` (the 59), `p60.json` (60 plant steps), `all.json` (all 1,508), `rall.json` (the lookups; some have no KEGG answer).
- **Smaller version, do this first:** [the 33 that hold real gaps](https://claude.ai/artifact/K9hT8yEHdtbz4TWXMMrJkK), a page with an answer sheet. Only you can open it.

For each step:

1. Search UniProt for the organism plus the EC number.
2. No hit? Search the organism plus the enzyme's name.
3. A **reviewed** entry for that enzyme means our lookup missed it. Write down its accession.
4. Only an **unreviewed** entry: write "maybe" and its accession. Do not count it as a real gap. Most genes of maize, tomato, soybean and rice have no reviewed entry: asking for one wrongly turned down 31 of 35 plant steps in an earlier job.
5. No entry either way means a real gap. No EC number at all is its own pile.

A suggested mark, to write down before you start: if 10 or more of the 33 are lookup misses, a second lookup by name is worth coding. Fewer than that, stop.

### 151. Show more of a KEGG map

**Outcome 2026-12-30:** closed, no. 124 known steps offered against 77, but 11 lost. Cause: two cuts (A233). Record: `C:/t/slimfetch/j151c/RESULT.md`.

When the model opens a KEGG map, it only sees the first 20 reactions.

- **Code today:** `slim/t2pw_slim/llm/agent_tools.py` line 38 sets `MAP_HITS = 20`, and line 195 cuts the list.
- **The idea:** list every reaction on the map that the organism has a gene for, with no other test.
- **Check:** the same 48 pathways as job 150 (`C:/t/slimfetch/j150`). Today's list offers 80 known steps there. Job 150 offered 48 and lost a right step, so it was not merged.
- **Watch for:** very long lists for the model to read, and steps from other pathways.

### 185. Search across a break

**Outcome 2026-12-30:** closed, no. 0 right of 22 joins. Record: `C:/t/slimfetch/j185crev/VERDICT.md`, ERRORS A181 and A227.

When the chain stops at one molecule and starts again at another, look for one to three database reactions that join them.

- **Code today:** `slim/t2pw_slim/lookup/kegg_link.py`. `connect` (line 43) and `_plan` (line 64) join two molecules by one reaction. `CAP` on line 26 allows 10.
- **Ready:** 2,548 KEGG records are already saved. `fetch.py` is in `C:/t/slimfetch/j185`.
- **Left:** pick three saved pathways with a break, write down your pass mark, count what joins them, then build only if the count is good.
- **Watch for:** common molecules like glutamate, which join almost anything.

### 152. Search the loose ends when the model stops

**Outcome 2026-12-30:** merged as `5d4db4af`, then reverted in `4722f29b` after test t152: 0 right steps gained in both samples, median run time +15 percent, cost +16 percent. The first live sample had shown 5 right gained, 1 wrong, 0 right lost. Record: `evidence/2026-12-30/HAND_RESULTS.md`, `C:/t/slimfetch/j152crev/VERDICT.md`, ERRORS A226 (kept) and A232 (reverted code).

The model often says it is done with most of its searches unused.

- **Code today:** `slim/t2pw_slim/llm/agent.py` line 183 ends the loop when the model says done. `pick_up` in `slim/t2pw_slim/llm/agent_pick.py`, line 33, takes in steps the model saw and never wrote down.
- **The idea:** at that point, code looks up each loose end once and shows the model the results. The old brief guessed about 25 lines.
- **Check:** a live run on two pathways. It costs a few cents.
- **Watch for:** noise. Many loose ends are normal exits.

### Mostly answered

- **147:** measured. Code that adds steps by itself brings mostly noise.
- **173:** 1 right new step where the mark was 4. 77 of 159 were never labelled, so it is not fully closed, but they could not become confirmed under today's rules.
- **128:** built later as job 150. It offered fewer known steps than today and lost a right one.

## The reading jobs

These ask if a pathway is right. Give them to someone who knows the field, such as a labmate, rather than guess.

| Job | What they judge | Where it is |
|---|---|---|
| Outside review | 12 finished pathways, no verdict on any. The two questions to ask are in `evidence/2026-12-29/OUTSIDE_REVIEW.md` | Pages `P01` to `P12` in `C:/t/slimfetch/orevread` |
| 226, human part | Old build against new, blind. Only `h01`, `h04`, `h08` and `h09` have confirmed steps | `C:/t/slimfetch/read10`. The key is `C:/t/slimfetch/j226/key.json`: do not open it before the labels are done |
| Sonnet against Gemma | Marking of `dev24_114` and `dev24_121`, and maybe `dev24_120` | `evidence/2026-12-23/MODEL_COMPARISON.md` |

One more you can do without them: **why the thin plant pathways are thin**. Open the pathways with under 3 confirmed steps in `C:/t/plant100/p1/runs` and `C:/t/plant100/n1/runs`, read each `notes.md` and tally the reasons it gives.

## Held back on 2026-12-29



| Part | Close to | How to do it |
|---|---|---|
| Which rule faded the steps that make the title molecule | 154 | In 12 plant pathways only a faded step makes it. Read what `notes.md` says about that step and tally |
| Search for a reaction that makes a missing title molecule | 152, 185 | Look up the molecule in Rhea and KEGG for that organism, databases first and papers last |
| Where papers were lost, and why 23 pathways had none | thin plant check | Read the paper notes in each run's `notes.md` and tally |
| Why 6 pathways failed | thin plant check | `h_204`, `h_209`, `h_210`, `h_240`, `h_244`, `h_249`. Each says no paper was found |

The 12 pathways of the first row: `h_218`, `h_219`, `h_221`, `h_222`, `h_226`, `h_229`, `h_235`, `h_238`, `h_243`, `h_245`, `h_247`, `h_248`. Runs are in `C:/t/plant50/n2/runs`.

## When you finish one

## Rulings of 2026-12-30

- OpenAlex is dropped. No OpenAlex jobs.
- No extra tool calls without a measured gain in output.
- A currency-only step that makes the title triphosphate is not faded (udp2, `b2baaf84`).
- Several places on one step are fine only when that species really has them, otherwise pick one (loc3: 140 of 153 do; loc4, `45a66b72`, shows every recorded place).
