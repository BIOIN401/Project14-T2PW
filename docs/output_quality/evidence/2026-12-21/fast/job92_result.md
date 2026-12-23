# Job 92: a step only the `go` list backs must hang on the file

Branch slim/fetch-j92, worktree C:/t/slimfetch/wt87, head f529e258.
Commits: acacc995 (first build), 5bb60e9f (merge 53459393), da65170b (review fixes), 92ee68a1 (merge 23991394, job 94),
f529e258 (the rule covers go-only steps). Not pushed, not merged into slim/loop. No model calls. Hold rows and .env not opened.
Lines against 23991394: t2pw_slim +122 -21, tests +132 -0. agent.py is 367 lines.
Unit tests on the final code: 435 passed, 0 surviving processes.

## The rule now (build/scope.py)
- Covered: a step the loop added whose id its `go` tool listed, with no paper quote and no database record except Rhea's
  (a Rhea record has no pathway, as in job 94).
  - llm/agent.py marks the step's evidence note "found by the search loop (go list)" from Tools.proven, the ids `go` has
    listed. The mark counts when the kegg or rhea tool listed the same id too, and when `go` listed it in a later call.
- A covered step holds when it shares a main compound, by element or KEGG id, with a solid step that belongs. The step the
  model named is tried first; else the reason says "found by code, not named by the model". (The main session decided that a
  step may stay solid when code finds the link.)
- "subject" counts for steps of a reply that was shown no solid step. Nothing solid to join and no solid first step, or a
  step with only currency or hub compounds: judged as job 88.
- No link: possible, with a note, ids or not. It comes back when a later merge gives it one.
- Every other step is judged by job 88. Every loop step shows the model's reason, marked as its own words.
- A run whose replies never carry `joins` is judged by job 88 alone.
- The "no link found" note on quoted steps (review finding 5) is gone: by the main session's ruling they only show the reason.

## Prompt (agent-4)
`joins` with step, compound and why. Only a step with an id takes the list's name, and only for the one shared compound.
It now says that a step from a `go` list with no shared compound is drawn as possible. The three examples that named saved
pathways are placeholders. "step" and "compound" are cut at 80 letters, the reason at 200.

## Replay, 44 rows, recorded replies, no model (rp.sh, rpl.sh, cmpf.py, same83.py)
No recorded reply used `go`, so no step is covered.
- Old replies against 23991394: 0 of 44 pathways differ in any element or status, 0 links written, end statuses equal.
| Joins | solid loop steps | dashed | job 88 alone | demoted beyond job 88 |
|---|---|---|---|---|
| hand-made, true | 117 | 4 | 4 | 0 |
| never valid | 117 | 4 | 4 | 0 |
| the review's saved replays, stop number 4 (same83.py) | 89 | 4 | 4 | 0 |

## Go lists, hand-made true links (golink.py, every line marked as listed by `go`)
| Model behaviour | off caught | good lost |
|---|---|---|
| file's name used | 45 of 63 | 6 of 38 |
| Rhea's name kept | 55 of 63 | 16 of 41 |
| job 88 (its own run, 60 good incl. those in the file) | 23 of 63 | 3 of 60 |
Unchanged from the last round. The 6 lost with the file's names: RHEA:24292, 19513, 20305 (job 88's three) and three generic
forms (17533, 55616, 55620). So 22 more off caught for 3 more good lost. Code finds the link, so true links never matter here
for status; they only change the label.

## Never worsen
The earlier form (all database steps) demoted 8 real, 3 borderline and 0 off-pathway steps on the replay. The main session
narrowed the rule to go-only steps on that table. The replay now shows no change; the gain stands only on the go lists.

## Live run (main session decides, after the balance check)
Rows 204 and 120 (120 starts with no solid step in the replay).

    M=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
    git -C $M worktree add --detach C:/t/frz-f529 f529e258
    printf '204||Pterine Biosynthesis|Homo sapiens\n120||Lipopolysaccharide Biosynthesis III|Escherichia coli\n' > C:/t/slimfetch/j92/live.txt
    bash C:/t/fast/par2.sh C:/t/slimfetch/j92/live.txt C:/t/slimfetch/j92/live C:/t/frz-f529 2
    for r in 204 120; do PYTHONPATH=C:/t/frz-f529/slim PYTHONUTF8=1 $M/slim/.venv/Scripts/python.exe \
      $M/docs/pwml_recovery_sprint/evidence/bounded_run.py --label count92-$r --timeout 120 --cwd C:/t/frz-f529/slim \
      --json C:/t/slimfetch/j92/count$r.wrap.json -- $M/slim/.venv/Scripts/python.exe \
      C:/t/slimfetch/j92/count.py C:/t/slimfetch/j92/live/runs/$r; done

The loop runs only when SLIM_AGENT_CALLS is above 0 (default 40).

Count (count.py prints them and one line per step that carries a link record):
1. `go-listed, kept` and `go-listed, dashed by the link rule` (also `dashed otherwise`, `possible for its source`).
   If both are absent the model took no step from a `go` list and the run does not test the rule.
2. `rule ran` 1, `with_joins` against `proposed`.
3. `exact link`, `found by code`, `no link (dashed)`, `judged as in job 88`, `said: subject`, `first step by 'subject'`.
4. Read every dashed go-listed line: real step lost, or off-pathway caught? Pass if more off-pathway than real.
5. Read the kept go-listed lines: does the step belong?
If `exact link` adds nothing over `found by code`, the named step can be dropped.

## Not tested
- No live call. Whether the model writes joins, true ones, or uses the file's names is unknown.
- No recorded reply uses `go`, so the rule has run only on the go lists (through _take and _merge) and in unit tests.
- A full run()'s final mark() with a covered step was not run end to end (needs a model).
- A go step that a later stage gives a KEGG or Reactome record leaves the rule: by reading and unit test only.

## Weak points
- The gain comes from the strict rule (share a compound, ids or not), not from the model. The reason is shown, not checked.
- 18 of 63 off-pathway go lines share a real compound and pass.
- A chain of go steps that hangs on nothing is dashed once anything in the file is solid.
- "subject" is taken on the model's word for one reply.
- The rule was tuned on the same rows and lists the review used. No unseen set.

## Slips
`python -c 1` run once outside the wrapper in the first round (a no-op). One test edit truncated the new test file; restored
from git and redone before any commit.

## ERRORS.md row
| A72 | Reactions of neighbouring pathways from the loop's `go` lists stay solid | A GO process holds side reactions, and job 88 spares every step whose compounds have no KEGG id: 23 of 63 off-pathway go lines caught | Job 92: a loop step that only a go list backs (no quote, no record but Rhea's) must share a main compound, by element or KEGG id, with a solid step that belongs (the step the model named first), or be a first step of an empty file; the model's reason is shown on every loop step. Nothing to join, or no main compound: job 88 judges. Go lists: 45 of 63 off caught, 6 of 38 good lost. 44-row replay (no go calls): no change. An earlier form over all database steps was dropped: 8 real and 3 borderline demoted, 0 off. No live run | open until a live run |

## Scripts (C:/t/slimfetch/j92; `bash run.sh <label> <script>`)
Current: unit.sh, rp.sh + rp.py, rpl.sh + rpl.py, cmpf.py, same83.py, golink.py, count.py, out_check.py (first round).
For earlier code: edit.py to edit4.py, cmp.py, floor.py, cmpl.py, why.py, ids.py. Edits after review: fix.py to fix5.py.
