# Job 415: the extraction reply is held to its JSON shape by the API, not only "a JSON object". Written 2026-12-31 before any run
Judged by the standard: `docs/output_quality/evidence/2026-12-31/STANDARD.md` (precision, connectivity, gap measure; coverage reported). Read it first.
Question (NOW: why are reactions not extracted): job 403 found 42 of 1,069 extracted steps dropped for an empty side (`llm/schema.py` step_from), and other replies that break the prompt's rules. Angad, 2026-12-29: "we need to enforce our json better".
Today `llm/client.py` line 204 sends `response_format: {"type": "json_object"}` for every prompt: any object passes.
Worktree `C:/t/slimfetch/wt415`, branch `slim/fetch-j415` (from slim/loop 7eb69230). Scratch `C:/t/slimfetch/j415/`.

## Build (small, general)
For the extract prompt only (the one whose reply has "steps"): send `response_format: {"type": "json_schema", "json_schema": {"name": ..., "strict": true, "schema": ...}}` built from the shape `llm/schema.py` already reads (steps with inputs and outputs as non-empty arrays of names, enzymes, quote, kind, direction fields as schema.py expects; nothing new). One schema, written once, next to schema.py or in it. If the provider refuses json_schema for this model (OpenRouter returns an error, or the reply ignores it), fall back to json_object for that call and record it.
No prompt text change (extract-3 stays: job 403's extract-4 was a no). No word lists. About 40 lines in `t2pw_slim/` at most; unit test on literal input that the schema accepts a reply schema.py reads and refuses one with an empty side.

## Test, off cached paper text (marks fixed now)
`C:/t/r4/bench.py` on the 24 papers of `C:/t/r4/bench.txt` (A1-A12, B1-B12), Gemma, **two runs a side, each run its own empty model cache** (bench.py shares Gemma's cache across arms: copy it to `C:/t/slimfetch/j415/bench2.py` with the cache dir per arm, as `C:/t/slimfetch/j412/play2.py` did for play.py). Old side: tree C:/t/frz-e3dc. New side: a frozen worktree of your commit.
Rule breaks counted with `C:/t/r4/viol.py` on each run's raw replies.
| Mark | Pass (means of two runs a side) |
|---|---|
| Precision | solid steps over paper steps (bench DONE line: solid / paper-steps) not below the old side; list solid steps lost in both new runs and found in both old runs |
| No loss | solid steps not fewer than the old side |
| Shape | steps with an empty side (viol.py "one side empty") fall; replies that fail to parse do not rise |
| Cost | per paper not above 1.2 times the old side |
Connectivity and the gap measure need whole runs: if every mark above passes, say so and stop; the main session decides on a whole-run test.
Money: stop at $0.60 for the job.

## Rules
Bounded only: `TMO=570 bash C:/t/slimfetch/run1.sh j415 <tree> <label> <script> [args]`; unit tests as in CLAUDE.md with WT=C:/t/slimfetch/wt415, temp under C:/t/slimfetch/j415/. Two benches at once at most. No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch beyond j415, wt415 and the bench papers listed in bench.txt. No KEGG call beyond the cache.
Commits: files by name, end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. No push, no merge. Weekly usage: stop at 87%. A part a safety check stops stays stopped: log it and go on.
RESULT.md in C:/t/slimfetch/j415/: lines added and removed (`t2pw_slim/`, `tests/` apart), unit test count, the marks table per run, the viol.py counts per run, cost, and whether the provider took json_schema. Reply in six lines at most.
