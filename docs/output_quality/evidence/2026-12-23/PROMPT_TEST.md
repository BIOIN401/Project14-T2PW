# Test of the new agent prompts (from 2026-12-25)

The question: do the new `slim-coder.md` (effort high, more checks) and `slim-reviewer.md` give better jobs than the old
ones? Use the jobs that run anyway.

- The next ten new jobs. **Odd job numbers go to `slim-coder-old`, even numbers to `slim-coder`.** Jobs already open
  finish with the coder they have.
- Do not tell the reviewer which coder file was used. The new reviewer file and CLAUDE.md apply to all ten.
- After each verdict, add one line. Count from `VERDICT.md`.

| Job | Coder file | First verdict | HIGH findings | Right steps lost that the coder did not report | Coder tokens |
|---|---|---|---|---|---|
| 167 | old | request changes, not merged | 2 | 0 (but 2 repeats counted as right, and 12 solid steps swap when ChEBI fails) | 314k |
| 168 | new | approve | 0 | 1 (h_134 r1, in a live run made after its report) | 249k |
| 169 (count, no code) | old | approve, with conditions | 0 | 0 | 203k |
| 170 | new | none: its coder reported the mark not met | - | - | 240k after round 1 |
| 171 (count, no code) | old | assumption failed, closed | 0 | 0 | 198k |
| 173 (count, no code) | old | none: stopped by a safety filter | - | - | 221k |
| 172 | new | approve, one fix first | 1 (a right human step could be turned; no saved case) | 1 dashed (g_83 r1, listed as unclear) | 343k |
| 174 | new | request changes, not merged | 1 (in job 170's code) | 0 (left out: places getting worse) | 292k |
| 175 | old | approve, one fix first | 1 (a wrong enzyme moved onto a right step) | 0 | 214k |
| 176 (count, no code) | new | approve, with conditions | 0 (33 labels to move) | 0 | 350k |

Set before the first job, not changed after:

- **Keep the new file** if HIGH findings and unreported losses are about half or less, at no more than about 1.5 times
  the tokens.
- **No clear gap:** set `effort` back to medium. Ten jobs only show a big difference.
- When the ten are done, delete `.claude/agents/slim-coder-old.md` and write the result here.

Starting point: of the 31 first reviews saved for jobs 58 to 97 (`../2026-12-21/fast/`), 2 were clean approvals, 24 had
conditions and 5 asked for changes.


## Result (2026-12-25)

**No clear gap.** Old file, 2 code jobs reviewed: 3 HIGH or must-fix findings. New file, 3 code jobs reviewed: 2. Unreported losses: 0 old, 2 new. Mean tokens 230k old, 295k new (1.3 times).
By the rule above: `effort` of `slim-coder.md` is back to medium and `slim-coder-old.md` is deleted. The verdicts from 172 on do not use the word HIGH, so a finding that had to be fixed before a merge was counted as one.