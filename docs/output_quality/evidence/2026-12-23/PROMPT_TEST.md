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
| 173 (count, no code) | old | none: stopped by a safety filter | - | - | 221k |

Set before the first job, not changed after:

- **Keep the new file** if HIGH findings and unreported losses are about half or less, at no more than about 1.5 times
  the tokens.
- **No clear gap:** set `effort` back to medium. Ten jobs only show a big difference.
- When the ten are done, delete `.claude/agents/slim-coder-old.md` and write the result here.

Starting point: of the 31 first reviews saved for jobs 58 to 97 (`../2026-12-21/fast/`), 2 were clean approvals, 24 had
conditions and 5 asked for changes.
