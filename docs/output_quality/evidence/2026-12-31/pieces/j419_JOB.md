# Job 419: would a name lookup give paper-only steps a record. Count only, written 2026-12-31 before any count
Angad, 2026-12-31: we need a way to assert a reaction probably happens in this species; "our goal is just get a proper pathway for anything the user asks about". Judged by `docs/output_quality/evidence/2026-12-31/STANDARD.md` (precision first, connectivity, gap measure; coverage reported only).
Assumption under test (NOW.md, 2026-12-31): most paper-only dashed steps lack a database record because their main compound has no ChEBI or KEGG id, so a name lookup would find the record.
Measure only: no change to any tree, no commit, no model call.
Why now: job 417 (C:/t/slimfetch/j417/RESULT.md part 3, its scripts) found 111 and 98 paper-only dashed steps per run; 85 and 74 have a main compound with no ChEBI or KEGG id. Reuse its loading code and its group A list.

## Runs
`C:/t/r4/out/gemma@o1` and `gemma@o2`, standard rows, code 123287ad, frozen tree C:/t/frz-e3dc. Every figure on both runs; say how many runs it rests on.

## Count
1. For each no-id main compound of those steps: did the run already try to resolve it, and with what answer (the run's notes, received.json, the package's own name resolution in `t2pw_slim/`; say which function)? Group: tried and nothing found; tried and refused (say the rule); not tried.
2. Rescue lookup, using the package's own lookup functions and fetcher, not a new client: try each no-id compound by its name and by plain normal forms (case, spacing, Greek letters spelled out, "-ate" against "acid", stereo prefixes such as (S)- or cis- dropped only for a second try, marked as such). Count compounds that get exactly one ChEBI or KEGG id, several (ambiguous, do not count as found), none.
3. For the steps whose compounds all now have ids: does Rhea or a KEGG reaction exist with the same two sides (main compounds by id, the job 411 conjugate group allowed)? Count steps that gain a record, and say by which try (exact name, normal form, stereo dropped). List them by row with the record id.
4. Of those that gain a record, how many would then pass the species gene check as the package runs it (EC from the record, KEGG genes by EC then KO, then reviewed UniProt), from cached answers where they exist.

## Marks (fixed now)
- No: fewer than 10 steps per run gain a record in 3. Then the assumption is wrong and is written so in NOW.md.
- Build candidate: at least 10 steps per run gain a record with exact name or normal form (not counting stereo-dropped ones). Report those that would also be solid by 4 separately.

## Rules
Network: ChEBI, Rhea and UniProt only through the package fetcher. KEGG only through the package fetcher, one request at a time, following the KEGG section of C:/t/slimfetch/COMMON_LOOP.md; never in parallel. `TMO=570 bash C:/t/slimfetch/run1.sh j419 C:/t/frz-e3dc <label> C:/t/slimfetch/j419/<script>.py` (raise TMO up to 3000 for a long lookup; split it rather than exceed that). No `&`, no `python -`, no heredoc into python, never read `.env`, in C:/t/r4/out only gemma@o1 and gemma@o2. Usage may run to 100%. Write counts into RESULT.md as each part finishes. A part a safety check stops stays stopped: log it and go on.
RESULT.md in C:/t/slimfetch/j419/. Reply in six lines at most.
