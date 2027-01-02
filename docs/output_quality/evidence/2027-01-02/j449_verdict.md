# Review of job 449 (605b1b8e), branch slim/fetch-j449, worktree wt423

Reviewer: Opus, 2027-01-02. Read-only. My scripts and outputs are in this folder. Weekly usage at review: 11%.

Scope: the diff against ad6756d1 also holds 54dd2bf7 (the job 438 fix, kegg_mod.py and test_j438.py). That commit is the
brief's stated base and was already reviewed in C:/t/slimfetch/j439rev/VERDICT.md. I judged 605b1b8e only.

## Verdict: APPROVE

No blocking finding. Every pass mark is met. 10 steps gained across 7 modules, all right by their KEGG records; 0 lost.

## What I expected before reading the report

A "+" group is a run of reactions that together make one module step; "," joins alternatives. Reading "+" changes
`parse_module`, whose route feeds six callers: `_frame` (steps added), `module_ecs` (gene check), `whole` (also_named,
backbone), `holds`, `rivals`, and `orient.module_lines` (direction). Risks: (1) a "+" group read as alternatives gives a
step with the wrong equation; (2) `whole` flips for modules that used to fail on an unreadable line, letting a module of
another clade in; (3) more module lines change orient verdicts.

## My numbers (mine.py over the coder's saved 583 module texts, mods.json)

| | count |
|---|---|
| modules | 583 |
| modules with a "+" id group | 11 |
| "+" lines | 15 (10 with a single alternative, 5 made only of "+" groups) |
| modules whose route changes | 7 |
| steps lost (old step not in new route) | 0 |
| old steps keep their order | yes, all 7 |
| steps gained | 10 |
| lines the new regex cannot read (other than pure "+") | 0 |

Pure "+" lines, still unread as before: M00036 (R07601+R07602), M00432 (R03968+R04001, R04426+R01652), M00779
(R09314+R05705+R06696), M00921 (R01658+R02003+R02061).

## Losses first

None. mine.py: no module loses an old step. Replay of the 55 names (my copy of replay.py, live requests disabled, 0 live,
0 errors, identical to the coder's after.json on every row): only 524 and 543 change; no step leaves; reached 55 of 55
before and after.

## Gained steps, labelled from the record I read

Module line from mods.json; reaction equation from the cached KEGG rn entries (slim/.cache/http, no request; rn.out), R10243
and R00472 also from the coder's saved j449/raw answers.

| module | new step (reaction) | module line | KEGG reaction equation | label |
|---|---|---|---|---|
| M00009 | R01324 | C00158 -> C00311 | C00158 <=> C00311, EC 4.2.1.3 | right (aconitase, TCA) |
| M00009 | R00267, R00709 | C00311 -> C00026 | isocitrate + NADP(NAD) <=> 2-oxoglutarate + CO2, EC 1.1.1.42 / 1.1.1.41 | right (IDH, TCA) |
| M00009 | R01700 | C00026 + C15972 -> C16254 | same compounds + CO2, EC 1.2.4.2 | right (OGDH E1, TCA) |
| M00010 | R01324 | as above | as above | right |
| M00010 | R00267, R00709 | as above | as above | right |
| M00011 | R01700 | as above | as above | right |
| M00012 | R00472 | C00024 + C00048 -> C00149 | C00149 + C00010 <=> C00024 + C00001 + C00048, EC 2.3.3.9 | right (malate synthase) |
| M00032 | R01940 | C00322 + C15972 -> C06157 | same compounds + CO2, EC 1.2.4.- | right (2-oxoadipate dehydrogenase) |
| M00129 | R10053 | C01040 -> C00072 | C01040 + C00007 <=> C00072 + C00027, EC 1.1.3.8 | right (gulonolactone oxidase) |
| M00377 | R10243 | C00237 + C00440 -> C00101 + C00024 | C00101 + C00024 <=> C00440 + C00010 + C00237, EC 2.1.1.258 2.3.1.169 | right (acetyl-CoA synthase) |

Totals: 10 right, 0 real but another pathway, 0 repeat, 0 wrong or unclear. In each case the single reaction is the net of
its "+" group (KEGG writes the group and its sum as alternatives). Direction: R10243 and R00472 are written backwards in
KEGG; the frame turns them by the module line (`_frame` line "KEGG writes the equation either way round"); probe.out and my
replay show r7 of 543 as 5-MeTHF + CO + CoA => THF + acetyl-CoA, filled, and 524 r5 acetyl-CoA + glyoxylate => malate.

Replay rows: 524 R00472 possible (map) -> filled (module), right. 543 R10243 new, filled, right.

## Pass marks (fixed in JOB.md)

| mark | result |
|---|---|
| 543 M00377 parses 7 steps, the 7th making acetyl-CoA in module direction | met |
| 524 M00012 gains malate synthase | met (possible map step -> filled module step) |
| 542 M00777, 519 M00567, 503 M00112, 511 M00109 unchanged | met (none has a "+" line; replay unchanged) |
| every changed module listed, every changed step right (0 wrong) | met (7 listed; 10 right) |
| unit tests pass | met: 830 passed, FINAL SURVIVING COUNT 0 (unit.out) |
| no file over 400 lines | met (kegg_parse.py 155) |

"Settles no" did not happen: 7 modules gain steps.

## The departure from the brief ("else the first group" dropped)

Sound. A "+" group is a chain, not a set of alternatives; `_frame` reads a reaction list as alternatives (`one_equation`).
Taking the first group as the step's reaction list would give e.g. M00921 R01658 (DMAPP + IPP -> GPP) for a line that
writes DMAPP -> GGPP; the coder's probe of that version shows a wrong step and blank steps. That would break the brief's
own "0 wrong" mark. Dropping it loses nothing: those 5 lines were unread before too. Cost: M00432 (leucine biosynthesis)
still has 1 of 3 steps, M00036 7 of 8. Reading a "+" group as a chain of its own reactions is a possible next job.

## The changed test (test_whole_module.py line 20)

No regression hidden. The old case `R00002+R00003,R00005` is now a readable line (R00005). My edge.py: `whole` on the old
case returns True, because R00005 lists no ortholog and `whole` ignores such steps (its docstring). With R00005 given an
ortholog and no gene it returns False; with genes only for the "+" group it returns False (as before, conservative). The
unreadable case the test guards is kept with a pure "+" line, which still gives not whole.

## Other callers

- `whole`: modules M00009/10/11/12/32/129/377 can now be judged whole, so `also_named` and backbone may add them. For a
  plant run on "Ascorbate biosynthesis" (g_2 in fast12) M00129 (animals) is a name candidate after M00114 (names.out).
  KEGG's COMPLETE list in the M00129 record (M00129.txt) has no ath, so I expect it stays not whole there. Not replayed.
- `orient.module_lines`: 10 more module lines give direction for these reactions on their maps. Conflicting module
  lines give no verdict (`_verdict`: mods of size 2), so no new forced turn. Not replayed.
- `module_ecs`: more ECs only make the "no gene for any step" skip rarer; the 55-name replay shows no pick change.

## Failure paths (edge.py)

Empty REACTION: []. Empty line: []. Two "+" groups only: []. `R00001,R00002+R00003,R00004`: keeps R00001, R00004.
A spaced `R00001 + R00002` reads R00001 with the wrong left side, but that is the old regex's behaviour too and no saved
module writes it (0 unreadable lines in 583).

## Notes (not blocking)

1. kegg_parse.py line 104 to 106: fine. Nothing to delete.
2. No unit test asserts `whole` on a "+,single" line now reading as whole. One assert in test_whole_module.py would pin
   the new meaning. Optional.

## Lines added and removed (605b1b8e)

t2pw_slim/: +5 -3 (lookup/kegg_parse.py). tests/: +16 -1 (new test_j449.py +15; test_whole_module.py +1 -1).
The wider diff against ad6756d1 adds 54dd2bf7: t2pw_slim/ +12 -5, tests/ +17, reviewed in j439rev.

## Rules

Files at most 400 lines: yes. No t2pw import, no environment read, no mocks: yes. Inside the brief's files (kegg_parse.py
and tests): yes. No module, reaction or id named in code; test literals only. Unit tests 830 passed, 0 survivors.

## What the report left out

- The `whole` and `orient` effects (more modules can be whole; more direction lines).
- The replay's 55 names cover only M00012 and M00377 of the 7 changed modules; TCA (p_3), lysine and ascorbate (g_2)
  names are not replayed.
- That the probe.out rows for M00779, M00921, M00432, M00036 come from the discarded version, not the final code.

## Not checked

No pipeline row (as instructed). No live KEGG page read: all checks used the saved module texts and cached reaction
entries. `also_named` and orient effects on p_3 and g_2 not replayed.

## For the product owner

Whether a next job should read pure "+" lines as chains of steps (leucine biosynthesis M00432, leucine degradation M00036).
