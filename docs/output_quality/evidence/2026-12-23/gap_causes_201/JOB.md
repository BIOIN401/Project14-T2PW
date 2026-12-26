# Job 201 (MAIN JOB): why are the steps dashed that would close a real gap?

Question (NOW.md rows 51 and 52): job 199 labelled 365 loose ends. 76 are real gaps, and for 63 of them our own file already holds a dashed step on the missing side.
So most gaps are not steps we failed to find. They are steps we hold and do not trust. Which rule dashed each one, and was it right?
This is a measurement. Build nothing.

Input: docs/output_quality/evidence/2026-12-23/gap_check_199/ (labels_a.csv, labels_b.csv, where.py shows how the dashed step is found) and C:/t/slimfetch/j194hid/hidden.csv.
These labels may be used now: the check they tested is closed. The saved files they name are from job 187's base; steps changed by the merged jobs 187, 191, 192, 198 are noted, not replayed.
Saved case: fresh24_219 L-rhamnulose (1008; see also ERRORS A194), dashed though E. coli has the enzyme (P32171).

FIRST take out every end whose dashed step is dashed because no gene was found for the species. That group belongs to a job a safety filter stopped (154). Count it in one line and do nothing else with it: no lookup, no repair, no table.
Also out: Rhea reactions a tool listed and the model never wrote (stopped job 173), and the row dev24_123.

For every other gap:
1. The rule that dashed the step, from its notes and the code line (paper only with no database record, map is not the pathway's own, no link, two records disagree, lumped step, unread answer, other). One rule per step, the first that applies.
2. Was dashing it right, by the record the step cites or the record the label cites? right to dash / should be solid / unclear. Open the record.
3. If it were solid, would the loose end close, and would the largest gap or the pieces of the row change? (gap ruler: known_sort/score_real.py)
Then the same rules on a control: 60 dashed steps drawn with seed 201 from the same files that touch an end labelled exit. How many of those would each repair also raise, and how many wrongly?
Paper-only steps stay dashed: that is a standing ruling. Count them, propose nothing for them but which database could back them.

Answer wanted: a table with one row per rule: gaps it holds open, of these should be solid, control steps it would raise wrongly. And the one repair that closes most gaps, with its precision.

What settles it, set now:
- YES, worth a build: one general repair would close at least 10 of these gaps, and at least 85% of all the steps it raises (gaps and control together) are right.
- NO: no single rule reaches that. Say then what the gaps have in common, if anything.
Give every percentage with its count. Labels are yours, say so: AI-made.

Limits: C:/t/slimfetch/COMMON_LOOP.md and slim/RULES.md. Rhea, UniProt, Reactome and ChEBI may be asked, two a second at most, 300 in all, stop on a refusal. No KEGG request, no model call, no live run. Up to three processes at once, each through bounded_run.py.
Hold rows (pb36 19,20,22,24,25,28,29,31,33,36) never opened, no glob that covers them. No name or id proposed for code.
Worktree C:/t/slimfetch/wt201, branch slim/fetch-j201, for reading and running only. Report C:/t/slimfetch/j201/RESULT.md. If a safety filter stops you, record it and stop.
