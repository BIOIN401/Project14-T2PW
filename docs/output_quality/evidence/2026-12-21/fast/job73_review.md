# Review of job 73 (paper-only solid steps): APPROVE WITH CONDITIONS

The counts are sound and reproduce exactly. Section 5 must not go to the product owner as written: proposal 1 is
described by a test that was almost never run, and it breaks RULES 1 without saying so. No code changed, so no unit
tests were run. All my runs were offline (cache only, 0 misses, 0 requests), 0 surviving processes. Hold rows not opened.
## What reproduces
- 271 steps, 225 extras, 18 found, all label counts, every signal row, the 23 / 18 / 2 summary count, and the 17 + 9 split.
- Selection is clean. Every evidence entry is either paper or database, so "paper plus database" hides no common-sense steps.
## Findings, by severity
1. **HIGH. "No database knows it" is mostly "never asked".** `quote_confirm._reactions` (lines 61-63) returns nothing when a
   side has no KEGG id or only cofactors. Of the 231 "unknown" steps, 153 have a side with no KEGG id, 34 have a side of
   cofactors only, 6 are partly resolved, and 38 were really asked. **In proposal 1 it is 3 of 73.** The test also adds almost
   nothing: "touches nothing" alone picks 89 steps, with it 85.
2. **HIGH. Proposal 1 touches RULES 1, and the report says only proposal 3 does.** 53 of its 73 steps have a side with no KEGG
   id. A name that did not resolve also "touches nothing", so a missing id is the main reason for the dash. It also touches
   RULES 5 (`possible` means the paper is unsure) and RULES 9 (checks only flag). Job 46 (`off_route`) is the precedent.
3. **HIGH. "2 right, 0 gold" for proposal 1 counts only labelled extras.** I read the other 32 steps. All 73: 49 bad, 14 copies
   or part steps, 10 right or gold. Four are matched gold steps (d106 r12, d106 r13, pb11 r16, s_aba r3). Two are gold steps
   the scorer misses (pb32 r8, s_kdo r3). Four are right (d106 r15, d123 r11, pb17 r12, s_creatine r3). s_aba r3 is a middle
   step of the route, so dashing it leaves a hole. The 10 copies among the labelled hits do touch the route, under other names.
4. **MEDIUM. "19 times in 20" is wrong.** It divides by gold steps lost, not by steps. 45 of the 271 steps match gold, so a
   paper-only step is an extra 5 times in 6 (dev24 11 in 12, pb 4 in 5, scored 4 in 5). The brief's "6 in 7" was about right.
5. **MEDIUM. f2 (gold step missed) is inflated.** d111 r3 to r7 are one gold step in five chain lengths. d107 r4, d110 r13 and
   d124 r1 are lumps the S5 ruling does not count. The 13 labels are about 6 gold steps.
6. **LOW.** The 3+ guard changes 12 steps in 4 rows (d105, d114, pb21, pb27). It saves 1 found, 2 gold and 1 right step and
   lets 3 bad ones through. Guards of 3, 4 and 5 differ by one step. The idea is sound, the number is not proved.
## Blind relabel: 38 rows, seed 7373, stratified by label
I had read RESULT.md, so I left out every step it names. That leaves only 6 of the 16 "wrong" rows.

| coder's label | a wrong | b | c other pathway | d vague | e right | f1 copy | f2 gold | all |
|---|---|---|---|---|---|---|---|---|
| agree | 3 of 6 | 0 of 1 | 8 of 8 | 3 of 5 | 8 of 8 | 4 of 5 | 2 of 5 | 28 of 38 |

- In four groups (bad, copy, gold, right) agreement is 31 of 38. "Other pathway" and "right, not in PathBank" can be trusted.
- "Wrong" is overstated. s_heme r13 is a copy of r23, d107 r5 is a lump the quote does state, and pb8 r2 is stated for humans.
  10 of the 16 come from three rows (d121, d122, s_histamine), so 12% is not a rate for new pathways.
- Not settled by the saved run: pb8 r2 and s_histamine r8 (host or gut microbe), d123 r11 (does yeast make ether lipids),
  d106 r14 (own reaction or a variant).
## Other claims checked
- **Scorer: true.** `score.py:162-164` skips only `possible`; `sbml.py:109` and `drawing.py:113` skip `summary_of`. "Nobody can see"
  is too strong: the chains for pb5 r4 and pb7 r20 are drawn. pb7 r20 is a database step equal to gold, hidden as a summary.
- **Section 4: file and line claims are right**, and all 12 neighbour cases are explained correctly.
- **d121 r12: true.** NH3 and NADH are dropped, so R00258 (EC 2.6.1.2) fits a dehydrogenase step. The `_paired` note accepts missing
  co-substrates on purpose, so this is a known trade-off. One case, no job of its own.
## Proposals
1. **Do not build as written. A better general form:** `off_route`'s own graph with the neighbour label replaced by "no path through
   solid steps to any database-backed step", hubs kept as links, a main compound required, 3+ guard. **30 steps, 30 extras removed,
   0 found lost.** I read all 30: 19 bad, 7 copies, 4 right or gold (d123 r11, pb17 r12, pb32 r8, s_kdo r3). No lookup, few
   lines. Dropping hubs as `off_route` does now gives 95 steps, 2 found lost and 10 labelled right or gold hits: do not. Chosen on these same rows,
   so check it on new ones. I would build this one if the owner agrees.
2. **Not yet.** 14 of its 40 steps match gold, which "0 right" hides, and 5 of 14 labelled hits are not copies (d121 r12, d107 r14).
   First make the scorer skip summary steps (18 extras, 2 found). That is a scoring ruling.
3. **No.** I agree with the coder. It is RULES 1 directly.
No proposal finds a new step. Names with no id cause much of the copy, gold-missed and "touches nothing" counts, so name resolution is the better next job.
## Conditions before this goes to the product owner
Correct findings 1 to 5 in RESULT.md, drop the words "no database knows", and replace proposal 1 with the path form and its 4 right steps.
## Only the owner can decide
- May a stated step with no solid path to a database-backed step be dashed, though the paper is sure and about the right organism?
  This changes RULES 4, 5, 6 and 9 and the job 35 ruling. RULES 1 is still touched, because an unresolved name cannot join the route.
- Should the scorer skip summary steps?
