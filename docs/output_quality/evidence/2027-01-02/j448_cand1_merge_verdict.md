# Merge ruling, candidate 1: slim/fetch-j448f at ecfd9e2c (worktree C:/t/slimfetch/wtoa429)

Reviewer: fresh Opus, did not write any of the five jobs. Read only on the worktree and on C:/t/r4/out. Scripts and outputs in
C:/t/slimfetch/j448rev/: cmp1.py (solid step diff from pathway.json), bk1.py (backed recount from the scorer's row files),
compact.py, show.py, orient1.py (orient records f against g), flip1.py (direction changes), edge1.py (failure paths);
outputs cmp21-24.out, c503_*.txt, c509_*.txt, c533_*.txt, c535_*.txt, unit_cand1b.json. Every run through bounded_run.py, 0 survivors.

## Ruling: MERGE

All three STANDARD marks hold on all four pairs by my own count from the run files. No wrong solid step gets in, no right solid
step is lost, the five jobs touch disjoint files and merge cleanly, and no standing rule is broken. The report has three wrong
or missing explanations (below); none changes a mark.

## The set

- Fast-forward of slim/loop 669511fa. Nine code commits (441 A, B, C; 443; 444 + its review fix; 445 + its review fix; 446)
  and five merge commits. `git show --cc` of each merge is empty: no conflict hunks. Files per job are disjoint:
  441 proteins.py, enzyme_names.py, rhea_ec.py; 443 chebi_pick.py, compounds.py; 444 orient.py; 445 scope.py, off_route.py;
  446 rejoin.py. Nothing outside slim/.
- Lines: t2pw_slim/ +106 -17; tests/ +151 -0 (total +257 -17, matches the brief).
- Largest touched files: compounds.py 396, rejoin.py 391, scope.py 375 (all under 400). No `t2pw` import, no environment
  read, no mock or monkeypatch in the added tests. Added code holds no pathway, compound, reaction, EC or PMID: the only ids
  (C00007, cyanide, tocopherol, beta-alanine) are in comments and docstrings.
- Unit tests, PYTHONPATH and --cwd = C:/t/slimfetch/wtoa429/slim, basetemp C:/t/unit448fr/pt2: **836 passed**, FINAL SURVIVING COUNT 0.
- Each job's reviewer approved the final commit: 441 A/B (j441rev/VERDICT.md line 350, partB.md), 441 C (VERDICT_C.md),
  443, 444 (recheck of 5b89004e), 445 (re-review of dad633c7), 446.

## Interactions between the jobs (expected before reading the report, then checked)

1. 441 adds UniProt ECs to proteins; orient `_verdict` reads protein ECs (`mine`), and 444 lets one side of a step speak.
   Together they could turn more steps. Checked with orient1.py: the only new turns are 509 r28/r29 (pair 21), 509 r18/r19
   (pair 22), 533 r17/r18 (pairs 23, 24): pinoresinol to lariciresinol to secoisolariciresinol (R10227, R10228), all `possible`
   in both arms, now written in the reductase direction in f (in g they ran backwards on the wrong lariciresinol, C10646). No
   solid step changed direction except 503 (below), which is a fix.
2. 443 changes ChEBI picks, which feeds 446's `like` map (same ChEBI number). It only acts under one shared Rhea id
   (rejoin.py `_one_rhea`), so it can only join two copies of one record. Seen once: 507 pair 22 (below), a right join.
3. 445 `unchanged()` merges compound ids by KEGG id; 443 changes ChEBI, not KEGG ids, so no overlap. In 503 the two
   compound entries with KEGG C15882 (CHEBI:75920 and 75406) make the degenerate step r46 possible in f21 (as designed).
4. 444 `one_way` and 446 `rejoin` both remove copies; one_way demotes to `possible`, rejoin joins with the evidence carried.
   Nothing in the combined diff deletes an element.
5. 443's new KEGG request goes through `f.get_text`, which sits behind the machine-wide KEGG gate (http.py lines 157, 216).

Failure paths (edge1.py, literal inputs): `kegg_chebi` with no id or a non-C id returns empty; `fallback` with no link or two
linked entries falls through to the old rule; `_say` with both sides silent says nothing, and with one side on both sides of
the line says nothing; `long_name` of an EC-string protein is None. Names written another way: `_FORM` strips "(+)-alpha-",
"trans-", "11-cis-", but not "(2R,4'R,8'R)-" (primes), a harmless miss; it strips "beta-" from beta-alanine (see PO items).

## Marks, my own numbers (same scorer rows as the report, recounted by bk1.py; step diffs from pathway.json by cmp1.py)

| pair | backed f / g | judgeable f / g | unjudgeable f / g | solid f / g | solid steps gained / lost (cmp1) |
|---|---|---|---|---|---|
| 21 (old) | 254 / 254 | 305 / 305 | 41 / 35 | 346 / 340 | 6 / 0 |
| 22 (old) | 259 / 260 | 301 / 302 | 39 / 42 | 340 / 344 | 1 / 4 (the report says 5) |
| 23 (new) | 203 / 203 | 248 / 248 | 30 / 30 | 278 / 278 | 0 / 0 (4 renames, same steps) |
| 24 (new) | 199 / 199 | 241 / 240 | 33 / 33 | 274 / 273 | 1 / 0 (4 renames, same steps) |

Base arms made 0 live model calls (report; not re-read). Gap totals (gapO.out, gapQ.out): largest 1 and 0 over two on pairs
21, 22; largest 4 and 1 over two on both sides of pairs 23, 24. Titles made equal on every pair; piece totals equal
(64/64, 60/60, 69/69, 67/67).

### Mark 1 in pair 22 (259 against 260): met
The backed step missing from f22 is g22 **r6**, not r1. g22 carries ACC oxidase twice: r1 (ACC + ascorbate + O2 to ethylene +
cyanide ion + ..., KEGG R07214 + RHEA:23640) and r6 (the same with hydrogen cyanide, RHEA:23640, enzymes ACO1/2/4), both
scored backed (sly gene 100125909 for EC 1.14.17.4). In f22 job 446 joined them: r1 holds R07214 and RHEA:23640 three times,
hydrogen cyanide, enzymes p3, p7, p8, p9, and is backed. So the one backed step lost is a repeat of a backed step that stays,
named with its record (same Rhea id, same EC, same reaction). That meets the written exception.

### Mark 2: met, with a correction
Row 503 in pair 21 rises from 3 to 4 pieces (412 falls 4 to 3, so the total is equal). The report blames a branch and place
split; the run files say otherwise. f21's description lists the extra piece as "delta-tocopherol is made from
2-Methyl-6-phytylquinol (R44)": the repeat step r44 on a second compound entry for KEGG C15882. It is not a break of the main
route: g21's main route stops at HGA; f21's runs GGPP, PDP, MPBQ, gamma-tocopherol, alpha-tocopherol.

### Mark 3: met on all four pairs.

## Step tables

### Pair 21, gained solid (all row 503, Tocopherol biosynthesis, Arabidopsis; cause job 445: g21 notes dash r34 and r36 as
"no chain reaches the subject", which `_goal` forms fix)
| step | record read (evidence in pathway.json) | label |
|---|---|---|
| r34 PDP + HGA to MPBQ | RHEA:37975, EC 2.5.1.115, UniProt Q8VWJ1 (HPT1) | right |
| r35 MPBQ + SAM to DMPBQ | RHEA:37979, EC 2.1.1.295, Q9LY74 (VTE3) | right |
| r36 gamma- to alpha-tocopherol | R07236 + RHEA:24012, Q9ZSK1 (VTE4) | right |
| r38 MPBQ to delta-tocopherol | R07503 + RHEA:37987, Q94FY7 (VTE1) | right |
| r41 delta- to beta-tocopherol | R07504 + RHEA:37991, Q9ZSK1 | right |
| r44 2-methyl-6-phytylquinol to delta-tocopherol | R07503, same KEGG compound C15882 as r38's substrate | repeat |

Also in pair 21, not in the report's list (its matcher paired them by the shared Rhea id): g21 r38 gamma-tocopherol to DMPBQ
(RHEA:37983, solid) runs the cyclase backwards; in f21 it is `possible` (r42) and the forward step r43 DMPBQ to
gamma-tocopherol (R07502 "gamma-tocopherol lyase (decyclizing)" + RHEA:37983) is solid. Cause job 444 (DMPBQ has no KEGG id,
so that side is silent and the gamma-tocopherol side decides). Label: wrong-direction step out, right step in.
Lost solid: 0.

### Pair 22, gained solid
| step | record | label |
|---|---|---|
| 503 r35 FPP + IPP to GGPP | R02061 + RHEA:17653, EC 2.5.1.29 | real but another pathway (precursor supply), agree with the report |

### Pair 22, lost solid (f22's 503 search loop is shorter: agent.jsonl 18 lines against 66 in g22, so these were not found,
not dropped by code)
| step (g22) | record | label |
|---|---|---|
| 503 r39 phytyl-P + NTP to PDP | RHEA:38099 (the general NTP form) | repeat: f22 r36 keeps the same kinase step as RHEA:49276 (CTP) |
| 503 r40 PDP + NADP+ to GGPP + NADPH | RHEA:26229, EC 1.3.1.83 | wrong direction: the paper's stated r3 (R02063) and R08754-6 in the same run make PDP from GGPP; losing it is good |
| 503 r41 tyrosine + 2-OG to HPP + glutamate | RHEA:15093, EC 2.6.1.5 | repeat: f22 r7 (stated, R00734) is the same aminotransferase step |
| 507 r6 ACC oxidase (hydrogen cyanide form) | RHEA:23640, EC 1.14.17.4 | repeat, joined into f22 r1 by job 446 (backed step, see mark 1) |
The report also lists 503 r3 as lost; r3 (R02063, stated) is solid in both arms. f22 r3 gained EC 1.3.1.83 and the NADPH
cofactors; f22 r19 (phytol kinase, RHEA:38055) lacks the EC 2.7.1.182 that g22's longer loop added. Both steps stay solid.

### Pair 23: no solid step gained or lost. Row 528: four steps name oxygen as "oxygen" in f and "dioxygen" in g, same steps.

### Pair 24, gained solid
| step | record | label |
|---|---|---|
| 535 r23 sphingomyelin + H2O to N-acylsphingosine + phosphocholine | R02541, EC 3.1.4.12 | real; the row's own paper steps r12 and r17 (SM to ceramide, possible) state this conversion, so right for the row as its paper draws it, though not in the KEGG key. Not wrong by its record |
Cause (the report says "not shown"): job 444. g24 `run.orient.mirrored` = [r23] (dropped as the mirror of the paper's
ceramide + phosphocholine to SM step r10); f24 `agreed` includes r23, because SM has no KEGG id, the ceramide side speaks
and KEGG's arrow agrees, and `one_way` never drops a step KEGG agrees with.

### Counts by label (solid steps)
- Gained: right 6 (pair 21: 5 plus the forward cyclase r43), real but another pathway 1 (pair 22), right-or-another-pathway 1
  (pair 24, 535 r23), repeat 1 (pair 21 r44), wrong 0.
- Lost: wrong 2 (pair 21 backward cyclase g21 r38; pair 22 backward reductase r40), repeat 3 (pair 22), right 0.

## Findings
None blocking.
- Note 1 (report, RESULT_subset2_old.md): the 503 piece cause in pair 21 is wrong (it is the r44 repeat on a duplicate
  C15882 node), the pair 22 lost list counts r3 which is not lost, and the 507 entry names r1 where g22 r6 is the step lost.
  The conclusions stand. Fix: correct the three lines.
- Note 2 (report, RESULT_subset2_new.md): 535 r23's cause is job 444, shown by the orient records; the report says not shown.
- Note 3 (carried, pre-existing): two compound entries share KEGG C15882 in 503 (CHEBI:75920 and 75406), so r38 and r44 stay
  two solid copies of R07503 and add a piece. rejoin joins only under one Rhea id. A later job could join steps with one
  KEGG reaction id and equal KEGG compounds.
- Note 4 (small): proteins.py `FULL_EC` repeats enzyme_names.py `COMPLETE`; one could import the other (2 lines).

## What the report left out
The wrong-direction step removed in pair 21 (g21 r38); the search-loop divergence that explains the pair 22 losses; the
job behind 535 r23; the dashed lignan steps turned to their right direction in 509 and 533.

## Not checked
- I did not rerun the coder's scorer (it writes into C:/t/slimfetch/j448/); I recounted its row files and diffed pathway.json myself.
- No KEGG or Rhea request: labels rest on the record text saved in each step's evidence and the run's own notes.
- Live calls of the base arms (0) taken from the report's DONE lines, not re-read.
- The 445 name rule on saved runs beyond these pairs (its reviewer ran ~1,000 saved runs on dad633c7).

## For the product owner
- `_FORM` makes beta-alanine a form of alanine in a run titled "Alanine ..." (Greek prefix on an amino acid names another
  molecule). No saved row shows it; the 445 reviewer flagged the same limit. Keep the name rule, or ask for the ChEBI is-a route.
- Whether 535 r23 (sphingomyelinase) counts as right for "Ceramide biosynthesis" when the paper states it but the key lacks it.
