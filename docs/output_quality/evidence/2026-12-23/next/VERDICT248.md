# Verdict, job 248: APPROVE WITH CONDITIONS (as a measurement; nothing to merge)

**Outcome by the marks: a no. M3 fails. No live test follows, and `third.sh` is not to be run on this result.**
All labels are AI-made. They were saved in `labels.csv` (time in `labels_saved.txt`) before RESULT.md, VERDICT243.md and labels233.csv were opened.

## Marks, called as written
| mark | call | numbers |
|---|---|---|
| M1 gap | met as written | mean 2.000 to 1.429, gain 0.571; smaller in 3 of 7 rows (fresh24_207, r11, r12); never above the smaller single |
| M2 pieces | met | 1.714 and 1.714; no row above its worse single |
| M3 added steps | **NOT met** | 28 added: 18 right (64%, bar 75%), 8 repeats (29%, bar 10%), 2 another pathway, 0 wrong. No right step lost |
| M4 order and self | met | 13 of 13 pairs, 26 of 26 self joins |

M3 fails however it is counted:
| count | right | repeats |
|---|---|---|
| as written, 28 entries | 18, 64% | 8, 29% |
| the two hidden summary steps left out (the SBML and the drawing do not show them) | 18 of 26, 69% | 6, 23% |
| same step in base and given counted once (23) | 14, 61% | 7, 30% |
| each row once, mean of shares (5 rows that add steps) | 70% | 25% |
| most generous: hidden sums, both side steps and one copy of 9/12 all called right | 23, 82% | 5, 18% |

The one allowed repair is not open: the right share is also under its bar, and the 8 repeats have no one cause (below).

## Labels
| no. | pair, step | label | record read |
|---|---|---|---|
| 1 | dev24_124 r6, NaAD to NAD+ | repeat of r23 | KEGG R00189 on both; UniProt P38795 has one step (RHEA:24384) |
| 2 | dev24_124 r7, nicotinamide riboside to nicotinamide | right | KEGG R01273, UniProt Q04179 (same EC, yeast), PathBank PW002421 |
| 3 | dev24_124 b.r27, NAD+ to NMN + AMP | right | RHEA:11800, UniProt P53164 yeast |
| 4 | fresh24_207 r21, PA + CTP to CDP-DAG | right | RHEA:16229, UniProt Q96BW9 human, PW000048 |
| 5 | fresh24_207 r24, DAG + ATP to PA | right | RHEA:10272, UniProt Q5KSL6 human, PW000048 |
| 6 | fresh24_207 b.r12, lysoPC to PC | right | RHEA:12937, UniProt Q6ZNC8 human (place cytosol is doubtful) |
| 7 | fresh24_207 b.r13, lysoPE to PE | right | RHEA:32995, UniProt Q6ZNC8 human |
| 8 | pb36_6 r1 | repeat of r41 | RHEA:24296 on both |
| 9 | pb36_6 r2 | repeat of b.r28 | KEGG R01397 on both |
| 10 | pb36_6 r81, "a quinone" | repeat of r37 | RHEA:30187, KEGG R01868, UniProt Q02127 |
| 11 | pb36_6 r82, ubiquinone-10 | repeat of r37 | RHEA:87711, same enzyme |
| 12 | pb36_6 b.r28 | repeat of r2 | as 9: each run has the step once, the join twice |
| 13 | pb36_6 b.r81, aminoisobutyrate to methylmalonate semialdehyde | right | RHEA:18393, Reactome R-HSA-73621 Pyrimidine catabolism lists it |
| 14 | pb36_6 b.r82, that to propanoyl-CoA | another pathway | KEGG R00922 (map 00280 only), Reactome R-HSA-70895 |
| 15, 22 | r11, GGPP to phytyl-PP | repeat, sum of the next three | KEGG R02063 comment |
| 16-18, 23-25 | r11, the three reductions | right | KEGG R08754 to R08756, UniProt Q9CA67, PathBank PW012901 |
| 19, 28 | r12, ureidoglycolate to oxalurate | right | RHEA:15329, UniProt P77555 |
| 20 | base r12 b.r11, oxalurate to carbamoyl-P + oxamate | right | RHEA:22984, UniProt Q47208, P77129, P0AAS5 |
| 21 | given r11 r14, phylloquinone + NADH | another pathway | KEGG R03816; recycles the product, no Arabidopsis entry cites it for phylloquinone |
| 26 | given r12 r12, ureidoglycolate to urea + glyoxylate | right | RHEA:11304, UniProt P77731, (S)-allantoin degradation |
| 27 | given r12 b.r4, glyoxylate to tartronate semialdehyde | right | KEGG R00013, UniProt P0AEP7 |
| lost | g_20 run two r31, indoleacetonitrile to IAA | another pathway | RHEA:45776, KEGG R03093 map 00380: auxin, not tryptophan synthesis |

Against the earlier labels: job 243 has 1 and 21 right, 13, 26 and 27 of another pathway or branch. On these 28 entries that gives 17 right, 7 repeats, 4 other: 61% and 25%, M3 also fails.
labels233 agrees on 1 and 13 and has 14 right. I changed no label.

## The repeats
- 1, 8, 10, 11: both copies already stand solid in run one alone. The join only carries them.
- 9 and 12: made by the join. Run one wrote "aspartate" (C16433), run two "L-Aspartate" (C00049), so nothing folds them. This is the known "one step written two ways" of job 243.
- 15 and 22: summary steps, already hidden by the code.
- Causes: a molecule without its stereo form (8, 9, 12), a class or a member of it (10, 11), a short text form next to the full one (1), a sum (15, 22).
- 1/r23, 8/r41 and 9/12 each cite one same record. A rule on the shared record would help single runs too. That is another job with its own false-fold test, not a repair of this one.

## The two points asked
**1. The two script fixes are true faults on their own grounds.** (`abl.py`)
- Fix 1 (`dash_unconfirmed` taken back before `mark`): I put ONE saved run through the script, with no union at all. Without the fix fresh24_207 keeps 4 of 10 and 3 of 10 solid steps, g_18 0 of 1 and 0 of 1.
  So the replay was wrong before any join. M4 (self join unchanged) was fixed before the script and demands it, and the docstring in `scope.py` says the dash runs after the last `mark`.
- The fix was not chosen for the mark: it made g_20 worse (15 to 14 solid, 1 to 2 pieces).
- Fix 2 (old `rejoined` list) changes no solid step in any pair. It only corrects `lost.txt`.
- The coder reported both. Still, M1 is met only with fix 1, and fresh24_207 is the row that turns it.

**2. What the join is worth.** Mean over the 7 rows, each once.
| | largest gap | right steps gained | other |
|---|---|---|---|
| a single run | 2.000 | - | - |
| pick the run with more solid steps (a tie counts as the mean) | 1.571 | | |
| pick by fewer pieces / fewer steps with no place | 2.214 / 2.107 | | both are worse than chance |
| the better run (needs the known list) | 1.429 | | |
| the join | 1.429 | +0.89 a row over one run, +0.64 over the pick | over one run: +0.50 repeats, +0.11 of another pathway |

- The join closed no chain that neither run had: 0 of 11 pairs. 0.571 is the value of a second try.
- Counting solid steps gets 0.43 of that 0.57. The other 0.14 is one row, fresh24_207, where both runs have 10 solid steps.
- What the join really gives is not a smaller gap but about one more right step a row, mostly side branches, and half a repeat.
- On g_20 the join is worse than the pick: 14 solid steps in 2 pieces against 15 in 1.

## join.py against the code
- It uses the code's own late rules. It has its own matching of molecules and enzymes, built on `same_molecule` and `name_key`.
- Solid in neither run: 0. Every solid step of every join has an id that was solid in its own run file (`audit.py`). The clamp never fired.
- False folds of two different steps: 0. All folds between solid and dashed copies have the same molecules (6 cases read). Molecule joins with differing ids: 2, both charge forms (phosphate, ammonia).
- Sources: 0 pieces of evidence lost, 0 new elements without a source, no KEGG cache miss.
- Order: run.py runs `one_way` before `rejoin_late`, join.py the other way round. RESULT.md says "in run.py's order". Swapped, all 13 joins have the same solid steps.

## Findings (none blocks: no code is merged)
1. **M3 failed.** RESULT.md calls it open. Fix: write the result in.
2. **join.py, `_add`: checks and notes of a dropped enzyme are not moved.** 442 checks and 278 notes point at ids that are gone; `Pathway.check()` gives 729 problems over the 13 joins and 0 on the 26 single runs.
   In a live build each would become a "Model problem" warning. Fix: pass `pm` through the same rewrite as `cm`. No solid step changes.
3. **The scope rule counts repeats of both runs before they are folded.** IAA goes from 4 to 5 uses, the hub limit, and r31 falls (rerun of `why2.py`). The coder says so. More runs raise the counts further, so three runs carry more of this risk than two.
4. given r12: r11 (dashed) and b.r12 (solid) are the same reaction with the same molecules and place, and both stay, because b.r12 also names an enzyme with EC 1.1.1.154. A reader sees one step twice. In no table.
5. "Repeats (script)" shows 5/5/5 for pb36_6 while the join holds four visible repeats more. RESULT.md says the column misses them, not how many.

## What the report left out
How little the join adds against a visible pick; that four of the repeats were already in one run; findings 2 and 4; that g_20 gets worse than its better run.

## Numbers rerun
`measure.py` from a copy in `j248rev/re/`: table, sheet, lost list, rows and all 13 joined files are the same byte for byte. A third run equal to one of the two changes nothing (13 of 13, three orders).
Unit tests on wt248: 708 passed, 0 survivors. Lines added and removed: 0 and 0 in `t2pw_slim/`, 0 and 0 in `tests/`. Worktree clean.

## Not proven, not checked
- Three real runs were not tested, there is no third equal run. The pairs are few: 7 rows, and only 3 move.
- `third.sh` was read, not run. Steps with no place and the enzyme of each step were not checked one by one.

## For the product owner
Point 6 of the task holds only if all marks are met, so I name no live test. If Angad wants joining for the extra right steps rather than the gap, that is a new question with new marks:
the join against "the run with more solid steps", on visible repeats and right steps gained. At $0.01 to $0.02 a run, 10 rows with 3 runs is $0.30 to $0.60, over the $0.15 cap.
