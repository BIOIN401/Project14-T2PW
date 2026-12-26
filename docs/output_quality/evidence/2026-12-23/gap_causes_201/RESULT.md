# Job 201: why are the steps dashed that would close a real gap?

All step labels here are AI-made (this agent, one reader, not blind, labels.py). The gap labels they start from are job 199's, also AI-made.
Measurement only. No code changed, nothing committed. No model call, no KEGG request, no live run. 185 Rhea and UniProt requests, no refusal.

## Answer: NO

No single rule reaches 10 right ends at 85%. The join rule holds the most (12 ends) but only 6 close with a right step, and 6 of 30 steps raised are right (20%).
All three gene-backed rules together would close 12 ends with a right step, but 13 of 49 raised steps are right (27%).

## Taken out first

76 gaps in the labels (dev24_123 has none). Taken out: 33, the no-gene group of stopped job 154, with no lookup and no table.
Of the 33: 19 say no gene, 4 say no EC number so no gene could be checked, 10 are KEGG map steps with no gene and no usable EC.
I took the wider reading (ERRORS A147: job 154 is "no gene or no EC"). The last 14 are my choice; the brief says only "no gene".
3 of the 19 (1002, 1227, 1275) also hold another dashed step, but the label's record names the no-gene one.
Left: 43 gaps. No Rhea listed-and-never-written step (job 173) was met.

## One row per rule (43 gap ends)

One rule per step. An end with two steps can sit in two rows, so the rows add to 48.
y = should be solid, n = right to dash, u = unclear. "closes" = a y step stands on the missing side, written the right way.

| rule (code line) | gap ends held | gap steps y/n/u | ends a right step closes | control steps raised | of them not right |
|---|---|---|---|---|---|
| paper only, no database record (build/scope.py:241) | 12 | standing ruling, not judged | 0 | 0, nothing proposed | - |
| join of two compounds (lookup/kegg_link.py:207) | 12 | 6/5/2 | 6 | 17 | 17 (11 n, 6 u) |
| map not the pathway's own (lookup/kegg.py:312) | 6 | 3/0/3 | 3 | 11 | 9 (6 n, 3 u) |
| answer no tool backs (llm/agent_ground.py:214) | 4 | 2/2/0 | 2 | 4 | 4 (2 n, 2 u) |
| UniProt line, no direction (lookup/uniprot_path.py:153) | 3 | 2/0/0 | 3 | 0 | 0 |
| KEGG listed, model never wrote (llm/agent_pick.py:61) | 1 | 0/3/0 | 0 | 8 | 8 (7 n, 1 u) |
| no main output (llm/agent_ground.py) | 1 | 0/1/0 | 0 | 0 | - |
| no link (build/scope.py:214) | 0 | - | 0 | 3 | 3 (2 n, 1 u) |
| no dashed step on either side that fits | 9 | - | 0 | - | - |

"Two records disagree" and "lumped step" were never the first rule that applied. Lumped steps here are paper only.
The control is 60 of 67 eligible dashed steps (seed 201): 17 join, 17 paper only, 11 map, 8 listed, 4 unbacked answer, 3 no link.

## Repairs

| repair (raise every such step) | right of raised (gaps and control) | ends closed by a right step | ends closed by any raised step |
|---|---|---|---|
| UniProt line, no direction | 2 of 2 (100%) | 3 | 3 |
| map not the pathway's own | 5 of 17 (29%), 6 n, 6 u | 3 | 6 |
| join of two compounds | 6 of 30 (20%), 16 n, 8 u | 6 | 10 |
| all three | 13 of 49 (27%), 22 n, 14 u | 12 | 18 |

The UniProt repair is the only precise one, on 2 steps, and closes 3 of the 10 needed. It is the only rule with no control step, so the 100% is weak.

## Gap ruler

Largest gap from shape/gap.py over 36 rows with a known list (25 rows are plant rows with none). Pieces = groups of solid steps sharing a main molecule, over 61 rows (my own count).
Every step of the rule in those files is raised, not only the sampled ones. A smaller gap is not a right step: most raised steps were not labelled.

| raised | steps | largest gap, summed | pieces | known steps found |
|---|---|---|---|---|
| nothing | 0 | 86 | 141 | 391 |
| UniProt line | 7 | 84 | 140 | 391 |
| map | 248 | 73 | 155 | 424 |
| join | 156 | 73 | 143 | 398 |
| all three | 411 | 59 | 144 | 431 |
| right steps of my labels only (not a repair) | 15 | 81 | 136 | 398 |

Note: all three adds 40 known steps for 411 raised (10%). Rows changed are listed in score.txt.

## The saved case

fresh24_219 r5, L-rhamnulose: E. coli RhaB P32171, RHEA:20117. Should be solid. It is dashed by lookup/uniprot_path.py:153 (no direction from UniProt or neighbours).
The search loop later found KEGG R03014 for it and llm/agent.py:326 kept the old status. Same shape as A194.
pb36_32 r17 is the only other gap step where the loop later gave a filled source to a dashed step (also right). Two cases, not counted over the control, not a proposal.

## Paper only: which database could back them

12 ends, 12 distinct steps. A Rhea record opened here fits 6: RHEA:13357 (g_27 r3), 31331 (pterin r13), 32939 (choline r16), 14369 (g_60 r12), 21968 (shikimate r2), 10128 (ABA r2).
pb36_27 r3 (NAPQI and glutathione): the label cites a Reactome record, not opened. No record seen for 5: ABA r4, fresh24_202 r8 (looks wrong), g_2 r12 and pb36_34 r1 (lumped), g_59 r10.

## What the gaps have in common

Of 76 gaps, 33 are the stopped no-gene group, 9 of the other 43 have no dashed step to raise, 12 have a paper-only step (standing ruling), 9 of them with no other dashed step.
In the rest the dashed step is often a real reaction. What separates the right ones is direction and whether it belongs to the pathway.
Join and map steps cannot be told apart by their gene, because both rules require one. No test for belonging or direction was tried after the labels were seen.

## Limits

- Control "not right" includes "another pathway", which is my judgement from the pathway name and the records.
- 1112 is not a gap in today's code: r12 is already solid with a blank scope, which job 198 now reads. Kept as job 199 labelled it.
- Jobs 187, 191, 192, 198 were merged after these files. Not replayed.
- 1071: the dashed step r3 uses the same molecule under another id. 35 and 83: the dashed step is written the other way round, so it closes nothing as written.
- A few steps have no reviewed enzyme or no EC (g_98 r7, g_68 r44, creatine r11, pterin r22): judged from the step itself.
- tests/unit not run: no code changed.

Lines added and removed: t2pw_slim/ 0 and 0, tests/ 0 and 0.

ERRORS row (text only, not committed):
| A198 | Real gaps held open by a dashed step: which rule, and was it right | Job 201, AI-made labels: 43 gaps after the no-gene group; join 12, paper only 12, map 6 | No single rule: join raises 6 of 30 right, map 5 of 17, UniProt line 2 of 2 but 3 ends | closed, NO: no repair reaches 10 ends at 85% |

Scripts in this folder, in order: a.py, b.py, c.py, d.py (look), e.py (rules, exclusion, control draw, set.json), f.py g.py h.py (lookups, cache.json), labels.py, score.py (score.txt). run.sh wraps each in bounded_run.py.
