# Job 452 review: pair-only Rhea record no longer closes a step to kegg_lines

Verdict: **APPROVE WITH CONDITIONS**. Condition: mark 2 for pairs 27 and 28 (replay when their arms finish), as the brief fixed it. Diff, mark 1 and mark 3 pass. The 25/26 replay is sound.

Branch slim/fetch-j452, f9149d74 + 52916d78 on a7ee0073. Worktree C:/t/slimfetch/wtj452 left clean.

## What I expected before the run
The guard lets a step whose only db record is a Rhea record with a "chebi:" note reach one_reaction. I expected it to: (a) add KEGG lines to such steps, (b) let one_way see the mirror of 503 r3, (c) possibly join a step into a KEGG twin via _absorb, (d) on a failed lookup, put the step in kegg_unchecked. Risk: widening to steps with other db evidence, or losing a step by a join.

## How the guard matches the way rhea.py writes its records
- `apply()` (rhea.py:171) writes the Rhea evidence note as the query that found the fit: "uniprot:..", "ec:..", or "chebi:A chebi:B".
- A "chebi:" note comes from two places: `queries()` (rhea.py:107) when the step has no UniProt accession and no full EC, so the pair is the only query (the old behaviour), and the job 442 extra ask (rhea.py:327-334, `pq != qs`). The by_pair pick confirmed by the LLM (rhea.py:361-372) and the 442c polymer path also keep "chebi:".
- `pair_only` requires every db evidence on the step to be Rhea, with the step's own accession and a "chebi:" note. Any KEGG line, any enzyme-query Rhea record, a search-loop Rhea line (note "Rhea reaction .., found by the search loop", as on 503 r44), or a rhea_ec fill ("Rhea .., EC ..") makes it False. It does not widen to steps with other database evidence. It also needs at least one db evidence, which is stricter than the part G copy.
- It does cover the old case too (the pair used as the only query), not just the 442 ask. 4 of the 5 KEGG lines in f25 come from that case (403 r8, 508 r11, 508 r14, 523 r9: ec [], no UniProt, the note says so). Part G had the same scope (its `late()` only picked out the 442 ask for the EC-gap dash). This is a note. Across 8 arms these steps only gain a KEGG line, and none changes status.

## My replay (independent of replay452.py)
Script C:/t/slimfetch/j452rev/rv.py. Code trees exported with git archive (base = a7ee0073, new = HEAD) into j452rev/base and j452rev/new. On each saved pathway.json it runs kegg_lines, one_way, rejoin_late, scope.mark, dash_unconfirmed and join_repeats, reading only the main HTTP cache through an offline fetcher. Both runs went through bounded_run, exit 0, 0 survivors. 240 rows each, 0 crashes. Arms f25, f26 (named), plus g25, g26, f21, f22, f23, f24 (not named by the coder). Outputs: base.tsv, new.tsv.
My replay covers 3 more later stages than the coder's (rejoin_late, mark, join_repeats), and the result is the same. The only row whose status changes in any arm is f25 503.

### Steps that left the solid set (judged first)
| arm | row | step | was | now | label | record read |
|---|---|---|---|---|---|---|
| f25 | 503 Tocopherol (Arabidopsis) | r44 PDP + NADP+ -> GGPP + NADPH (RHEA:26229, filled, search loop) | filled | possible, orient.mirrored [r44] | repeat (backwards copy of r3) | KEGG R02063 (cache): geranylgeranyl reductase, GGPP + 3 NADPH -> phytyl diphosphate, EC 1.3.1.83; r44 is the same reaction read PDP to GGPP |

Right solid steps lost: 0. No step was removed or joined in any arm.

### Steps that joined the solid set
None in any arm.

### Record-only changes (the step stays solid and gains a KEGG line)
| arm | row | step | KEGG line | record label | note |
|---|---|---|---|---|---|
| f25 | 503 | r3 GGPP -> PDP (RHEA:64380, the 442 ask) | R02063 | right | record read (cache) |
| f25, g25, f21 | 403 Pyruvate metabolism (human) | r8 malonate + ATP + CoA -> malonyl-CoA | R12300 | right record | cache: EC 6.2.1.76, same equation. KEGG lists it under rn00061 fatty acid biosynthesis, rn01212, rn01100. Whether the step belongs to pyruvate metabolism is unclear. It was solid before too |
| f25, g25, f21 | 508 Morphine (P. somniferum) | r11 codeinone + NADPH -> codeine | R05124 | right | cache: codeine:NADP+ oxidoreductase, EC 1.1.1.247 |
| f25, g25, f21 | 508 | r14 codeinone -> neopinone | R05125 | right record | cache: EC 5.3.3.24, rn00950. Direction of the step not checked (see Not proven) |
| f25, g25, f21 | 523 Assimilatory sulfate reduction (E. coli) | r9 cysteine + H2O -> sulfide + NH4+ | R00782 | right record | cache: EC 4.4.1.1/.13/.28, rn00270 cysteine and methionine metabolism only. The step is likely real but another pathway. It was solid before too |
| f26, g26, f22 | 508 | r10 R05124, r13 R05125 | as above | right, right record | |
| f26, g26, f22 | 523 | r1 R00782 | as above | right record | |
| f23, f24 | 545 Staphyloferrin B (S. aureus) | r1 citrate synthase R00351, r7 phosphoserine hydrolysis R00582 | | not read | unnamed arm |
| f23, f24 | 548 | r2 lactaldehyde -> lactate R01446 | | not read | unnamed arm |
| f23 | 553 | r7 IPP -> DMAPP R01123, r8 GPP synthase R01658 | | not read | unnamed arm |

For all 5 reactions I read (R12300, R02063, R05124, R05125, R00782), the KEGG record's compounds match the step. The caller's "right" holds for the record match. For 403 r8 and 523 r9, KEGG's own PATHWAY lines do not list the row's pathway. That status was there before this change, so it is a note and not a finding against it.

### Failure path, run
f24 row 536: the new code asked KEGG for one pair-only step, and the offline cache missed (misses=1). The step goes to kegg_unchecked with a warn note, down("KEGG") is called, and the step keeps its Rhea record and stays solid (no diff line). kegg_unchecked is read only by step_missed for steps that dash_unconfirmed dashes, and dash_unconfirmed skips any step with r.rhea. So it is harmless. In a live run it does add "KEGG not reached" to the run's end line, for a step that was never sent to KEGG before. Part G skipped `unchecked.append` for pair steps. An empty step: no db evidence, so pair_only is False. Notes are written lower case "chebi:" by pair_query only, so no other spelling arises.

## Checks
- Correctness: every changed line read. kegg_lines has two callers (quote_org.py:168, :235). Stage order in run.py: Rhea fill, then quote organism (kegg_lines), then one_way. _absorb keeps evidence and the Rhea id when a join happens. No join occurred in the replays.
- General: no id, name or PMID added. The rule rests on the query prefix only. I tested it on 6 arms the coder did not name, with the same kind of outcome.
- Rules: quote_org.py 238 lines, rhea_comp.py 59, test 14. No t2pw import, no environment read, no mock. The test uses pure literal Reaction/Evidence. Files are inside the brief.
- Unit tests: through bounded_run, PYTHONPATH and --cwd = wtj452/slim, basetemp C:/t/unit452r/pt: **856 passed**, exit 0, FINAL SURVIVING COUNT 0.
- KEGG: no live request. All 5 records came from the main HTTP cache.

## Lines (git diff --numstat a7ee0073..HEAD)
t2pw_slim: +10 -1 (quote_org.py +3 -1, rhea_comp.py +7). tests: +14 -0. ERRORS.md +1.
Could be deleted: nothing of substance. The guard could be the one expression `pair_only(r)`, but the way it sits in the skip test is fine.

## Where RESULT.md differs or leaves things out
- Line counts: the report says t2pw_slim +11 -1 and test +13. The real counts are +10 -1 and +14.
- It presents the change as covering records from the job 442 pair ask. It also covers pair records from the old pair-only query, which is where 4 of the 5 f25 KEGG lines come from.
- It labels 403 r8 and 523 r9 "right" without noting that KEGG lists neither reaction under the row's pathway.
- It does not mention the failed-lookup path (kegg_unchecked and down for pair steps), which differs from part G.
- Its replay skips rejoin_late, mark and join_repeats. My fuller replay shows no difference.
- It did not replay the unnamed arms. I replayed 6, with no status change.

## Not proven
- 508 r14 (codeinone -> neopinone) may run against the biosynthetic direction. No record read. It was solid before, and this change only adds the KEGG line.
- Pairs 27 and 28 not replayed (arms running).
- Steady state only: the replay works on saved final states, not a mid-run state. No live row was run.

## For the product owner
Should a compound-pair record from the old only-query case also be sent to KEGG? The code does so, and part G did too. The observed effect is KEGG lines only.
