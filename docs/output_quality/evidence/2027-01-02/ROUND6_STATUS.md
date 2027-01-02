# Round 6 status (hand-check fixes). Main session log.

Order from Angad 2027-01-02: fix every fault in C:/t/slimfetch/hand/RESULT.md, retest, rerun as needed.
Plan: each job proves its change offline (no model calls) and gets a fresh Opus review. Approved branches go into one combined
branch (slim/fetch-j448). The combined branch gets the cache-replay pairs (STANDARD.md). slim/loop is merged only if the marks pass.
Reason: spend is 8.35 of Angad's 10 (C:/t/r4/log DONE total, 2027-01-02), so per-job pairs do not fit.
Usage at start: 7% weekly.

| job | fault (hand RESULT) | files | worktree | branch | state |
|---|---|---|---|---|---|
| 438 | KEGG module name match, 519 target, misleading note (6.1; 5.1; 9.1, 9.8) | lookup/kegg.py, kegg_cpd.py | wt423 | slim/fetch-j438 | coder done 6e04094b, APPROVED at 5af165d3 (j438rev) |
| 439 | KEGG module gene check by KO (542), first module order (9.4, 9.9) | lookup/kegg.py, kegg_cpd.py | wt423 | slim/fetch-j439 (from 5af165d3) | coder done ad6756d1 + 438 fix 54dd2bf7 (542 M00777 4 solid, 519 M00567 8 solid; 25 unconnected map00522 possible steps remain, pre-existing); review running |
| 440 | Reactome, Plant Reactome, AraCyc pathway finding (6.2, 6.3; 5.8) | lookup/reactome.py, plantcyc.py | wtfix | slim/fetch-j440 | **APPROVED at da8b0424** (round 7, real pair on 501/503/507/511: backed up on 503, 511; 501 losses all repeats; 503 loses 4 right via a different paper pick). Full pair run after j448b merges |
| 441 | UniProt by EC, gene synonyms, reviewed first (9.2, 9.7; 5.4) | lookup/proteins.py, sources*.py | wtloc | slim/fetch-j441 | **APPROVED at 1086a733** (trust loss 0/0, 195 gains kept, 0 new wrong) |
| 442 | Rhea no-EC records, SAM side fit (9.3; 5.6) | lookup/rhea.py | wtloc3 | slim/fetch-j442 | **APPROVED at 81f49581** (511 r8 RHEA:46100 pair fit, model confirms) |
| 443 | ChEBI tie-break by KEGG link (9.6; 5.5) | lookup/chebi_pick.py, compounds.py | wtoa429 | slim/fetch-j443 | review running (2f8d3010; 5 changes all right, 67 oxygen rows to 15379) |
| 444 | direction: Rhea-order steps, one_way (5.2) | build/orient.py | wtrhec | slim/fetch-j444 | coder done 3d89c02d, APPROVED at 5b89004e (j444rev) |
| 445 | scope by exact subject name (5.3) | build/scope.py, checks/off_route.py | wtt152 | slim/fetch-j445 | coder done 82737c20, **APPROVED at dad633c7** (7 right solid gained, 0 other pathway) |
| 446 | one reaction kept twice, cyanide vs HCN (5.9) | build/rejoin.py | wtudp2 | slim/fetch-j446 | coder done 10dbacc9, APPROVED (j446rev) |
| 447 | paper search order and MeSH (9.5; 5.7), count first (job 434 found ranking is not the short fall for names) | none (count) | none | none | done: no (MeSH+relevance gains 1 of 28 rows, mark 5; sort_cited 0). Nothing built |
Free worktrees (merged, clean): wtoa429, wtrhec, wtt152, wtudp2.

## Findings passed on from the "T2PW slim roadblocks" session (2027-01-02 04:04Z), checked in the code
1. 438 target plus one letter ("heme" takes "heme A"): real in code. Fix sent to the 439 coder: loose match only as a fallback.
2. 438 leading "(S)-" bracket stripped from the subject but not the target: real in code. Fix sent: strip only a gloss bracket after a space.
3. 438 comma split makes fragments ("3-chloro-4", "6-dimethylsalicylyl-coa" in j438/check583.txt): real. Fix sent: no split between digits.
4. 438 "A/B" titles bring both branches: a labelling point for the pairs run, not a code fault.
5. 441 EC-found entry note "its EC in organism" is not exact in rhea_ec.ec_source, so a paper-trusted EC stops being trusted: real in code. Sent to the 441 reviewer as a condition to weigh.
438 is reopened: it merges only with the fix commit on slim/fetch-j439.
- ERRORS.md row to add at merge: saved 539 VioE got Q9S3V0 (VioB) from the old name search (not job 441).
- Open for Angad (optional): with a gene given, accept an EC-found entry only if the gene loosely matches the entry's gene names.

## Combined branch slim/fetch-j448 (worktree wtudp2, from origin/slim/loop 669511fa)
Merged: 446 10dbacc9, 444 5b89004e, 445 dad633c7, 442 81f49581, 441 1086a733, 440 eb56173b. No file overlaps. Unit tests 849 passed, exit 0. Pushed.
Waiting: 443 (2f8d3010) and 439 + 438 fix (54dd2bf7) reviews, then merge them and run the cache-replay pairs.
- 443 APPROVED (2f8d3010), 439 + 438 fix APPROVED with condition (record mark 1 not met; 25 unconnected map00522 possible steps pre-existing). Both merged into j448 (29df34aa, 858 tests).
- Pair round 1 on j448 stopped after row 501: 440's solid gate dashes right AraCyc beta-oxidation steps in a real run (16/47 vs 36/47). 440 round 7 sent.
- Pair round 2 running on slim/fetch-j448b (cd8a01b3, all but 440, 850 tests), base wtrhec = slim/loop 669511fa. Arms f5-f8 / g5-g8. Row 501 check: 36/47 = base.
- For Angad: chain filter for 439 mark 1 (drops possible steps in 7 rows)? 547 move to M00346 when first module's entry step is missing? Gene check on EC-found entries (441)?
- j448b old set scored (RESULT_old.md): backed +7 and +5, share up, gaps pass, coverage 170/155 and 173/160; pieces +3 each (mark 2 under review, j448rev/VERDICT_old.md). Flag: 503 r7 RHEA:61248 wrong record from 442 pair route -> 442 part D sent.
- 440 old-set pairs (f9/g9, f10/g10) running; j448b new set (f7/g7, f8/g8) running.
- 442 part D APPROVED at 5ccaa3e9 (pair_tie: 10 ties to no pick, 0 lost). Open for Angad: require record EC to match the step on single pair fits (closes the single-fit gap, drops right 412 r2).
- Plan: after the mark-2 ruling, final pair run on slim/fetch-j448d = slim/loop + all nine (442 at 5ccaa3e9, 440 at da8b0424) against slim/loop; merge only that.
- Mark 2 ruled PASS on old pairs 5/6 (j448rev/VERDICT_old.md, approve with conditions: correct lost-step labels; flag 1 effect noted, fixed by 442 D).
- FINAL run started: slim/fetch-j448d c9516d46 (all nine, 859 tests), old arms f13/g13, f14/g14 and new arms f15/g15, f16/g16, base wtrhec. Superseded arms f7-f10/g7-g10 held.
- Open for Angad from the review: should a place split with no transport count as a break (base does it too)? Should mark 1 cover direction errors when the Rhea record is undirected (519 r24)?
- FINAL old set scored (RESULT_final_old.md): backed +15 / +11, share up, gaps pass, coverage 172/155, 174/160. Fails: mark 1 pair 13 (411 r23 CDP-choline hydrolysis, search loop), pair 14 (403 r6 alanine DH RHEA:18405 pair fit, no hsa gene); mark 2 pair 13 (504 title lost: base made it only through R03816 backwards; 403 place cut malonyl-CoA). 503 r7 right step lost both pairs (possible, no record, after 442 D).
- 442 part E sent: organism gene check on pair-found records; trace 503 r7. Worktree wtoa429 on slim/fetch-j442.
- 442 part E: nothing built. EC gene gate refuses right steps about as often as wrong (412 r2, 504 r1, 514 cephalosporin steps, 530, 548), so not built. 503 r7 loss: extraction labelled it "neighbour" in f13/f14 (core in g13), quote_org.kegg_lines skips neighbour steps; a model-path effect, not 442.
- FINAL new pair 15 scored (RESULT_final_new.md): backed +11, share 81.4% (unj 75) vs 81.9% (unj 30), coverage 182/171, gaps better (1/0 vs 4/1). Fails: mark 1 (530 r9 no ath gene via 442/443; 534 r11 wrong direction; 543 r37/38/42 direction), mark 2 (528 R12401 dashed, cuts sitosterol end); 553 DXS key step lost.
- All-nine branch j448d fails. Next: score pair 7 (no 440) and map each failure to the no-440 pairs, then choose the merge subset and run its second pair.
- No-440 pair 7 scored (RESULT_subset_new.md): fails mark 1 (530 r9 pair fit, 543 r4 no mthz gene) and mark 2 (543 CO to acetyl-CoA lost). So 438/439, 440, 442 implicated.
- SUBSET run started: slim/fetch-j448e cd211829 = slim/loop + 441, 443, 444, 445, 446 (834 tests), worktree wtoa429, arms f17-f20 / g17-g20, CAP 9.50.
- Sent: 442 part F (pair fit with no organism gene confirms nothing alone; measure first, worktree wtloc), 439 coder trace of 543 (TRACE543.md, read-only).
- 543 trace (j439/TRACE543.md): lost steps come from kegg_parse.parse_module dropping "+" groups (M00377 acetyl-CoA step; M00012 malate synthase too). Job 449 sent to the 439 coder (wt423, slim/fetch-j449 from j439). r4, r37, r38, r42 on 543 are search-loop or paper steps, not module code.
- 442 part F: not committed (softer gate dashes 8 right steps). Cause: a pair-found Rhea id set early makes the later KEGG compound check skip the step. Part G sent: pair fit as last resort (KEGG check first), quote_org.py allowed, worktree wtloc.
- 08:28Z Angad (via t2pw channel) approved repairing two 441 faults found by job 450 (552 loses P39639; 49 enzymes keep KEGG systematic titles). Both confirmed in code (enzyme_names.py:49). 441 part C sent (worktree wtt152).
- Subset runs (f16-f20, g17-g20) HELD: they include unrepaired 441, so they will not count. Spend 9.029, over the 9.00 stop that j450/RESULT.md says Angad keeps (I had set CAP 9.50 on the belief the limit was 10). No more fix-arm spend until Angad confirms the cap.

## 02:31 local (08:31Z)
- Spend ruling relayed from Angad: "u can spend as much as needed". The 9.00 stop was only job 450's. Keep runs to what the fixes need and log the total (9.029 now). Next runs use CAP=20.00.
- Subset arms f17-f20, g17-g20 stay held (441 unrepaired). Tasks bc781xzyg, boa0db0i6 exited on the hold. bm4l0xcb4 (f16, superseded j448d) finishing its in-flight rows.
- 442 part G: not committed, commit rule not met. 0 right lost on replay of pairs 5,6,7,13,14,15; 530 r9 dashed; 403 r6 and 543 r4 not dashed (pair-only fits, no EC; g runs lack them through extraction, not 442); 503 r7 not reached (neighbour skip). Code kept in j442/*_g.py. 442 stays at part D (5ccaa3e9). 530 r9, 403 r6, 543 r4 go to the open list.
- 441 part C: 575671cd pushed (both faults repaired on replay). Sent to 441 reviewer for re-review (j441rev/VERDICT_C.md).
- 449: 605b1b8e pushed (7 modules change, pure "+" lines still unread, deviation from brief). Fresh slim-reviewer dispatched (j449rev/VERDICT.md).
- Subset rebuilt: slim/fetch-j448f ecfd9e2c = 448e + 441 C, 836 tests pass, pushed. Pairs 21/22 old (ba61zmvk7) and 23/24 new (bei7ztpg7) started 08:36Z, CAP 30 as runaway guard. 2h guard reminder trig_01XZ7yaNz6YJKfb6zGG3JWfq at 10:20Z. Old trigger trig_012Y... deleted.
- Usage: 11% weekly.
- Angad (relayed 08:30Z): "Try different things pathways too later". Plan step after the round 6 merge: a fresh run on pathways outside the old and new standard sets, each with its species given, not from hold10. It checks that the gains hold on names the fixes were not tuned on.
- 441 part C APPROVED (j441rev/VERDICT_C.md). Optional `named_by and` guard at enzyme_names.py:50 skipped for now: 0 cases in saved runs, and the j448f pair tree must not change mid-run. Open item for after merge.
- 449 APPROVED (j449rev/VERDICT.md): 10 steps gained, all right; 0 lost. Notes: no test of `whole` on mixed "+" line; 55-name replay covers 2 of 7 modules; PO question whether pure "+" lines should read as chains (M00432, M00036).
- Candidate 2 built: slim/fetch-j448g a7ee0073 = 448f + slim/fetch-j449 (438, 439, 449) + slim/fetch-j442 (part D). 855 tests pass, pushed, worktree wtj448g. Its pairs start after pairs 21-24 end (no more than 4 rows at once).
- 03:50 local: old pairs 21/22 done (g live 0, row 401 fails as always); scorer resumed -> j448/RESULT_subset2_old.md. Candidate 2 old pairs 25/26 started (bch8paqns, j448/oldG.out).
- Old pairs 21/22 scored (RESULT_subset2_old.md): all three marks pass both pairs. 21: +6 right tocopherol steps on 503 (main route reaches alpha-tocopherol), 0 lost. 22: backed 259 vs 260, the 5 lost are 4 repeats + 1 backwards step, +1 real precursor step. 503 r7 now R00734.
- 10:20Z guard: bei7ztpg7 at f24 20/30, held f24 to relaunch before the 2h limit.
- bei7ztpg7 exited on the hold; relaunching pair 24 only.
- 11:06Z: candidate 2 old pairs 25/26 done (g live 0, spend 9.139). Scorer -> RESULT_cand2_old.md (with f25/f21, f26/f22 cross-table). Candidate 2 new pairs 27/28 started (bcbv8hyi4). Guard trig_01RBVX... updated.
- Candidate 2 old pairs scored (RESULT_cand2_old.md): mark 1 FAILS pair 25 (503 r44 PDP->GGPP RHEA:26229 backwards, solid); 503 r7 R00734 solid in cand 1, dashed no record in cand 2. Marks 2, 3 pass; backed +6/+7, coverage 170/173 vs 155/160. Candidate 2 not mergeable as is. Job 451 (trace, measurement) dispatched, worktree wtj451 at 2a248d4a (cand 1 + 438/439/449, no 442 D).
- 11:45Z subset new pairs 23/24 done (g live 0); scorer -> RESULT_subset2_new.md.
- Job 451 traced: 503 r7 lost through job 438 (M00112 now taken since "/" split -> frame queries -> review replaces the TAT paper -> r7 scope neighbour -> kegg_lines skips -> dashed). Right step, named loss; backed count still rose. 503 r44 through 442 pair ask (66d03650): pair-only RHEA:64380 on r3 skips kegg_lines -> no KEGG id -> orient misses mirror. Spend 0.00012.
- Job 452 dispatched (slim/fetch-j452 from a7ee0073, wtj452): pair-only Rhea keeps the KEGG check; marks fixed in j452/JOB.md.
- Open: neighbour steps get no KEGG line (quote_org.py line 18 reason: scope/off_route read it as a pathway record). Candidate for a PO question; not built.
- Candidate 1 new pairs 23/24 scored: all marks pass (23 identical to base; 24 +1 real other-pathway step 535 r23). Candidate 1 passes all marks on all 4 pairs. Fresh reviewer dispatched for merge ruling -> j448rev/VERDICT_cand1.md. slim/loop still 669511fa, fast-forward possible.
- 11:20Z job 452 done: f9149d74 (+11 -1 t2pw_slim, +13 tests) + 52916d78 (ERRORS A242), pushed. Marks 1, 3 pass; mark 2 met on 25/26 (only r44 demoted; 4 steps gain KEGG lines, right). 27/28 replay pending (f27 16/30). Fresh reviewer dispatched -> j452rev/VERDICT.md.
- Candidate 1 MERGED: slim/loop fast-forwarded 669511fa -> ecfd9e2c and pushed (ruling j448rev/VERDICT_cand1.md: merge; 836 tests; t2pw_slim +106 -17, tests +151). Reviewer corrections to RESULT_subset2_old: the extra 503 piece is the r44 repeat; pair 22 lost 4 not 5; the lost backed step is g22 r6 (ACC oxidase repeat, joined by 446).
- Job 452 APPROVE WITH CONDITIONS (j452rev/VERDICT.md): condition is mark 2 on pairs 27/28. Reviewer replay over 8 arms: only r44 demoted, 0 gained, 0 right lost. pair_only also covers old pair-only case (PO note).
