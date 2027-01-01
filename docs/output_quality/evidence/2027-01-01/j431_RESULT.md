# Job 431 part 1
Arms: gemma@a1 (copy of gemma@b1 cache), gemma@aw1 (copy of gemma@w1 cache). Tree C:/t/frz-7803b, P=2.
Usage before and after: 5% used. Round spend 8.35354 (unchanged, replays cost 0).
Mark 1: 60/60 DONE lines show live 0 (model calls all cached). PASS.
Mark 2: diff431.py (steps matched by KEGG reaction ids, else main compound names): 0 steps up, 0 down, 0 rows different, old 30 and new 30.
 So 30/30 old and 30/30 new identical, clean 23 all identical. PASS. DONE-line solid/total/papers also equal row by row (60/60). Solid total 620.
Notes: the first background batch was stopped by the harness time limit with 549 and 551 unfinished; rerun finished them (rows are redone from scratch, cache only).
Row 401 ends failed (0 steps) in the original b1 too, and in a1.
Scripts: all.sh, std423p.sh, std426.sh, row423.sh, row426.sh, play423.py, play426.py, diff431.py. Outputs: d_old.out, d_new.out, all.out, all2.out.
Part 2 (scoring, mark 3): not started. No ERRORS row needed from part 1.

## Part 2 (scorer: main checkout tests/set/backed.py, --frozen C:/t/slimfetch/j430/frozen, --pair, two passes; s1.out s2.out sc.out sr.out)
Pass hash (both passes, 4 batches): c2f247d3e5a5f467, 1103 answers, missed 0. Pass 1 equals pass 2.
| set | original | replay | 
| old 30 (b1 / a1) | BACKED 254/305, unjudgeable 35, solid 340 | identical |
| new 30 (w1 / aw1) | BACKED 203/248, unjudgeable 30, solid 278 | identical |
| clean 23 (w1 / aw1) | BACKED 152/183, unjudgeable 26, solid 209 | identical (hash 08170857c93ea2ff) |
| 7 repeat rows (w1 / aw1) | BACKED 51/65, unjudgeable 4, solid 69 | identical (hash 78570a890a230ace) |
PAIR lines: backed +0 in both pairs, solid 340->340 and 278->278, no step lost or added.
Mark 3 PASS (difference 0 for backed and unjudgeable, per run). b2 and w2 not needed. COVERED prints 0/0 (no gold map for these rows in the default maps); not used.
