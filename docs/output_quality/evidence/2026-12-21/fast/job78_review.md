# Job 78 review: APPROVE WITH CONDITIONS (two one-line edits in `build/orient.py`, no new replay needed)

Head eca4d786. Unit tests 373 passed, 0 survivors. Merges cleanly with the current branch (job 79 touches other files).
Lines: `t2pw_slim/` +56 -20 (orient.py, 211 lines), `tests/` +30 -1. No name, id or EC added in code. Only the brief's file changed.

## Conditions before merge
1. MEDIUM, `orient.py` `_verdict`, the module loop. pb36 6 r20 is turned the wrong way: ATP + CDP -> ADP + CTP became ADP + CTP -> ATP + CDP (EC 2.7.4.6).
   KEGG's arrow is reversible. Only a deoxynucleotide module, which goes from CTP down to CDP, speaks. The kinase's written direction is the old one.
   Fix: ask modules only when both sides have a main compound: `main = _kegg_ids(pw, r.inputs)[1] and _kegg_ids(pw, r.outputs)[1]`, then `if main and own & set(rns)`.
   Tested in scratch on all 106 saved rows: only this step changes. Every other turned step with a currency-only side has an irreversible arrow behind it.
   The coder's "extra -1" here is no gain: the turned step only becomes a scorer copy of r19 (CTP -> CDP).
2. LOW, `orient.py` `one_way`, the `database` list. It tests `status == "filled"` only. A filled step can carry a paper quote
   (set32 choline r4 and r13, from the search loop), so a paper's step could be dashed. None is in a mirrored pair today.
   Fix: add `and all(e.kind == "db" for e in s.evidence)`, the test `_turn` already uses. No saved row changes.

## Your five questions
1. **Changed solid steps, my reading.** Turned, 7: six right (214 r13, r14; 214 r20, either way; 117 r8; pb36 5 r63; folate r14), one wrong (pb36 6 r20).
   Dashed, 12: eight right (204 r35; pb36 3 r24; pb36 4 r64, r83, r98; pb36 14 r53, r54, r55), three reversible (question 3), and ketone r24, where both
   directions are real (making and using ketones, same enzyme and place). The one kept there is only the first in Reactome's list. Every kept step has an enzyme.
2. **Modules over the arrow.** Fires on 4 steps in 106 rows: 1 solid (117 r8), 3 dashed. All 4 right.
   Wider test, every map these rows cite (44 maps, 829 reactions with both an arrow and a module): 7 conflicts. The module is right in 6; R09825 I could not settle.
   Folate R00943 and human R00243 are not in the list, so this rule does not touch them. A49 stays as it was.
3. **Transketolase and transaldolase.** Keep KEGG's order. RESULT.md calls it "the worse of the two", but PathBank draws two of the three pairs
   that way (r34, r21) and only the third the other way (r20 kept, r67 dashed). I tried the solid neighbours as a tie-break: two ties, one right and one wrong on
   the four undecided pentose pairs, and it would dash ketone synthesis. Do not build it. One step is better than both.
   Two compartments: the guard works where Reactome gives the place (ketone r19 cytosol and r23 mitochondrion both stay). KEGG steps have no place yet
   when orient runs, so such a pair would collapse. 0 cases in the saved rows.
4. **Paper steps.** Never turned: `_turn` needs database evidence only. Never dashed in any row. Condition 2 closes the gap.
5. **Late call: yes, and move it rather than add it.** On final payloads it dashes the same 12 steps and 6 more: 203 r83, 221 r26, dev 124 r22,
   pb36 7 r6, glutathione r70, ketone r26. Five are backwards or second copies; ketone r26 repeats a step the paper states. Found does not change.
   Late is also safer. Places are known by then. And today, if `quote_organism` dashes a paper step after its database mirror was dashed, no solid step is left (0 cases seen).
   Follow-up: drop the call in `orient()` and call `one_way` right after `quote_organism`, with run["orient"]'s lists. `run.py` is at 400 lines, so it must share existing lines.

## Numbers, rescored by me from the replay files
| set | rows | solid found | solid extra | dashed found | dashed extra |
|---|---|---|---|---|---|
| fresh24 | 23 | 83 -> 85 | 197 -> 194 | 53 -> 53 | 226 -> 227 |
| dev24 | 15 | 77 -> 78 | 203 -> 202 | 22 -> 22 | 299 -> 299 |
| pb36 | 3 to 7, 14, 21 | -2 | -7 | +3 | +7 |
| set32 | 4 | 0 | 0 | +1 | 0 |

Total: found +1, extra -11 (-10 after condition 1), wrong solid steps added 1 (0 after condition 1). The two found steps lost are ones PathBank draws backwards.
RESULT.md says fresh24 has 24 rows; it is 23, because 224 failed on a missing model reply. pb36 14 and 21 have no base replay, so they are compared with the saved run.
Not repeated: the pb36 full replays. Their cached paper search did not resolve without the settings in `.env`, which I did not load, so I rescored the coder's outputs.
Five dev24 rows the coder did not run (101, 104, 113, 118, 119) replay the same as base. Hold rows not opened. Nothing for the product owner.
