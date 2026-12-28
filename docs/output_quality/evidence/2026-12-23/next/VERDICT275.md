# Verdict on job 275 (d1b6460f, a82e9b0f): APPROVE

No blocking finding. One smaller form is asked for (finding 1). It is written and tested: `C:/t/slimfetch/j275rev/smaller.patch`.
This approval covers the branch as it is, and the branch with exactly that patch. Labels and judgements are AI-made.
No pathway step is added or lost by this job: `pathway.json`, SBML and `pathway.svg` keep their bytes.

## Marks, my numbers against the report
| Mark | Mine (217 rows) | Report |
|---|---|---|
| M1 | 0, 0, 0. Text/chain 2289 steps, text/map 2424, chain/map 2540, from finished files only | 0, 0, 0 on 653 and 820 steps with a "+N more" box |
| M2 | 0 of 192, same hash on base and job tree (own run) | 0 |
| M3 | 0 newly cut; 14 cut before and after, none groups more steps than before | 0 |
| M4 | 0 lost from the page. 65 gone from `description.md` | 0, 65 |
| M5 | 210 rows same bytes, 7 change | same 7 |
| M6 | same hashes for sc_s_glutathione, p3_g_29, 24 on base and job tree (own `write_outputs` runs) | same, on sc_p_30 in place of 24 |
| M7 | 729 passed, 0 survivors | same |
| M8 | new side 10 of 10 right (pass is 9). Old side 0 of 10 | was waiting |
| M9 | old easier in 2 of 10 (01, 05), new in 5 (02, 03, 06, 07, 10), no difference in 3 (04, 08, 09). Pass, at the limit | was waiting |

M1 detail: my script first gave 56 mismatches (9 text/chain, 27 text/map, 18 chain/map, 2 printed words). I read each one:
- 18 (9 + 9): "cholesterol monooxygenase", a name with an unclosed bracket. My parser cut it, the files agree.
- 32 (16 + 16): one entry whose own name holds " / ". My parser cut it, the files agree.
- 6: j221_w03 R10 and R11. The entry is named "unknown"; the map's renderer prints "Unknown protein". Same entry, and so before this job.
Over the draw limit: 55 rows, 1465 told steps and 1640 chain steps compared, 0 differ.
Shared boxes: only 1 step with a twin is compared in the pool, 0 differ. So the pool says almost nothing here. See finding 3.

## Findings (none blocks)
1. **Ask: read the order from the drawing model, delete `_named`.** `describe_terms.py:49-67` is a third copy of a rule that stands in
   `drawing.py:160-184` and `onebox.py:39-40`. If either changes, text and map part again and no test fails. The patch has `one_box` keep its
   member ids in order (+1 line) and the text read them (+11 -27): 15 lines fewer in all. Checked: the same bytes in `description.md` and
   `overview.svg` on 217 of 217 rows, the same map, json and SBML on 3 real runs, same route questions, same edge cases. The order is built
   only when an enzyme is asked for, so the route question does not depend on it. One cost: if `to_drawing_model` ever raises, the
   text is lost with the map (reported by `write_outputs`), where today the text would survive.
2. **Over 40 steps a left-out dashed step can still set the lead** (`describe_terms.py:81-82`). Proved with `edge.py` case A: 41 steps, a
   regulation of Gamma on the dashed step the map leaves out. Text and chain lead with Gamma, the map with Alpha. Pool: the regulated
   set differs in 2 of 55 big rows (16, j221_w04), both by a compound, so 0 steps change. The brief says "a drawn regulation".
   Smallest fix: one function for "the part that is drawn", now written in both `drawing.draw` and `describe._enzymes`. Best after 273
   is merged. The patch does not fix it. The report names this limit.
3. **Identical steps in one box** (`edge.py` case B): R1 with Alpha and R2 with Beta share one map box "Alpha +1 more"; text and chain say Beta
   for R2. True to the file, and `Steps with several enzymes` lists both. As before this job. The report names it.
4. An enzyme ref that is no protein: the text skips it, the chain picture prints its raw id. 0 cases in 217 rows. Old behaviour.

## The 65 words gone from `description.md`
| Kind | Count | A loss for a reader of that file alone? |
|---|---|---|
| Gene that is the entry's name in another case (bioD / BioD, NMA1 / Nma1, entC / EntC) | 10 | no |
| Gene of an enzyme that is not the lead (CTH, DAO, AGXT, IDH1, CS, SHMT, XDH, VTC1) | 30 | small: its full name still stands in the file |
| EC number of a looked-up enzyme that is not the lead (EC 2.7.3.2 beside creatine kinase) | 25 | small: the name stands |
| A second name of the same entry | 0 | |
| A whole enzyme | 0 | |

`Steps with several enzymes` (job 256) is the same text in all 217 rows, so every enzyme of a step is still listed. All 65 stand elsewhere on
the page. Newly in the file: 280 names, 32 genes, 126 EC numbers. No step now leads with a bare EC number that did not before.
Weakest case: p3_g_85 R10 lost AT5G55810, the gene of its second entry, which the list knows only as "EC 2.7.7.1".
If wanted later: gene and number in that list (`describe._enzymes`, +1 line). Not a reason to hold this.

## M5, the seven chain pictures
j223_p02 R28, p3_g_29 R2, sc_p_17 R28, sc_p_30 R7, sc_s_aba R23, sc_s_carnitine R2, sc_s_glutathione R10. In each one step changes its first
enzyme. Every box and step is in the same row, order and x place, all other words are equal, and the hover text names the same enzymes.
Two are 17 px taller (p3_g_29, sc_s_carnitine), because the longer name wraps to one more line.

## Merge
`git merge-tree`: clean with dd0381ab (272) and with b2044add (273). I also put all three and the patch in one scratch tree: `description.md`
and `overview.svg` same bytes on 217 rows, all unit tests pass but one. That one (`test_short_symbol...`) needs the untracked PathBank table,
which my scratch copy lacks; the plain base copy fails it too, and it passes in wt253. Longest file then: `describe.py`, 396 lines.

## Rules and size
Added and removed against slim/loop: `t2pw_slim/` +57 -13, `tests/` +35 -1. With the patch `t2pw_slim/` is 15 lines smaller.
No name, id or gene added for a row. No `t2pw` import, no environment read, no mock, files under 400 lines, inside the brief's files.
`asked()` is the old `tag()` under a new name. It must stay, or cached route answers are lost.

## What the report left out
- M1 was read only on steps with a "+N more" box, which it says. It does not say that just one compared step has a twin.
- What the 65 lost words are.

## Not checked
- No live run, no KEGG, no model call. Rows outside the 217 were not read. Hold rows were not opened.
- Nobody read the smaller form blind. It needs none: the bytes are the same.
- I scored the blind reading from its table and the key. I did not read the ten pages again.
- The three trees were tested together only in scratch, not as a merge commit.

## For the product owner
Nothing.

Scripts: `m1.py`, `lost.py`, `m5.py`, `pool.py`, `edge.py`, `q.py`, `cmp.py`, `lead_ec.py`, all in `C:/t/slimfetch/j275rev/`.
