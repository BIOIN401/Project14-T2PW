# Job 256 (b43e774d..4679db25) and the merge 410f7feb. Code review (labels are AI-made)

**APPROVE**, the two commits and the merge. The condition of review 254 is met. Nothing here blocks. One claim in the record is wrong (note 1).
Condition on the merge itself: the unit tests on 410f7feb must pass. The main session runs them. I ran them only on 4679db25: 710 passed, 0 survivors.

Steps gained 0, lost 0. SBML byte equal in 152 of 152 rows on 4679db25 and on the merge. `pathway.json` unchanged in 152 of 152.

## Marks, by my own check (`dump.py`, `compare.py`), 152 saved rows
| Mark | On 4679db25 | On the merge |
|---|---|---|
| M1 regulated enzymes printed on their box | 27 of 27, all on the same step as before; 0 of 287 links lost | same |
| M1 box names cut short by the renderer | 0 of 729 boxes | same |
| M2 enzyme names on the map or in the step's own line of `description.md` | 3977 of 3977 | same |
| M4 old description lines kept, in order | 152 of 152 | 152 of 152 against slim/loop |
| M5 description equal where no step has several enzymes | 47 of 47 | 47 of 47 |
My M2 is stricter than the coder's: the name must be in the line of its own step, not anywhere in the text.
(The coder counts 3978 pairs, I count 3977 drawn boxes after the renderer joins equal ones.)

## 1. F1 is met
- s_glutathione on the merge: the box reads "GCLC +1 more (1 of 2 without id)" and seven lines end at it. Seen in the picture.
- Two regulated enzymes in one box: "Beta / Delta +2 more". Two of two: "Alpha / Beta". No saved row has this case, so I tested literal input, and g_58 with a second link added in memory: "NATA1 / NATA2".
- I also made two enzymes regulated in every box that has two or more: 665 boxes, 0 cut short.
- The legend line appears only when a regulation line touches a box.
- The StopIteration is gone (the literal case that raised now draws).

## 2. The selfcheck: enough, as a guard on drawing, not on grouping
- It checks the list `one_box` writes. A name dropped before that is not seen. Shown: a mutant that drops the third enzyme before the box gives 0 failures.
- What still covers it: the unit test on three enzymes, and `description.md`, which reads `pathway.json` and not the box. Nothing compares the two in a run.
- The gap is small: list, hover text and count are written in one place from the same members. 5 lines is right. I would not add more.

## 3. The list in description.md: true and complete
- 729 lines for 729 steps with several enzymes on the map. Each line has exactly the enzymes of its step. No line for a step that is not drawn. Equal steps share a line, as on the map.
- Length: at most 35 lines (p_18, 4.3 of 8.6 thousand characters), 31 in four plant rows. It stands after the story and before Details, so the story is not pushed down.
- Hard to read in one place: p_10, three lines of up to 615 characters (histone methyltransferases). True, and long because the record is.
- Many lines repeat the same names (g_58: five steps "NATA1 | NATA2"). Joining them would halve some lists. Not needed now.

## 4. The merge
The text is right: both notes are in `vendor/__init__.py`, no other hand edit. Files 387, 377, 77 and 392 lines.
Both changes act together. In all 152 rows the molecules drawn small are those of slim/loop and the enzyme boxes are those of the branch.
Job 253 changes a molecule in 25 rows; 23 of them also have boxes. I drew 24 of the 25 plus two others in three trees (loop, branch, merge). 0 molecule and step pairs differ between loop and merge.

Names covered by a box painted later (rule of review 253):
| Set | slim/loop | branch | merge |
|---|---|---|---|
| 26 rows, both views, over 10% covered | 4 | 5 | 6 |
| 26 rows, both views, over half covered | 2 | 4 | 3 |
| 107 rows, default view, over 10% | 13 | - | 11 |
| 107 rows, default view, over half | 5 | - | 7 |
For the 80 rows that job 253 does not touch I used the branch's saved pictures (same model; checked byte equal on two rows).
- Over half covered: not above the higher parent. Over 10%: one above it.
- Two rows are worse than both parents: p_3 ("1 H+" of R16 lies fully under "1 NAD+" of R21, also in the default view, where neither parent has it) and p_6 ("2 H+" of R22, 21%).

## 5. Selfcheck failures
Kinds over the 152 rows on the branch: 196 lines that run through a box they do not end at, 8 overlapping boxes, 7 enzymes beside another step. All old layout faults. None is about names.
| Set | slim/loop | branch | merge |
|---|---|---|---|
| 26 rows | 55 | 31 | 30 |
| 107 rows whose map changes | 333 | - | 181 |
The merge adds one failure above both parents: p_3, the overlap named above. Against slim/loop 35 rows have fewer and 8 have more.

## Notes
1. **"211 to 205" is not real.** It is 211 and 211. The six are g_11 (4 to 0) and g_22 (2 to 0) in the coder's `info.json`. The saved pictures of both rows are byte equal before and after, and the check gives 4 and 2 on both. I did not find why the record says 0. No mark rests on it, but it must not be written in the docs.
2. **g_42 hides four more names than before.** NADPH of R9, and Oxygen, H+ and NADP+ of R24, lie fully under the side molecules of other steps. Seen in the picture (`crop_merge_g42_R24.png`). In slim/loop they can be read.
   This comes from grouping (job 251): fewer boxes, tighter columns, and `unoverlap` in `render.py` (line 2965) then gives up. I did not count this in review 254, so it is new.
   It does not block: over all rows the count is about flat, and g_43 and s_caffeine win names back (one is S-Adenosyl-L-methionine). The mend belongs in `unoverlap`, with the same fault that stopped job 253 part 2. Rows to test: g_42, p_3, p_6.
3. One molecule that inhibits two members of one box still gets the tag "same as I2" on both lines. This is F4 of review 254, not in the brief. 0 of 152 rows.
4. Two members of one box that regulate the same step still share one line, and its hover text names only the first (F5). Both are now printed on the box. 0 of 152 rows.
5. " / " is also part of some single enzyme names (p_10, p_14: "enoyl-CoA hydratase / 3-hydroxyacyl-CoA dehydrogenase"), so two regulated names could read as one. " and " would be clear. No saved row has it.

## Size
Two commits: package +43 -18, tests +16 -13. The merge adds to slim/loop: package +111 -3, tests +53.
Nothing more to delete that matters.

## What the record left out
The wrong 205, the covered names (nobody asked), and that the selfcheck gap can be shown with a mutant (it says so in words).

## Not checked
Unit tests on the merge. All 152 rows drawn on the merge: 27 were; the rest rest on equal models. A live run. Nobody read the new pages blind.
