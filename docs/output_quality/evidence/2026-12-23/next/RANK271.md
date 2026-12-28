# Job 271: the nine ideas, ranked

One Opus reader who wrote none of them. **All readings, labels and "clear" or "slight" are AI-made.** Nothing in the repo changed, no model call, no KEGG call, nothing built.
I looked at both pictures of t01 t03 t06 t07 t09 and the maps of t11 t12 before any idea file (`FIRST.md`), then read t01's page text and t09's description. Counts: `chk.py`, `pool.py`, `tw.py`, `free2.py`.
"Pool" is the 217 saved open rows of `j264/rows.py` (no hold row, no 226), 106 of them with a stored main route.

## Answer

| Rank | Idea (from) | Claimed, of 12 | Checked, of 12 | Risk of showing something wrong | Lines |
|---|---|---|---|---|---|
| 1 | Chain picture right after the main route, long lists under the map (a1) | 12 | **12** (8 clear: t01 t02 t03 t04 t05 t08 t09 t12; 4 slight) | lowest: the same words in another order | 6 to 10 |
| 2 | Main route marked on the full map, nothing moves (a2 = c1) | 10 | **10** (t10 t11 have no stored route) | middle: a wrong route gets louder (t06, t01) | 30 to 45 |
| 3 | True words for where a place comes from (c2, the words only, no stars) | 11, clutter 9 | **11**, all slight | low: it takes an untrue word away | 15 to 25 |
| 4 | One enzyme name for a step in text and pictures (a3) | 10 | **10** (5 clear: t03 t04 t05 t09 t12; 5 slight) | low to middle: longer sentences | about 15 |
| 5 | On the chain picture only main route molecules keep the colour (c3) | 9, 5 clear | **9** (5 clear: t02 t04 t05 t06 t07) | middle: white can read as "less sure" | about 8 |
| 6 | The text knows the title molecule by its other names (b2) | 3 | **2** (t10 t12), but it removes a false sentence | low with an exact match | about 10 |
| 7 | One reaction told once across KEGG and Rhea (b1) | 3 | **2** (t04 t05), one of them unsure | middle: joins steps | 15 to 20 |
| last | Say when an enzyme number is not recorded in the organism (b3) | 3, one step each | 3 by its text, not checked by me | high: a missing record is no proof | 15 to 20 |

By count alone 3 (11) comes before 2 (10). I put 2 first: its gain is plain in every row, 3 changes small print.

**Build 1 and 2 first, side by side: no shared file. 4 can run beside both.** 3 and 5 wait: 3 shares `drawing.py` with 2 and `overview.py` with 4 and 5.
6 is a small repair in `describe.py`, right after 1. It is worth doing although its count is low: the sentence printed is false.

## Counts and claims, checked

- **a1: right.** Words before the first picture on the page: 152 to 878, median 260 (the proposer counted the marks of `description.md`: 161 to 911, 275). After: 63 to 206.
- **a2, c1: right.** All 56 route steps and all their links are on the maps. Wider: in 106 pool rows 1,716 of 1,716 route links, both views counted, are found exactly once. The marks to paint on exist everywhere.
  No route in the pool breaks into parts. I saw the trial maps of t02 t05 t06 t07: the route can be found in all four, in t02 only with work (it stands in two far corners, and GSH in two boxes).
- **c2: right.** 129 of 180 confirmed steps have an inferred place, 105 of these from a database record. In the pool 1,218 of 1,631 (75%). Its own "no" (under 20%) is passed.
  Missed by the proposer: the words stand a third time in `out/apart.py`, and the badge on the map carries no step id.
- **a3: right.** 67 of 180 steps differ, 9 in 5 rows lead with another entry. Not all 9 are two enzymes: t02 R8 is one enzyme spelled two ways, t01 R13 R14 a general and a narrow name. Pool: 326 of 2,591 steps, in 83 of 217 rows.
- **c3: right but for t05** (6 of 54 side boxes, not 7 of 55). Pool: 62 rows with two or more such boxes.
- **b2: two rows, not three.** The route half (stop at the title molecule) helps only runs with no stored route, so drop it. The false sentence is more common than claimed: 43 pool rows print one of the two
  sentences, and in 14 of them (12 names) a confirmed step makes the molecule under a synonym or stereo form (rough match, AI-made).
- **b1: weaker than claimed.** t07 R5 and R7: by the proposer's own printout today's rule already says yes to this pair, so a new rule is not what it lacks. t04: two names for cystathionine, twin names are row 86.
  t05 R15 and R79 are written with different electron donors (ferredoxin, NADPH), so "one reaction" is not plain. Left without doubt: t05 R29 and R80.
- **b3:** UniProt was not asked again by me. The sign accuses a step on an absence, close to A89 (e), where such steps were often right.

## Merged, dropped, closed

- a2 and c1 are one idea. From c1: lines, pills and molecule outlines, own arrowhead size, the strip caption. From a2: the "place" badges are not coloured.
- c2's stars are dropped: in the trial they sit on lines, and a star is easy to miss. The words alone mend the untruth.
- b1's t04 half is closed by row 86. b1 and b3 are not for this round.
- None of ranks 1 to 5 is closed in NOW.md or ERRORS.md. Rank 2 is not 225 (a second full picture), 232 (boxes moved) or 247, 266, 268 (dashed steps). A209 says itself that the band style marks no route.

## The five, with marks. Fix them before any code

For all: old side is `slim/loop` at the start of the job. `pathway.json` and SBML 0 changed bytes. Unit tests pass. Anything that is not a pass is a no: there is no middle field.
The reader is fresh, sees X and Y mixed, and the key is written by code. No mark asks the new side to beat the old one on right answers: row 252 could not pass such a mark.

### 1. Page order (`out/describe.py`, 387 lines; nothing else)
Glance and "Follow it", then the chain picture, the map, then the rest under the map. One line under the route says that branches and open ends follow below the map. `description.md` does not change.
With no chain picture the map takes its place. With no page nothing changes.
| Mark | Pass | No |
|---|---|---|
| Sentences of `description.md` on the page, all pool rows | each once | one lost or doubled |
| `overview.svg`, `pathway.svg`, `description.md` | 0 changed bytes | any |
| Top of the chain picture in a 1366 x 768 window | inside the first screen in 10 of 12 | 9 or fewer |
| "Which page is easier to understand in five minutes?", 12 rows | new in 8 or more, old in at most 1 | else |
| "Where does this pathway stop?", new page only, 12 rows | 11 right | 10 or fewer: the lists are then hidden |

### 2. Main route on the map (new `out/mark_route.py`, 2 or 3 lines in `out/drawing.py`, 380 lines)
A last step on the finished SVG, both views. Lines, step pills and the molecule boxes at their ends get one colour and more weight. The pairs come from `overview.chains`, so both pictures tell one route.
The colour is not that of molecules, activation or inhibition, light and dark; weight is the second sign. The arrowhead needs its own marker: today's grows with the line and hid text in the trials.
A legend entry says "main route, as in the text; its order was chosen by a model". It must be in the SVG, because `pathway.svg` is also opened alone. The strip caption (t01, t02) goes blank when the strip is not exactly the route.
**No stored route:** the map stays byte for byte as it is, with no legend entry and no mark on a guessed longest chain. 111 of 217 pool rows are such rows.
| Mark | Pass | No |
|---|---|---|
| Route links and steps marked, all pool rows, both views | all, each once | one missing |
| Marks on anything off the route, badges included | 0 | any |
| Marked steps equal the "Main route" part of `overview.svg` | all rows | any difference |
| Rows with no stored route | `pathway.svg` 0 changed bytes | any |
| Boxes, lines, labels above the legend | 0 moved; only a strip caption may go blank | any other change |
| Legend and what stands under it (63 pool rows have a panel there) | may move down together by at most one legend line, 24 px; the canvas may grow by the same | more, or panel parts moving apart |
| Selfcheck messages | no more than before | more |
| Map only, chain picture hidden: "write the steps of the main route in order", 12 rows | 11 right | 10 or fewer |
| "Which map is easier?", 12 rows | new in 9 or more, old in at most 1 | else |
| Route labels, below | at most 2 of 12 wrong | 3 or more |

**A wrong route gets louder.** The marks above cannot see that: a reader follows a wrong route just as well. So one labeller, not the reader, labels the 12 stored routes BEFORE the reading and from records only (Rhea, KEGG from cache, Reactome):
right, partly (a part is missing), or wrong (a step backwards, another pathway, not the chain of the title). Three wrong: do not merge, the fault is in the choice of route. "Partly" is reported and does not count as wrong.
Expect trouble: job 215 found 23 of 28 right, job 244 half of 12 new names wrong or partly right, though only 2 of those by direction or choice. Of the 10 routes here t06 starts backwards (b, from Reactome) and t01 starts after galactose.
Two signs code can see, to list and not to act on: the route misses the title molecule though a confirmed step holds it (3 of 106 routes, t01 is one), and a route step has no known enzyme (6 of 106; t06, but also t03, which reads well). Do not make them a rule from these two cases.

### 3. Words for a place (`out/overview.py` 392 lines, `out/apart.py`, `vendor/diagram/render.py` for a step id on the badge, `out/drawing.py` or idea 2's file)
"from the pathway" becomes "from a database" when `place_from` names a record, and "from next steps" when it names the steps beside it. One function for all three printers. With no source, or two sources on one badge, the old words stay.
On the map the words are swapped after the drawing is chosen: the score reads printed text (jobs 267 and 269). Both new texts are shorter than the old one, so the badge keeps its size. Trim `overview.py` first, it may not pass 400.
| Mark | Pass | No |
|---|---|---|
| Printed words against `place_from`, all pool rows, three printers | 0 disagree | any |
| Map: anything but the text inside place badges | 0 changed (a new hidden step id is allowed) | any |
| Chain picture: boxes, steps, names lost | 0; rows may get shorter | any |
| "Is this place from the paper, a database, or the next steps?", 10 rows, 2 each | 18 of 20 right on the new side | 17 or fewer |

### 4. One enzyme name (`out/describe_terms.py`, `out/overview.py`, `out/route.py`)
One function picks the entry by the rule both pictures share. The text says that name, then the gene of the same entry. The route question to the model keeps the old words, or every cached answer is asked again. `route.py` is touched for that alone.
| Mark | Pass | No |
|---|---|---|
| Steps where text and pictures lead with different entries, pool (326 today) | 0 | any |
| Route prompts changed | 0 | any |
| Routes newly cut to fit the word budget | at most 2 in 100 | more |
| Enzyme names or EC numbers lost from the page | 0 | any |
| "Do text and picture name one enzyme for this step?", 10 rows, one step each | 9 right on the new side | 8 or fewer |
| "Which text is easier?" | old in at most 2 of 10 | 3 or more |

### 5. Colour on the chain picture (`out/overview.py`), only after 2 has passed
Main route molecules keep the fill wherever they stand; other boxes are white with a dark outline; route arrows heavier. The caption says "coloured box = on the main route; every step here is confirmed unless dashed". No stored route: 0 changed bytes.
| Mark | Pass | No |
|---|---|---|
| Boxes with the wrong fill, all pool rows | 0 | any |
| Boxes, arrows, words moved | 0, but all may shift down together for one caption line | else |
| "Which side steps use or make a main route molecule?", grey sentences hidden on both sides, 10 rows, 2 each | 18 of 20 on the new side | 17 or fewer |
| "Is a step with white boxes confirmed?", 10 rows | 10 right | any wrong |
| "Which is easier?" | new in 7 or more, old in at most 1 | else |

### Rank 6, no reading needed
Match the title with name and synonyms, then with a name that differs only by a leading stereo mark, and name the form found. Try the exact name first: a plain "only one match" rule loses g_43 (GSH beside R-S-Glutathione).
Pass: every changed sentence in the pool read against its file, 0 name a wrong molecule, at least 10 of my 12 names mended, t08 unchanged. Else no.

## Rows free for a blind reading

Used names, each counted once: all lists and keys of jobs 251 to 263, 267 and 270 (READ251 to READ270), the 12 of 250 and the 12 of this round: 106 names. The pool has 197 names, so 93 are free; many have fewer than 3 confirmed steps.
Jobs 260 and 268 only labelled boxes or steps, no picture was read. Their names are marked "labelled" and are given to ideas where that does no harm. Row names are the keys of `j264/rows.py`.
- **Idea 2**, route of 3 or more, never read or labelled: sc_p_9 sc_p_23 sc_p_30 sc_p_35 sc_s_caffeine sc_s_catecholamine sc_s_choline sc_s_gibberellin j223_p08 j224_b_dev24_104 (29 route steps) j224_b_fresh24_219 13.
  Spare: sc_s_epoxysqualene j221_w11. **These 14 are nearly all there are: do not spend them on another idea first.** Left out as too near a used name: j224_b_pb36_27 (acetaminophen, 261), j221_w02 (sphingolipid).
- **Idea 1**, labelled: sc_p_3 sc_p_5 sc_p_10 sc_p_12 sc_p_14 02 16 17 25 sc_s_spermidine sc_s_taurine sc_s_phaseic
- **Idea 3**: p3_g_8 p3_g_23 p3_g_46 p3_g_75 p3_g_86 sc_s_sulfate sc_s_farnesene j221_w12 j224_b_dev24_103, and sc_s_carnitine (labelled)
- **Idea 4**: p3_g_7 p3_g_24 p3_g_93 j223_p09, and labelled p3_g_5 p3_g_14 p3_g_29 p3_g_95 21 j239-base_r12
- **Idea 5** has no rows of its own left. It must take ten of idea 2's rows with a reader who has not seen them, and say so. If that is not accepted, it waits for new runs.

## Not checked
Whether any route here is right (t06 and t01 are the proposers' and my reading). b's UniProt and Reactome pages. The maps of t04 t08 t10 by eye. No blind reader has seen any trial picture, and I knew which side was new.
