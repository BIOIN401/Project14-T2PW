# Verdict on job 272, commit dd0381ab (base 975ddb73)

**APPROVE.** No finding blocks. No step, id, source or word changes: the job only moves words on `pathway.html`.
Labels below are AI-made.

## Marks, counted by my own scripts
Pages rebuilt by me from `j264/out/old` with my own copy of the old tree and with wt247. All 217 rows, both sides, equal the coder's pages byte for byte.

| Mark | Needed | My number | |
|---|---|---|---|
| Sentences of `description.md` on the page | each once | 10069 in 213 pages, 0 lost, 0 doubled (the coder's 6340 comes from another way to split) | pass |
| `overview.svg`, `pathway.svg`, `description.md`, also `pathway.json`, `pathway.sbml` | 0 changed bytes | 0 in 217 rows | pass |
| Top of the chain picture on the first screen | 10 of 12 | 12 of 12 (335 to 666 px, inner height 676) | pass |
| Easier to understand in five minutes | new 8+, old at most 1 | by the letters as written: new 10, old 1, same 1 | pass, see note 2 |
| Where does this pathway stop | 11 right | 12 of 12 | pass |
| Unit tests | pass | 728 passed, 0 surviving | pass |

Words before the first picture, 213 pages: old 62 / 221 / 2234, new 40 / 85 / 212 (least, median, most).
Order on the new page, by HTML parser: words, chain picture, map, words on 174 pages; words, map, words on 39; no page on 4. HTML nesting is right on all 213.

## Findings
None blocks.

Notes, by weight:
1. **The added line is not true on 21 of 213 pages.** `out/describe.py:391`. It promises "open ends", but these pages have no confirmed step and
   the section below says that no loose end is listed. Example `p3_g_34`: "Open ends follow below the map.", then "No step is confirmed, so no loose end is listed."
   14 of the 21 also have branches, so half of their line is true. The word "Branches" is right on all 213 pages.
   Both blind readers also stumbled on "the map": two drawings stand in between, and one reader took the first for the map.
   Smallest fix, one line and the two test strings: name the headings, which are always there:
   "Branches and where it stops: see below the full map." and "Where it stops: see below the full map."
   Rows: j221_w09, j223_p10, j224_b_fresh24_216, j233-one_g_18, p3_g_13, 18, 19, 34, 35, 37, 41, 45, 48, 49, 53, 55, 79, 83, 91, 97, 99.
2. **The reading record has r09 (spermidine) the wrong way round.** `j272read/scratch/READ.md` says X is easier because the map sits by the route text, and lists
   X as the side with the map first. The picture files show the reverse: `r09/X/first.png` is all text, `r09/Y/first.png` has the chain picture, and the key says Y is new.
   The other 11 rows name the right side. I count the letter as written (old 1). By the reason given it would be new 11, old 0. The mark passes both ways.
   The reader used reduced contact sheets and saw only r01 at full size.
3. **The first-screen mark has little room on two rows.** sc_p_14 starts at 666 and sc_p_5 at 645 of 676 px, so only a strip shows. The other ten are at 540 or less,
   so 10 of 12 would still hold in a window about 100 px shorter.
4. **A second write on the same page doubles the words.** Old and new alike (`fail.py`: glance 2, stops 2). It needs a rerun into the same folder where the drawing
   makes no new page, for example an empty pathway. The old page then keeps the old words and gets the new ones too. Not from this job.
5. If someone renames one of the two headings, `cut` is None and the page gets no words. It is not silent: `run.py:259` writes a warning and `test_j272.py` fails.
6. `run.py:258` still says "it goes at the top of pathway.html". One comment.

## What breaks the page
| Case | Result |
|---|---|
| No chain picture (39 rows) | words, map, rest: right |
| No page (4 rows) | nothing made, `description.md` written: right |
| Empty pathway or failed drawing, new folder | no page, nothing changes |
| Same, folder with an old page | note 4 |
| Regulation toggle (41 pages opened in Edge, 12 reading rows and 29 others; 16 have a toggle, clicked) | words stay under the map and move with its height: right |

The toggle script works inside its own SVG (`ownerSVGElement`), so a section after the map cannot break it.

## Where does it stop: 12 of 12 right
Each last molecule and 76 named open ends (with step numbers) were looked up in the "Where it stops" part and glance of the row's `description.md` (`stop.py`). All agree.

| Page | Row | End of the route | Answer |
|---|---|---|---|
| s01 | 17 | 2-Aminomuconate | right |
| s02 | sc_p_12 | l-serine | right |
| s03 | sc_p_14 | (24R,25R)-3alpha,7alpha,12alpha,24-Tetrahydroxy-5beta-cholestanoyl-CoA | right |
| s04 | 02 | methionine and THF, loop | right |
| s05 | sc_p_5 | Fumarate | right |
| s06 | sc_s_taurine | Hypotaurine | right |
| s07 | sc_p_3 | loop, Oxaloacetate used again | right |
| s08 | sc_s_phaseic | 8'-hydroxyabscisate, title product not made | right |
| s09 | sc_s_spermidine | spermidine, loop | right |
| s10 | sc_p_10 | Acetyl-CoA | right |
| s11 | 25 | chorismate | right |
| s12 | 16 | Acetoacetate and Fumarate | right |

Right means it agrees with the file, not with biology. The route end came from the first screen in all 12. Most other open ends were found only far below, 3 to 21 screens down.
Purine metabolism "ends in Fumarate" is what the old description says too; the reader saw AMP only as a side product. Not from this job, worth a look by itself.

## README line 25, corrected words
"`description.md` (the pathway told in words; on `pathway.html` its glance and main route stand above the pictures, and the branches, where it stops, the enzyme lists and the details stand under the map)"

## Lines
`t2pw_slim/` +12 -3 (`describe.py` 396 of 400), `tests/` +42 -0. Nothing to delete. No name or id added, no mock, no `t2pw` import, no environment read.

## Steps
Gained 0, lost 0.

## What the report left out
The 21 pages of note 1, and note 4. Its numbers hold.

## Not checked
- The old side's picture tops, and the "easier" reading itself: I checked its letters against the files and key, and looked at r09 only.
- A full `write_outputs` rerun with redrawn maps (the coder did it on 12 rows; I compared the coder's saved pages, not that rerun).
- Edge only, no other browser, no print, no phone width.

## For the product owner
Nothing.

## Second look: dd0381ab..3d0edb3f (c666dac6 code, 3d0edb3f README)
**APPROVE holds for 3d0edb3f.**
- **The new line is true on all 213 pages** (`fix.py`): 164 say "Branches and where it stops: see below the full map.", 49 say "Where it stops: see below the full map."
  On each page the line stands above the first picture, and the headings it names stand after the last drawing. Branches are named exactly where that heading exists. 4 rows have no page.
- **Nothing else changes.** All 217 rows rebuilt with 3d0edb3f against dd0381ab: one line differs on each page. `description.md` and both pictures have 0 changed bytes. `pathway.json` and SBML are not touched by this code.
- Unit tests: 728 passed, 0 surviving. README line 25 and the comment at `run.py:258` are right.
- Fixed: notes 1 and 6. Note 5 (a renamed heading) stays as it was. It gives a warning and a failing test, so it needs no fix.
- Small note: `' the full map' * ('<svg' in s)` and its test cover a page with no drawing. `drawing.py` never writes such a page (it raises first), so both could go. Harmless.
- The two blind readings were made with the old words of this line. Only that sentence changed, so I would not repeat them.
- Lines, whole job against 975ddb73: `t2pw_slim/` +13 -4 (`describe.py` 396), `tests/` +44 -0, README +1 -1.
