# Job 262, code review, round 2 (AI-made)

**APPROVE** (`57b3a04a`, diff `a46346b2..57b3a04a`). Both requests of round 1 are met. No new finding blocks. Round 1 stands below as it was written.

| Check | Result |
|---|---|
| A fault is reported | yes, through to the run's files. I called the real `write_outputs` of `run.py` and then the real `write_all` with a fault put into the second drawing (`s/log2.py`, in my process only): rows 22, p_7, p_6 and s_histamine |
| What the user sees | 4 of 4: the map is there, and `notes.md` holds one line, for example "Drawing: no "also at" lines and no label repair on the map: ValueError: no room next to R7". `summary.json` counts the note |
| Fault text with `<`, `&` and quotes | reads right in `notes.md`, and the svg is still valid |
| No fault | row 22 through the same path: no line. 95 rows redrawn: no line in any, no `data-kept` in any svg, the problem lists same as before |
| Legend string where M2 says | 95 of 95 first views, 49 of 49 second views. In 60 rows, as before. The old words are nowhere |
| Nothing else on the maps changed (M1) | 95 of 95 the same less the legend, canvas too. In the legend only the "also at" entry has other words. No legend row more or fewer |
| M4 | `pathway.json`, SBML, `overview.svg`: 0 changed. Largest canvas 1.0998 (s_heme, second view) |
| Ring cases (`s/ring7.py`), ring asked for by name | my 8 known and 56 new random loops: 0 raise. 13 lose their captions, and exactly these 13 carry the tag |
| Unit tests | 726 passed, 0 survivors |

**The new string is true in the cases of round 1**, finding 2: the boxes at dashed steps, those whose other copy is confirmed, the currency molecules on p_5, the regulation-only boxes.
On 04 and p_6 the older entry stands, true but silent on their currency molecules, as said in round 1. No reader has tested the words.

## Notes, none blocks
- A fault in the label repair alone still takes the captions too. It is now said in the line.
- The run's message and status stay "ok, finished". The line is in `notes.md` only, like every other drawing warning.
- The unit test checks the tag on the svg, not the line made from it. That step I ran by hand, see above.

## Lines and merge
Round: `t2pw_slim/` +9 -4, `tests/` +2 -1. Whole job: `t2pw_slim/` +22 -9, `tests/` +52. `out/drawing.py` has 380 lines.
`slim/loop` has moved to `58190510`, with no change under `slim/`. The merge has no conflict and is no longer a fast forward. The code after it is the code I tested.
The coder's report of the round is right. It had not run the path into the log or the ring cases; both hold.

## Not checked
A live run. A ring on saved rows: none has one. Whole drawings in another font.

---

# Job 262, code review (AI-made)

**REQUEST CHANGES** (`a46346b2`, base `cdce3812`). All four fixed marks pass. Two small repairs, about 5 lines together: leave a trace when the second drawing fails (finding 1), and change one legend string (finding 2).

Own scripts in `C:/t/slimfetch/j262rev/s/`. I redrew the 95 rows on this commit and compared them with my own drawings of 257. No model call, no live KEGG request. Marks and ring cases were run before I read RESULT.md.

## Marks
| Mark | My result |
|---|---|
| M1 picture without its legend, and canvas, same as 257 | 95 of 95. Only the "also at" entry changed. No legend row more or fewer |
| M2 sentence stands exactly where the brief says | 95 of 95 first views, 49 of 49 second views. It stands in 60 rows |
| M3 ring cases draw | yes, see below |
| M4 `pathway.json`, SBML, `overview.svg` | 0 changed. Tests: 726 passed, 0 survivors |
| M4 canvas against before 257 | at most 1.0998 (s_heme, second view), as in 257 |

**Ring cases, made up, ring asked for by name.** My 8 known cases: on the base 6 raise, here 0. Another 44 random loops: 4 lose a ring shape only with captions, 0 raise.
The automatic choice was tried on 17 of the 44, took a ring 4 times and kept the captions each time. In every case that falls back the map is there and holds no "also at" line.

## Findings
### 1. Blocks. The second drawing can fail without a trace
`vendor/diagram/__init__.py:133`, `except Exception`. Keeping the first drawing is what the brief asks and is right. But nothing is said, and the catch takes every fault, not only the ring's.
I put a `KeyError` into the second drawing (`s/trace.py`, in my process only) and ran `draw()`:

| Row | Fault in | Captions | Also lost | What `draw()` reports of it |
|---|---|---|---|---|
| 22 | captions | 10 to 0 | | nothing |
| p_7 | label repair | 37 to 0 | | nothing |
| p_6 | label repair | 38 to 0 | the repair of job 259: one label covers another again | nothing |

So one fault in the label repair also takes all captions, and a later bug in either step would show up only as a map that is a little worse. Before this job the same fault was reported as "drawing failed".
None of the 95 rows falls back today. The block is for the silence, not for a wrong map.

**A narrower catch is not better.** `except ValueError` would lose the map again on any other fault, which is what this job is there to stop. Keep the wide catch and add a note.
Smallest repair, tried in a scratch copy (`s/mkfix.py`): the fallback writes the error on the svg tag (`data-kept="ValueError: no room next to R7"`), and `draw()` in `out/drawing.py` turns it into a problem line.
`run.py` already writes those as warnings of the run. It is 3 lines and one word. The three cases above are then all reported, and p_6 and p_7 without a fault are byte equal.
`out/drawing.py` (377 lines) is not in the brief, so the dispatch must allow it. Use `html.unescape` on the text. My own 8-line form in the review of 257 had the same gap.

### 2. Medium. The new sentence can be read two ways, and one of them is false
`render.py:3769`: "also at R#, T# = drawn again at these steps; no line if only at dashed steps".

| Case, first view of the 95 rows | Count | What the sentence tells the reader |
|---|---|---|
| a box that only dashed steps touch and that **has** a line (01 acetyl-CoA, 19 thiamine) | 81 boxes in 28 of the 60 rows | false, if read as "a box only at dashed steps has no line" |
| a box without a line whose other copy **is** at a confirmed step (g_40 pyridoxal phosphate) | 148 boxes in 54 rows | the wrong reason: the reader takes the other copy for dashed |
| GMP, AMP, ADP, GTP on p_5: confirmed steps at two or more places, no line | 4 molecules | the wrong reason: they look dashed and are not |
| the same on 04 (orthophosphate) and p_6 (UMP, UTP, CMP, ADP) | 5 molecules in 2 rows | nothing, the sentence is not there |
| a box that only a regulation line touches | 7 boxes in 4 rows | the wrong reason |

There is one reading that is always true: "if all its other copies are at dashed steps, a box has no line". The words do not lead there. **Would a person understand it?** I doubt it: the second half has no subject. No reader has tested it.
The entry also lost the word "confirmed", which tells the reader what kind of step is named.
My own wording in the review of 257 had part of the same fault. This is not the coder's alone.

Smallest repair, one string: **"also at R#, T# = drawn again at these confirmed steps; some repeats lack it"**.
It is true in every case of the table, gives no wrong reason, and says the one thing a reader needs: a missing line does not mean another molecule. It keeps the condition, so M2 stays as it is.
It is narrower than the entry of 257 (0.986), so no legend row can be added. The test's `SAYS` string changes with it.
Left over: 04 and p_6 keep the old entry, which is true but silent on their currency molecules.

### 3. Note. The canvas with another font: safe
The entry replaces an older one. The legend breaks its lines from left to right, so a narrower entry can never add a row. Width of the new entry against the one of 257:

| Segoe | Arial | Verdana | Tahoma | Times | DejaVu (bundled) | PIL's default | Courier |
|---|---|---|---|---|---|---|---|
| 0.974 | 0.974 | 0.980 | 0.979 | 0.973 | 0.975 | 0.967 | 1.013 |

Only a fixed-width font makes it wider, and the drawing never uses one unless it is set by hand. The string I propose: 0.983 to 0.990, Courier 1.000.
What this does not show: the captions of 257 themselves with another font. All my canvas numbers are with Segoe.

## Size and merge
| | added | removed |
|---|---|---|
| `t2pw_slim/` | 17 | 9 |
| `tests/` | 51 | 0 |
The coder did not take the shorter one-drawing form, because it moves labels in g_3. That is right under M1. Nothing must go. The ring test could be shorter, it is 20 lines for one case.
`slim/loop` stands at `cdce3812` and is an ancestor: a fast forward, no conflict. No `t2pw` import, no environment read, no mocks, no name or id added for a row. I changed nothing in the worktree.

## Against the report
Its marks are right. Left out: that the fallback is silent and that a fault in the label repair also takes the captions; that boxes only dashed steps touch often do have a line; the currency molecules.

## Not checked
- The proposed string on all 95 rows. I drew it on one (22); p_6 and p_7 do not show the entry in this form.
- Readers. The canvas with another font on whole drawings. A ring on a real run: none of the 95 rows has one.

## For the product owner
Nothing.
