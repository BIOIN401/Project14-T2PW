# OQ-50 review 5 (delta review of round 7)

```
VERDICT: APPROVE
Reviewed: oq/OQ-50-one-model f542b76d..494b85d4 (code 5ccaff1f)
```

B1, B2 and B3 of review 4 are fixed in the code and in the outputs. I found no wrong or lost biological statement, no place that differs between drawing model and SBML, and no crash.

**Two things for the coordinator before the merge:**
1. The tag waiver's condition is **not met for one tag**: ent-item6 "same as I4" (details below). By the coordinator's own rule this is not a blocking kind of finding, so I list it as follow-up 1. If the waiver was meant to fall with its condition, this is the one open item.
2. Two sentences in RESULT Round 7 are false (follow-ups 2 and 3). Please have them corrected in the docs commit.

## The fixes

| Item | Code | Output, read by me in the r7 kits |
|---|---|---|
| B1 | `drawing_model.py:973`, `return alone(a), alone(b)` | chlorophyll: GUN1 plastid, ABI4 nucleus in the SBML; both "location not stated" species are gone; nothing else moved |
| B2 | `_member_place` (921), used only when the complex has no known place | coenzyme-a: ECF transporter complex and TcyJKLMN in "plasma membrane" in the SBML; the delivered drawing prints "plasma membrane" under both |
| B3 place | `_enclosing` (911); uses only a place some state states | sour-taste: OTOP1 "Type III cells" in the SBML; `data-comp="cell"` (the Type III cells box) on all three nodes |
| B3 label | `iface_label_x`, also used for the router's obstacle | sour-taste auto: "cell boundary" is fully readable, right of the OTOP1 box, no line through it (edges through labels 1 -> 0) |
| S1 | `_place_notes` (581) | irinotecan CYP3A4 and CYP3A5 "liver", artemisinin "glandular trichomes" (the paper's statement, in no output before) |

Over all 14 pathways, the only SBML species that changed place between f542b76d and 5ccaff1f are those five (GUN1, ABI4, ECF, TcyJKLMN, OTOP1).
The moved label covers no box and is crossed by no line in any kit drawing that has one (biotin, irinotecan, irinotecan_live, coenzyme-a, sour-taste).
Kit errors are the same per check as before on all 14. Crossings are unchanged in chlorophyll and coenzyme-a, and one lower in sour-taste spine.

**Tests red on the parent.** The six red logs fail for the stated reason, and each matches the parent code as I read it. Two are weaker proofs: the label test, and four of the six check tests, fail on the parent because the function does not exist there. The label test does assert that its scene is a real overlap, so it is still useful.

## The stated-place list (49 rows)

I repeated it with my own script, from the payload rows and the served SBML, also counting places stated as a tissue or a cell type.
**No stated place is lost on any of the 14.** (My script raised one row, lipid-a core-lipid A; it is only "the inner membrane" against "inner membrane".)
- 12 rows of unused entities: all 12 checked. Each name is in the SBML's `unusedEntities` and none has a species.
- 37 rows with the place in the note: I compared the note in `drawing.json`, the SBML `knownPlace` and species note, and the node tooltip in all four styles. They are the same string for every drawn entity, with **one exception: OTOP1** (follow-up 2).

## "same as ..." tags, at normal size (PNG at 1x and enlarged)

The ent-item6 auto SVG is byte-identical to the f542b76d kit, and lipid-a differs only in tooltips, so I used those PNGs.

| Tag | Readable? | Covers a name, count or badge? |
|---|---|---|
| ent-item6 "same as I4" | **No, not every character**: the "same as I2" pill cuts the top of the letters and a red line runs through the lower half. One can guess it. | it is itself covered by another tag |
| ent-item6 "same as I3" | yes, only its pill corner is under the promoters box | no |
| lipid-a "same as I6" | yes, the feet of "same as" are cut, "I6" is clear | no |
| enterobactin "same as I5" | just; the lower edge is cut. Was worse on integration. | no |

## Follow-ups (none blocks)

1. **ent-item6 "same as I4"** (above). Shift the second tag by one pill height when two tags overlap.
2. **`render.py:996`: transporter nodes never get the place note.** They are built without the step in `inst()` (line 241) that adds it, nor do they get the database name or the folded-row note. On the 14 this concerns OTOP1 only: the SBML says "apical (Type III cells); apical membrane (Type III cells)", the tooltip says just "OTOP1". The places agree, and the note is in `drawing.json`.
   RESULT line 400 ("the species note and tooltip carry ...") is false. Fix: set the same `full` text on the pill.
3. **`output_checks.py:1410` and `1503`: `stated_place_kept` does not see tissue or cell-type places.** `_state_places` reads only `subcellular_location`, which is "cell" for liver, blood, bile or a cell line, and "cell" is skipped as generic. So it judges 0 of 19 rows in irinotecan and 0 of 5 in artemisinin, and misses 17 in urea and 2 in sour-taste.
   Its "0 findings" there proves nothing (my script covered them: nothing lost). RESULT line 392 ("artemisinin / irinotecan / furochromone have none") is true only for furochromone. Fix: fall back to cell type, then tissue.
4. **The same check says nothing about an entity with no species of that name.** It is by design and written in the docstring, but a stated entity that vanished from the SBML would pass. Testing against `unusedEntities` would close it.
5. **sour-taste T5:** this OTOP1 node is drawn in the "location not stated" band, because a transporter is drawn at its transport, while its `data-comp` and the SBML say Type III cells. Transporters have been drawn this way throughout (MsbA in lipid-a too) and it was accepted before, so I do not block on it. A reader sees the band, not the attribute; printing the place under a transporter that sits elsewhere, as the spine style does, would solve it.
6. **A standalone SVG opened in a dark-mode browser** has unreadable lane names on membrane bands (chlorophyll "plastid", "thylakoid membrane": near-white on pale green). The dark colours in `diagram.css` (138-148) are written for `.dg` inside a page, and in a standalone file `.dg` is the root. Not from this round (the CSS is unchanged).
7. The SBML names an unused entity but not its stated place (for example EcfT, plasma membrane). Optional.

## Merge notes

Confirmed with `git merge-tree` against `oq/integration` 36be5f1e and `oq/F5-no-id-flag` b79ba764: the same 8 conflicting files before and after round 7. Against integration the hunk counts are also unchanged (`sbml.py` 12, `drawing_model.py` 5, `output_checks.py` 4, `render.py` 4).
When resolving `render.py`, note that integration still has the label's `r.x + 22` in **two** places (2586 and 2971). Both must become `iface_label_x`, or the router will keep clear of the wrong spot.

## Also checked

- No biology path and no golden-seam file is in the delta. One existing test is edited (`test_oq_50_r6_known_place.py`), as S1 required, and RESULT says so.
- `review-4.md` is committed; I did not change it.
- The coordinator's kit `oq50-head13` (5 pathways) is byte-identical to r7 in SBML, drawing model and all four drawings, with the same errors.

## Not checked

- `oq50-head9j` had finished only ceramide when I wrote this (byte-identical to r7). The other eight rest on the r7 kits.
- `OQ-50-f9` and `OQ-50-s7` were still empty (queued). The only test count for this round is the worker's `OQ-50-g12`: 1094 passed, 1 skipped, which I read. **SMOKE and golden seam on 5ccaff1f are not yet shown; read both before merging.**
- I ran no pytest. Redness rests on the logs and on reading.
