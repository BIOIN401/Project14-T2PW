# OQ-76 review 1 (independent)

```
VERDICT: APPROVE (no blocking finding), 5 should-fix
Reviewed: oq/OQ-76-place-followups 0d899d40 against its parent line oq/OQ-50-merged2 5460a21c
```

No wrong or lost biology, no false claim about the paper, no drawing / SBML disagreement and no crash on the 14 saved pathways.
S1 is a small regression in one selectable style; I would fix it before the merge.

How I checked: the 14 post-stage payloads of the kit (`oq76-kn-*/final_payload.json`) were drawn (auto, bands, cell, spine) and exported by BOTH
the merged head 0d899d40 and the merged base 5460a21c, with my own scripts (`C:/t/vis-runs/scratch/oq/OQ-76/rv1/`, labels `oq76-rv1-*`).
The worker's own 14-pathway comparison was on the pre-merge head, so this also covers the merge.
**SBML and drawing model: byte-identical on 14 of 14.** SVGs differ only in hover texts, "same as" tags, the new caption and the CSS. Selfcheck results are the same on both sides.

## The red test: explained, and green now

`test_oq_60_drawing_completeness.py::test_selfcheck_and_layout_cover_both_regulation_views` **passes on 0d899d40 and on 5460a21c**
(my run: that whole file plus the four OQ-76 files, 32 passed). The statements "known base failure" (worker report) and "fails on the base" (RESULT, Open items) are out of date:
they were true for the old base 519cac49.

| Tree | Drawing of the test's fixture |
|---|---|
| oq/integration df666139, 793e0e3c; oq/train-1 98a54b1f | clean, test passes: **integration was never red** |
| OQ-50 up to 4eeed8a2 | clean |
| OQ-50 **246df4b7** (round 4, N1/N5: a link end drawn nowhere else is "location not stated") to 885728ad | "diphosphate" overlaps "NADH"; OQ-50 alone had no overlap selfcheck, so no test saw it |
| bfa09271 (merge of OQ-50 with integration's OQ-60 selfcheck) to 519cac49 | overlap, test red |
| **d58cc591** (OQ-50m3 risk 1, `unoverlap` also separates two stubs) and later | clean, test green |

The product was wrong, not the test. The test found a real overlap, and d58cc591 fixed it. OQ-76 first branched from 519cac49, one commit before that fix.

## The items

**(a) "same as" tag.** ent-item6 "same as I4" is now fully readable in auto, bands and cell, next to its own line, and covers nothing. The tags in enterobactin (4 styles) and lipid-a (auto, bands, cell) are better too.
Only these three pathways have a moved tag. One move is worse than before: S1.

**(b) stated_place_kept.** Silent on all 14 (0 findings, also `transporter_places`).
I made deliberately wrong places: for each of the 231 entities judged that have a species, I moved its species to a wrong compartment and falsified its note. **All 231 were found**, including
liver, blood, bile, intestine, hepatocyte, macrophage, glandular trichomes, cell line and Type III cells. Then I deleted each of the 242 entities (species and unused row): 239 found.
The 3 misses (chlorophyll HEMA1, irinotecan CES2, menaquinone MenH) are the ceiling RESULT names: another species carries the name as a synonym.
One wrong place passes: S3.

**(c) Transporter place note.** In all 14 pathways and 4 styles, every drawing of an entity with an SBML known-place note carries the same string. The base misses it on OTOP1 (3 drawings in each style), the head nowhere.
The note is true to the payload (OTOP1 rows: apical state, apical membrane state, both Type III cells).

**(d5) Place beside the box.** Only sour-taste T5 OTOP1 gets one: "Type III cells", the same as its SBML compartment. Readable, touches no box, line, tag or label, inside the canvas. Limits for other papers: S2.

**(d6) Dark mode.** Read as standalone SVGs: chlorophyll (dark and light), urea (dark), sour-taste (dark and light). Computed for every membrane type: label contrast in dark mode was 2.0 to 2.2, is now 5.7 to 6.4; light mode is unchanged (4.5 to 5.0).
The new selectors still win over the light rules, in a page as well.

**(d7) Left out: no gap, and no disagreement.** The premise is wrong. The SBML already writes the place: `<t2pw:entity name="EcfT" ... hasSpecies="false" unusedIn="plasma membrane">`.
Of the 14 unused entities without a species, the 12 the paper places all carry exactly that place. The other two say "location not stated" correctly (LCAA has no row, holo-EntB only a gap-made one).
The drawing shows no unused entities, so it cannot contradict them. `sbml.py` needs no change.

**Merge in `output_checks.py`.** Both sides are kept: against 5460a21c the diff only adds (`other_names`, `unused`) plus the (b) code; E's `heads` and step comparison are untouched. No biology path and no golden-seam file is in the diff.
The new hash pin in `test_vision_diagram.py` is explained by the CSS: no other difference exists in the SVGs.

## Should-fix

- **S1. lipid-a, spine style: the fix hides a tag that was readable.** "same as I4" moved from y 892 to y 866, under the "Kdo-lipid A" box; only its left end shows. "same as I6" moved onto the place caption "membrane".
  See `review-1-tags.png`, second row. Cause: `_clear_tag` (`render.py:2795`) looks at tags and lines only, never at boxes or captions. Auto draws lipid-a in bands, so the served default is not affected. RESULT does not mention it ("lipid-a ... 'same as I6' unchanged" holds for auto only).
  Fix: pass the node boxes (with their captions) in as obstacles.
- **S1b, same function: it can move a tag to a worse spot.** The original spot is not among the candidates. In my probe a tag with 11 px2 of overlap moved to a spot with 118 px2. Fix: score the original spot as well and keep it unless another one is better.
- **S2. The (d5) caption takes no room and checks nothing.** With three small transports side by side and a long place name, the captions run into each other and under the next transporter's box, and the last is cut off at the canvas edge (`review-1-captions.png`, left). The tooltip stays right.
  Fix: shorten the text to the free space, or leave it out when there is none.
- **S3. The place of an unused entity is read but never checked.** `sbml_facts` returns `unused_in`, and nothing uses it. With EcfT falsified to "nucleus" the check stays silent. Fix: compare it in `stated_place_kept`; one condition, no SBML change. This closes (d7).
- **S4. The caption does not say when the place is inferred.** The code comment and RESULT say "the place the paper states", but the place can be inferred: for OTOP1 the SBML itself writes `placeBasis side="transporter" basis="inferred"`, and a transporter whose only location row is a pipeline estimate gets a plain caption too.
  For OTOP1 the words are true (the paper puts it in the apical membrane of Type III cells), so this is not blocking. Fix: carry the basis and write "(inferred)", or correct the wording and show captions for stated places only.
- **S5. RESULT corrections:** the red test (above), (d7), and the lipid-a spine tag.

Note, no action needed: in sour-taste bands, T3's OTOP1 sits in the band "location not stated -> cytosol" without a caption. The band names the transport's two ends, as for every transport between two places.

## Not checked

- `oq76-f3` (focused run on the merged head) had not started; its log is empty. **Read it before the merge.** I ran no suite. The last full focused counts are from the pre-merge head (`oq76-f2`: 838 passed, 1 failed, the test explained above).
- PWML output, and the kit's own `checks.json` for the 11 pathways the worker did not re-run on the merged head (I compared SBML, drawing model, SVGs, selfcheck and the two place checks instead).
