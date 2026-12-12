VERDICT: APPROVE
Reviewed: oq/OQ-60-drawing, round-4 delta abeec99e..0fe1caa4 (code), whole branch 8d4bc9b7..0fe1caa4 re-read against the brief, docs head 7e4cbde9. Reviewer Opus, independent, read-only. Scratch: C:/t/vis-runs/scratch/oq/review-OQ-60b/

No blocking finding and no should-fix. All five review-1 items are closed. I checked each one in the code, on hand-made input and on real data.
The findings below are nits. The first two are best handled when OQ-50 merges.

Findings (most severe first):

  [nit] src/t2pw/vision/diagram/selfcheck.py:244-247 (the new clause): the whole-node "added" rule in render.py:579-595 counts every line that
    ends at the molecule: sub/prod, stated transports and regulation links. The selfcheck clause and test_6c cover only the transport case.
    Failure scenario: a Rhea-added product that the paper names as an inhibitor (an interaction end) is drawn wrongly with the node mark.
    Selfcheck would not report it. By reading, render.py does this case right today: regulator edges (render.py:324) and interaction edges
    (render.py:531) go into `touch`. So this is a missing guard, not a defect. Fix: add the same clause for `data-p` interaction tags, and one test.

  [nit] render.py:567-572 / selfcheck.py:249-254: only transport ends are marked from the place basis. OQ-50 also writes `left_place_basis` /
    `right_place_basis` on interactions (OQ-50 drawing_model.py:858-859). The 12-09 addition says "a step or molecule".
    Failure scenario: after the OQ-50 merge, a regulation link whose two ends no step draws gets basis "pathway" (OQ-50 `_ends`). The
    regulator is then drawn in the default box with no mark. The not_stated case already shows, because it lands in the "location not
    stated" box. Related: the legend line render.py:3056 reads "the paper does not say where the step happens", and it also explains the
    new transport badge (on the trial, biotin T4 "place: not stated"). It could say "step or transport end".
    Also for the product owner: OQ-50's basis "estimated" (a state filled in by neighbour_estimate / llm_estimate) is not marked. The brief
    names only pathway / not_stated, so the branch meets the brief. It is still a place the paper does not state.

  [nit] src/t2pw/vision/generate.py:346: `tag ='<metadata ...'`. A space was removed on a line the task had no need to touch. Apart from this
    one character, generate.py changed exactly as allowed: the selfcheck call (earlier rounds) and the two not-drawn keys (round 4).

Review-1 items, each checked:
1. place_basis. drawing_model.py no longer reads a payload `place_basis`. render.py reads `r["place_basis"]` and the transport elements'
   `left_/right_place_basis` from the drawing model. These names and values ("pathway", "not_stated") are exactly those OQ-50 writes:
   `tag(sp)` at OQ-50 drawing_model.py:801-802 and 844, constants in locations.py:30-36. With no keys, nothing changes: on the four study
   pathways the kit's head svgs are identical to review-1's abeec99e svgs once metadata is removed and the "N×" pill text normalised
   (16 of 16), checks.json is byte-identical (4 of 4), and data-pb = 0. test_6b sets the fields on the drawing model the way OQ-50 does.
   The trial merge is credible. Scratch branch `scratch/oq60-trial-on-oq50` = 217b29ad, parents d5d07225 (OQ-50) + e1e22cbb, worktree
   clean. It keeps the one `dbn` hover line and `late_regs`, and re-applies `_prov` on transporters, the mismatch flags, alternative_group
   and the not-drawn keys. My kit run on that tree (rev60b-trial) shows the molecule half drawn on real OQ-50 output: biotin has 1
   transport mark (T4 "place: not stated", PNG read). Irinotecan and artemisinin have 10 step marks each, urea 0. Selfcheck is ok in
   every style but urea spine, which also fails on head and base: a spine geometry failure, RESULT open question 3, outside this task.
2. dbadd label. A node is marked only when len(added) == len(sub/prod) == len(lines touching it), and lines of an inferred transport are
   not counted (decorate). The selfcheck clause is present. test_6c fails on the old code at the node assertion (line 276). This is my
   own run: head test file against the round-3 src, 4 failed (test_1, 6b, 6c, 9c), 16 passed.
3. generate.py: as above; test_9c passes and gives KeyError on the old code. On the four study pathways neither key appears: nothing
   to report there.
4. Pill "2×" vs the badge "×2 in data". render.py:609 and :2951, legend "N× = number of molecules in the step", and selfcheck compares
   the exact text c+"×". In the biotin PNG both read clearly apart. Showcase, my own render of 9 pathways x 4 styles + the fixture:
   round-3 src vs head is byte-identical 37 of 37. Task base (C:/t/oq/int) vs head is 34 of 37 identical once <style> is removed. The
   3 that differ are enterobactin auto and bands (hidden view 3 overlaps -> 0, my own counter) and the fixture pin (already known).
   Selfcheck is ok on all 37. Enterobactin: both views 0 overlaps in all four styles.
5. RESULT staleness: section 2 items 5 and 6, the open-question 5 and 6 notes and the 10.2 merge-tree claim are corrected and marked
   "Superseded" / "Corrected in round 4". Section 11 matches the diff and my numbers.

Checked and found sound:
- Boundary: the round-4 delta touches render.py, selfcheck.py, drawing_model.py (a removal only), generate.py (the allowed widening) and
  the OQ-60 test file. No golden-seam file, no new test edited, no cache, secret or quarantine report.
- My focused run on head through the queue (test_oq_60 + test_vision_diagram): 48 passed, 0 survivors.
- Selfcheck on both views, every style, four study pathways, head and trial (sc4.py: rebuilds the kit's model, runs the tree's
  selfcheck, counts overlaps per view independently): ok and 0 overlaps everywhere except the urea spine failure already described.
- Brief re-read against head: items 1-9 and the 12-09 / 12-10 additions have code and a test. The only gaps are the nits above.

Not checked:
- I did not run SMOKE or the full suite myself. I rely on the worker's s5 and f7 logs. The round-4 src is unchanged from e1e22cbb and
  my own focused run is green.
- I did not run the tests on the trial merge (the worker's t2: 857 passed / 4 failed, causes recorded in RESULT 11.4). Whoever merges
  second must drop or adapt the "nothing marked without basis" half of test_6b and the default-caption half of test_6, as RESULT 11.4
  says.
- No live pipeline run, dark theme, or browser html.
