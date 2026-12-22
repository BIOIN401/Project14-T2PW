# Job 71: other names when a source came back empty (after the review, one repair round)

Base 19561187. Branch **`slim/fetch-j71b`: c4e65acd (part b, KEGG only)**. Not merged or pushed. No pipeline run.
Old branches, do not merge: `slim/fetch-j71` (dfd98b95, 2ca3413d), `slim/fetch-j71-papers` (9259c3c2).
Review: C:/t/slimfetch/j71rev/VERDICT.md. Round 1 record: RESULT_round1.md.

## Audit, 24 dev rows (C:/t/fast/dev/ck69). "Absent" = not found even with dashed steps solid. 173 steps.
| first cause | rows | absent steps |
| no paper kept and no KEGG module or map: the name is in no title | 101 103 104 113 116 118 119 120 | 78 |
| paper kept, no KEGG module or map | 102 105 112 114 | 23 |
| KEGG read, step still absent (other map, protein carrier, gold form) | 106 107 108 109 110 111 115 117 121 122 123 124 | 72 |
Rows are sorted by row-level cause. The 72 were not sorted step by step (audit.out lists them).

Papers asked for `TITLE_ABS:"<name>"` and the organism; target names only when ChEBI knew the target. The frame query
needs KEGG or Reactome steps for the name, so rows with neither asked only for the phrase. 101 103 104 113 118 119 120
got 0 candidates, 114 and 116 got 1 and none passed. 8 kept no paper at all; 114's paper came from the search loop.
KEGG asked `find/module|pathway/<name less biosynthesis, metabolism and so on>`, every-word titles and other compound
names. 12 rows got nothing ("glycerol ii", "lipopolysaccharide iii", "o-antigen building blocks", full long names).

## What c4e65acd does
KEGG answered and has no module or map under the name: one model call (`llm/prompts/names.txt`, at most 4 names). A
module only, never a map. (i) Only when the pathway name and the module title both say making, or both breaking (no
call for a name that says neither). (ii) A step with no EC, or no organism gene for one, is `possible`. (iii) No
fallback after a KEGG error (`run["kegg_error"]`). `opposite` and everything only part a needed are gone.

## Replay (dev24, 23 pb36 tuning, 32 scored; C:/t/fast/ck69). Hold rows not opened.
Frame on an empty pathway, base against c4e65acd, 79 rows: **none of the 53 that read KEGG differs**. 4 rows differ:
dev116, phaseic, plastoquinol, spermidine. The paper search is not touched.
Fallback plus the rest of the KEGG chain on the saved pathway; no existing step changes status or sides.
| row | module | found | extra solid | dashed found / extra |
| dev116 | M00546 | 1 -> 3 | 5 -> 6 | +2 / +1 |
| phaseic | M00372 | 1 -> 4 | 0 -> 0 | 0 / 0 |
| spermidine | M00133 | 4 -> 4 | 8 -> 10 | 0 / 0 |
| plastoquinol | M00933 | 3 -> 3 | 0 -> 0 | 0 / 0 |
Total found +5, extra solid +3. Added steps (my reading): right and in PathBank R02103 R06601 R06952 R06954 R06957;
real but not in PathBank R02425; **wrong** R00566 (solid on AZIN2, which the reviewer reports UniProt Q96A70 calls
inactive; the gene check cannot see that). The other new extra is an old step that stops matching by chain when R00178
matches exactly. dev104, dev119 and s_sulfate no longer read a module (the names say neither way).

## Part a on numerals alone: left out (numpick.py, numrun.py)
Curated public metabolic PathBank names ending in a variant number, PW below 3000, 4 to 60 reactions, human, E. coli,
yeast, none in pb36 or dev24: pool 23 (0 left out as matching a hold row), 20 taken (seed 20261222; 18 E. coli, 2
yeast). Steps built by the scorer's `build` into numgold/. KEGG frame on an empty pathway plus compound lookup. With the
label kept all 20 read nothing (0 found, 0 extra), so the dropped columns are exactly what part a adds.
| pathway | steps | read | found | extra solid | dashed found / extra |
| PW000886 amino sugar I | 15 | map00520 | 10 | 27 | 0 / 23 |
| PW000887 amino sugar II | 16 | map00520 | 9 | 28 | 0 / 23 |
| PW000895 amino sugar III | 21 | map00520 | 9 | 29 | 0 / 23 |
| PW001905 LPS II | 29 | map00540 | 8 | 13 | 0 / 11 |
| PW001916 tryptophan II | 10 | M00023 | 5 | 6 | 0 / 24 |
| PW001927 glutathione II | 10 | M00118 | 3 | 18 | 1 / 14 |
| PW002018 glutathione III | 8 | M00118 | 3 | 18 | 1 / 14 |
| PW002386 glycolysis I (yeast) | 17 | M00002 | 5 | 1 | 0 / 0 |
| PW002468 one carbon folate I (yeast) | 18 | map00670 | 9 | 14 | 2 / 11 |
| other 11 | | nothing | 0 | 0 | 0 |
| **total** | | 9 of 20 | **61** | **154** | 4 / 143 |
Rule was found >= extras: fails. It also fails counting each module or map once:
40 found, 79 extra. Variants of one name get the same map, which cannot tell them apart.

## Broader names, what was measured (protok.py, job 69's rule as it is, model names trusted)
| row | name -> read | found | extra solid |
| 101 | fatty acid degradation -> map00071 | +5 | +30 |
| 102 | galactose metabolism -> M00632 + map00052 | +1 | +18 |
| 104 | beta-oxidation -> M00086 + map | +3 | +31 |
| 105 | ether lipid metabolism -> map00565 | 0 | +17 |
| 114 | lipopolysaccharide biosynthesis -> map00540 | 0 | +24 |
Trusted maps fail. Read dashed they add no found step. So a model name takes no map at all. The direction rule drops
M00632 (galactose degradation) on lactose synthesis: 0 found, 2 extra.

## Papers: both parts fail (extractp.py, protopb2.py: fetch, project extraction, merge; no second look or quote check)
- a (words together, `TITLE_ABS:"w1" AND TITLE_ABS:"w2"`, only when none passed): new papers on 101 103 104 113 114
  116 120. Found +1 (113), about 77 extra solid. Reviews give class-level steps ("fatty acids + coenzyme A"); 116 reads
  a microcin paper; 113 reads glycolysis and phospholipid papers. A higher steps_seen bar keeps only the reviews, found +0.
- b (model names as phrases, without a): 103 found +2, extra +11; 113 0 / +7; 114 0 / +8; 116 +2 / +21; 101 104 no
  paper; 118 no candidate; 119 one weak paper whose extraction hit the 1200 s limit (protopb2, 0 survivors).
Not built into the job branch.

## Code and tests
c4e65acd: `t2pw_slim/` +71 -8, prompt included (round 1 was +83 -11: 9 net lines fewer, short of the 25 aimed at,
because the three conditions add lines). `tests/` +18. kegg.py 377, run.py 400. `tests/unit`: 362 passed, 0 survivors.

## Limits
- Open papers, the search loop, the quote check and checks were not rerun. A new module also turns on the open-paper
  step for that row (`add_open_evidence`), which the replay does not show.
- Model names vary between samples; temperature 0 is what a run uses.
- `run["kegg_error"]` is set only by the frame's own KEGG errors, which is the call the fallback follows.

## Live rows to run (frozen c4e65acd)
dev24: 116. Scored: s_phaseic s_spermidine s_plastoquinol, and s_sulfate (should now read no module).
Controls that must not move: dev 106, pb 3.

## Scripts (C:/t/slimfetch/j71/), `bash run.sh <label> <script> [args]`, `bash unit.sh`
edit_1.py, unit.sh, frame.py cmp.py steps.py (frame_base.json, frame_new.json), replay.py (replay.out), numpick.py
numrun.py (numrun.out). Round 1: audit.py, proto*.py, measp.py, extractp.py, v1_*.

## ERRORS.md row A52 (text only, not committed)
| A52 | a new pathway name finds no KEGG source and no paper | dev24: 12 of 24 rows read no module or map, 8 keep no paper; 101 of 173 absent steps | name searched as written (kegg.py `_frame`, search.py `find_papers`) | job 71: a model's other names take a module only, same direction, gene per step (+5 found, +3 extra, 1 wrong); label dropped rejected (20 numbered pathways: 61 found, 154 extra); looser paper search rejected (1 found, about 77 extra) | part |
