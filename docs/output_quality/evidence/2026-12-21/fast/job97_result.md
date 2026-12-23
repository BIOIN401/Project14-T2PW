# Job 97: faster drawing, same files

Branch slim/fetch-j97: 9f7ed9fb (code and test), 7d139ac9 (ERRORS A78, docs only). Base 553f617e. After review: 320febb3 (merge of slim/loop 4862ce29) and d66a9a28 (the four conditions). Not pushed, not merged.
Sections up to "After review" describe the first version; where they differ, "After review" holds.

## Where the time went (profile of fresh24/207, 102 s under cProfile, about 49 s without)
- route_edges 92 s of 102. Router.route alone: 55 s own time, 22 s in dict.get, 10 s in heapq. 1892 routes over 7 renders.
- svg_layout_metrics 3 s, hops_svg 4 s, place_captions 1.5 s, font measuring 0.7 s.
- No routing problem repeats between candidates (probe.py), so there is nothing to cache.

## What changed (vendor/diagram only)
1. Router: cells are numbers, one blocked border instead of edge tests, one owner list per direction instead of four dicts.
   Same visit order and same 60000 limit.
2. The toggle view (pathways with regulation links) was routed for every candidate style. It is now placed for all and
   routed (model.whole()) only for a candidate that would win on the rest of its score, and for the ring gate. The score
   counts jargon_text over both views, so it does read the toggle view's texts, not only its node overlaps.
3. hops_svg: the arrowhead distance test runs only where two lines cross.

## Times in seconds (one process at a time) and files
| row | size | base | after | factor | svg and html against base |
|---|---|---|---|---|---|
| fresh24/212 | small, 5 steps | 0.6, 0.5, 0.5 | 0.5 | 1.0 | identical |
| dev24/105 | small, 21 rx | 8.6, 8.6, 8.5 | 5.4 | 1.6 | identical |
| dev24/106 | middle, toggle | 17.5, 17.8, 17.6 | 9.6 | 1.8 | identical |
| pb36/30 | middle, toggle | 29.8, 29.5, 30.1 | 11.6 | 2.6 | identical |
| fresh24/207 | middle | 49.3, 49.2, 49.2 | 30.4 | 1.6 | identical |
| set32/s_carotenoid | large, toggle | 100.9, 101.3, 98.0 | 37.8 | 2.7 | identical |
| pb36/5 | large, toggle | 301.0, 294.3, 300.4 | 90.8 | 3.3 | identical |

Base twice gave identical files, so there is no run to run difference to allow for.
The "after" times are from the last pass (times3.txt); the third base figure was taken about 10 minutes earlier.

## Other checks
- equiv.py: hand-built ring and toggle cases (shown and hidden, up to 45 steps): candidate scores, render_svg in three styles,
  render_html, diagram_metrics, drawing_geometry. Output file identical to base.
- fuzz.py: 19938 routes on random grids, ports off the grid and small limits, old Router against new: all equal.
- tests/unit: 454 passed, 0 surviving processes. New: tests/unit/test_router.py.
- No model call, no network.

## Lines
t2pw_slim/ +111 -74. tests/ +29 -0.

## Not done
- Still 90 s at 139 steps. What is left is one Python A* per line per candidate. Running candidates in several processes or
  trying fewer styles would help; the first adds process handling, the second changes drawings. Neither built.
- pathway.json files with a ring drawing were not among the saved rows; the ring is covered by equiv.py only.

## Dead ends
- Integer heap keys, a bucket queue and dict against list for best scores: all within 5% of each other (variants.py).
- A flat list for best scores was as fast but costs memory and time in the size of the canvas; kept the dict.
- Early exit for routes that fail: all 74 failures on 207 were reachable goals that hit the 60000 limit, so no exact shortcut.
- rows.sh printed survivor counts wrongly (grep -m1 cut the logs). The JSON reports show 0 survivors; rows2.sh and rows3.sh fix it.

## Scripts (this folder)
w.sh, one.py, probe.py, fails.py, variants.py, rows.sh, rows2.sh, rows3.sh, times*.txt, equiv.py, fuzz.py, count.py, edit*.py.

## ERRORS row (added)
| A78 | The drawing took 50 s for 29 solid steps and 301 s for 100 | Job 93 | Python grid router, and the toggle view routed for every candidate | Job 97, byte-identical files on the rows checked | Done |

## After review
The first version was wrong on one point: it scored a candidate without the toggle view, whose texts count 1 point each
(jargon_text). That could change the drawing chosen. The reviewer found it on j97rev/parts_2/part30.json and part31.json.

Done: (1) the reviewer's four-line fix; (2) the toggle sentence in this file, ERRORS A78 and vendor/__init__.py;
(3) checks() deleted (no caller), with the m.route_fail write that only it read; (4) lazy, _whole and hasattr removed.
New test tests/unit/test_drawing_score.py: on a copy without the fix it fails (jargon_text 2, expected 4).

| file | base 4862ce29 s | after s | factor | svg and html |
|---|---|---|---|---|
| part30 | 2.3 | 1.6 | 1.4 | identical |
| part31 | 3.6 | 2.0 | 1.8 | identical |
| dev24/106 | 17.6 | 10.3 | 1.7 | identical |
| pb36/30 | 29.7 | 18.4 | 1.6 | identical |
| set32/s_carotenoid | 98.9 | 39.5 | 2.5 | identical |
| pb36/5 | 295.7 | 94.6 | 3.1 | identical |

pb36/30 lost the most against the first version (11.6 to 18.4 s): there several styles led in turn.
tests/unit: 474 passed, 0 surviving processes. No model call. Script rows4.sh, times in times4.txt.
equiv.py and fuzz.py were not run again: the router is unchanged, and equiv.py prints candidate scores, which now differ
for losing candidates by design.
Lines against 4862ce29: t2pw_slim/ +103 -88, tests/ +53 -0. The fix commit alone: t2pw_slim/ +19 -41, tests/ +24.
