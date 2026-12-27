# Job 236 review. Head 67f1b94f, base 7256024c

**Verdict: APPROVE WITH CONDITIONS** (one: reword the note in the list, 2 lines). Mark 3 is not judged here.

Solid steps gained 0, lost 0, by label: none to label. pathway.json and the SBML are not touched.

## Condition: the note does not say what "join" means, and the map seems to contradict it
`slim/t2pw_slim/out/apart.py`, `_panel`, the second `say`. By the rule (a shared main molecule) every listed step is right. By the lines a reader sees it goes wrong both ways.

| What the reader sees | Steps, 214 rows | Steps, 53 rows the coder did not name | Why |
|---|---|---|---|
| Listed, a molecule line leads to a confirmed step | 3 (dev24_101 r4, r5; fresh24_217 r2) | 0 | the line runs through a carrier (electron-transfer flavoprotein; reduced cytochrome c) |
| Listed, a regulation line leads to one | 1 (g_96 r20) | 1 (dev24_113 r16, j229 after) | the rule does not read regulations. Not in the report |
| Not listed, no line to a confirmed step | 394 in 108 rows | 87 in 18 rows | table below |

Unlisted dashed steps with no line, why (why.py, first tightening of the rule that parts the step):

| Cause | Steps (both sets) | Rows |
|---|---|---|
| the shared molecule is drawn again in another place, "not stated" included | 463 | 121 |
| joined only through a dashed step the map leaves out (R10's case) | 11 (10 in the 214) | 8 (7) |
| one molecule under two names, two boxes | 7 | 6 |

The renderer's model gave these; the finished SVG (shared boxes, `data-p`) agrees for all 249 of them in the 118 replayed rows.

Smallest true wording:
> These steps are also drawn on the map above. "Join" means sharing a main molecule, as named and identified here, directly or through other dashed steps, drawn or not. A line through a carrier or a regulation is not a join, and a joined step may show no line: the map draws a molecule again in each place and under each name. Two names for one molecule can hide a join.

The map and the entries stay as they are. Only this sentence in the twelve list pictures changes.

## g_17 R10: the coordinator's guess is right
r10 -> r43 (10:0-CoA, not drawn) -> r42 (decanoate, not drawn) -> r29 (Decanoyl-[acp], filled, confirmed). Above 40 steps the map leaves out dashed steps that are not marked unconfirmed (DRAW_MAX); g_17 has 54.

All 11, with the path (trace.py):

| Row | Step | Path to a confirmed step |
|---|---|---|
| g_17 | r10 | r43, r42 not drawn, r29 |
| g_85 | r11 | r53, r15 not drawn, r4 drawn dashed, r10 |
| g_85 | t3 | r8 not drawn, r1 |
| pb36_12 | r5 | r49, r61, r66 not drawn, r9 |
| pb36_21 | r1 | r22, r36 not drawn, r63 |
| set32_s_glutathione | r13 | r14, r47 not drawn, r1 |
| set32_s_omega3 | r6, r9 | r41 not drawn, r31 |
| set32_s_omega3 | r10 | r43 not drawn, r19 |
| w04 | t3 | r58 not drawn, r2 |
| j224 b_fresh24_208 | r1 | r130 not drawn, r8 |

**Words, not a rule by drawn steps.** Judging by the drawn steps would list these 10 and leave 384 of the 394 as they are: same riddle for the reader.
It would also bring back finding 2 of job 232: the data does join these steps. That finding was about a sentence that denied a join the data holds, and it still applies.

## Points asked
1. **Map unchanged: yes.** Own replay, draw() in both trees, 34 rows (25 from live220, j223, j224, j229, j233, which the coder did not name). 23 with a list, 9 of them in two views.
   List out and heights back: pathway.svg and pathway.html are the old bytes, 0 bad. The 11 rows without a list: equal files. Width never changes; the list fills the added height exactly.
2. **The sentence:** above.
3. **Browser: all good.** Headless Edge, g_47 (4,182 px wide, full page), j223 p07 (regulations hidden first, 11 steps), g_17 svg alone. Light and dark. Real clicks on the switch there and back, zoom 50 and 200 percent.
   One list shown at a time, page size follows, every line reached at both ends by scrolling, 0 past the edge, dark ink on light ground and light on dark, 0 console errors.
4. **Lines.** t2pw_slim +150 -0 (apart.py 145, drawing.py 5), tests +109 -0, ERRORS +1. The aim of 90 is not reachable: the rule is about 45 and the brief asks for wrap, two views, enzyme, place.
   Can go: `_wrap` (11 lines, plus its test): call `diagram._R.wrap(s, room, 10**6)[0]`. 0 of 300 saved entries use the cut; the widest unbroken word is 174 px. Price: one word over about 450 px would run past the edge.
   "(R3 in the data, same box)" (2 lines): 0 of 300. Moving `under` into `_post` saves about 10 more, but a failing list would then cost the cap notice: not advised.

## Checks
- `groups` and `_as_step` are those of 80f3ef0a, docstring apart. The rule, walked again by closure, gives the same set in every row with a list or a lone step.
- 1,724 dashed steps drawn in 214 rows, 236 listed in 71 rows (the coder's numbers). 0 drawn steps without a number on the map, so none can fall out unseen.
- Failure cases by draw(): markup and a control character in names, a 480-letter name, a protein as product, an id with no compound, an empty side, no steps, a transport only: well-formed. A control character in an EC number: no list, map kept, problem line said. An empty molecule name fails in the renderer itself, before the list.
- Time: worst +0.7 s in single passes (g_47, a_fresh24_208). The rule takes at most 0.28 s.
- Unit tests 707 passed, 0 surviving. No t2pw import, no environment read, no mocks, no names or ids, files under 400 lines, only the brief's files plus ERRORS.

## Left out of the report
- The unlisted dashed steps with no line, more of them than listed ones. The 2 regulation cases. The rest of its numbers hold.

## Notes
- slim/README.md line 25 does not mention the list. ERRORS A215 says 3 steps hang by a line; the table above is fuller.

## For the product owner
Is "unjoined" by molecule or by line? By line the list would grow from 236 to 627 steps, and 62 rows that have no list now would get one.
A middle way: one more line under the list with the numbers only, "Share a molecule with a confirmed step but show no line: R10, R12". Its own job.

## Not checked
Mark 3 and its pictures, hold rows, live runs, other browsers. The new wording was not built.
Scripts: C:/t/slimfetch/j236rev/ (scan.py, why.py, trace.py, rep.py, cmp.py, failp.py, edge.mjs).
