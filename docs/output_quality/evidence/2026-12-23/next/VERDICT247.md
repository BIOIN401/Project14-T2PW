# Verdict, job 247 (commit 13b11cd6): REQUEST CHANGES. Do not merge B. A is not decided.

Labels are AI-made, by one Opus reviewer. Blind labels were saved in `blind.json` before the key, the diff and the report were opened.
Records: KEGG from the shared cache only, Reactome content service, one web page for the imine step. No model call, no live run.

## Marks as written
| mark | result | call |
|---|---|---|
| rows changed | 14 of 30 (12 needed) | can be decided |
| M1 at least 8 better, better 3 times worse | 7 better, 6 worse, 1 unclear. With unclear as worse: 7 to 7 | FAIL |
| M2 at least 80% right, at most 1 in 10 wrong | 10 of 12 right (83%), 2 of 12 wrong (17%) | FAIL on the second half |
| M3 no unmarked dashed step, no gap told as a join | 0 and 0 (description.md, pathway.html, overview.svg) | PASS as written, see finding 2 |
| M4 steps, status, SBML, pathway.json outside main_route | same bytes for SBML, same data for the json, 30 of 30 | pass |
| M4 map | same steps and molecules. pathway.svg differs in 04 and 29: the marked row has one more step, so the layout moved | not a content change |
| M4 a row with no dashed step and no gap reads as before | 7 rows do not: 01, 02, 04, 05, 13, 19, 29 | FAIL |

M1 does not hang on the weak labels. Only the sure ones: 4 better, 4 worse. If every weak or unclear label went to "better" it is 10 to 4, still under 3 to 1.

## Row by row
| row | new route is | sure | why, with the record |
|---|---|---|---|
| 01 ketone | better | strong | R-HSA-74182 is making (77111) plus using (77108). New tells both |
| 02 folate | worse | weak | R-HSA-196757 holds both arms. New jumps cytosol to mitochondrion with no transport and ends where it was after one step |
| 03 allantoin | worse | strong | M00546, R06604. The confirmed last step was swapped for an unconfirmed one with the same change |
| 04 gluconeogenesis | better | weak | M00003 holds R01015, old skipped it |
| 05 lipoate | worse | weak | M00881 names both arms, E2 and H. New drops H to a branch |
| 06 steroidogenesis | unclear | weak | Two right dashed steps reach a true end (193099, 193143). But testosterone to androstenedione is told as a sure step of the route, against 193064, and pregnenolone is folded away |
| 12 thyroid | worse | strong | M00043, R-HSA-209840. Confirmed DIT to T4 swapped for an unconfirmed residue step after a gap |
| 13 CMP-Kdo | worse | strong | M00063 starts at R01530. New lost that first step |
| 17 tryptophan | better | strong | R01937, R01933, then confirmed steps to acetyl-CoA. Old stopped at 2-aminomuconate |
| 18 very long chain | better | strong | R-HSA-9914143, activation comes first. Gap honest |
| 19 thiamine | better | weak | R-HSA-196819 starts at thiamine. Old started at the monophosphate, made from the middle of the route |
| 21 dopamine | worse | strong | R-HSA-379398, R04300. A right confirmed line was swapped for a nameless aldehyde, a gap and bacterial ring cleavage |
| 28 medium chain | better | strong | R-HSA-77346. One step became the whole turn of four |
| 29 glycolysis | better | weak | M00001 holds R01015, old skipped it |

By cause: the 6 rows with a dashed step give 2 better, 3 worse, 1 unclear. The one row with only a gap (18) is better.
The 7 rows with neither give 4 better, 3 worse.

## The 12 unconfirmed steps
| step | label | record |
|---|---|---|
| 03 r15 | right, a repeat of confirmed r20 | R06604 |
| 06 r24 | right | R-HSA-193099, R08518 |
| 06 r25 | right | R-HSA-193143, R02501 + R04761 + R03087 |
| 12 r9 | right, a repeat of confirmed r3 | R08523, R03208 |
| 17 r54 | right | R01937 (KEGG: maybe more than one step) |
| 17 r53 | right | R01933 |
| 21 r2 | right, overlaps confirmed r6 | second half of R04300 |
| 21 r9 | wrong, bacterial | R03303, module M00533, no human gene for 1.13.11.15 in KEGG |
| 21 r10 | wrong, bacterial | R04418, module M00533, no human gene for 1.2.1.60 in KEGG |
| 28 r2, r3, r4 | right, general form | R-HSA-77344, 77342, 77340 |

Three of the ten right ones stand where a confirmed step already covers the stage. Only 7 of 12 add something.

## Confirmed steps that left the told route (none left the file)
| row | left | was it right to leave |
|---|---|---|
| 02 | r23, r4 | no gain: two right steps to methionine for three other right steps |
| 03 | r20 | no. The report's table does not list this one |
| 05 | r5, r6 | no. Still told as a branch |
| 12 | r3 | no |
| 13 | r6 | no |
| 19 | r10, r12 | yes for r10. r12 for r17 is the same change by another enzyme |
| 21 | r6 | no |

## Findings that block
1. **`out/route.py` check(): an unconfirmed step still replaces a confirmed one.** Rows 03, 12, 21, half of the 6 rows with a dashed step.
   The rule needs a shared molecule id on both sides. It misses allantoin against (S)-allantoin, DIT residue against DIT, and imine plus
   aldehyde against the direct step. The prompt sentence was not obeyed in any of the three. A wider name match would chase these rows.
   Smallest general fix: keep the confirmed route as the base and let dashed steps only extend an open end of it or bridge a gap in it.
   Then 03 and 12 cannot happen. It does not stop 21 r9 and r10, which hang on the confirmed end.
2. **`out/describe.py` stretches() and `_way()`: a gap is told where a step does join.** Saved case `C:/t/slimfetch/j228/sc/base/runs/p_6`:
   UMP is made, "no step joins what follows", then UMP is used. The same for UDP and UTP. Phylloquinol (`j239/given/runs/r11`) has two.
   Glycine and serine (r10 to r29) has confirmed R24 in the file between them, and uracil passes carbamate. 7 of the 23 gaps of the
   121 replies are said wrongly, in 4 of 15 names (`gaps.py`, `gaps2.py`; the carbamate case is the coder's own note).
   This is a wrong thing told as sure. It comes with part A. None on the 30 rows.
   Smallest fix: no gap when a main molecule passes from one step to the next (job 244's repair E), and say "the route does not join"
   in the words, as overview.svg already does.
3. **Seven rows read differently with nothing dashed and no gap.** M4 as written. See advice below.

## Notes
- "Keeps every part the model named" is not so for a route made only of lone steps. Spermidine (`j239/base/runs/r09`, reply r1, r5) is
  still dropped, a row job 244 labelled mended. `max(map(len, parts)) > 1` does it. The report does not say so.
- A route told whole can have `routes` as `[[]]`. All readers stood it: drawing, overview, description, SBML.
- describe.py is at 394 lines of 400.

## Failure paths, run (`edge.py`)
Model call fails, every step dashed, a route of dashed steps only, ring with a dashed step, ring with a break, two routes with a dashed step
in each, unknown and capital ids, a neighbour step named by the model, a second route that shares a part, no steps, a 24 step route.
No crash. Every dashed step on a route is marked. The fallback holds only confirmed steps and leaves its note. An all dashed route says it
has no confirmed step. A file with only dashed steps reads as before.

## Code only
New code with the old route gives the same bytes as slim/loop for description, overview, page, map and SBML in 30 of 30 rows. So every
change in the 30 rows comes from the new answer, not from the code.

## Advice on the 7 rows (not a mark)
4 better (01, 04, 19, 29; one sure), 3 worse (02, 05, 13; one sure). No net gain. The report says the new question caused them. That is not
shown: the old question was not asked again the same day, and job 243 saw answers differ between equal runs.
Smallest honest repair: ask today's question first, over confirmed steps. Ask the second question only when a dashed core step touches an
open end or a gap of that route, and take its answer only if it keeps every confirmed step of the first. Then rows with nothing dashed
cannot change, and the second question costs nothing on most pathways. That is a new job with its own marks and new rows. On these 30 it
would leave under 12 changed rows, so it cannot be passed on them, and these rows are now used.

## Can part A be judged alone
Not with what is saved. The 0 of 30 says nothing: the pool left out every row check() had changed, so A could not show there.
The 18 changed replies are 15 names, all among the 18 names repair D was built and labelled on. The 30 were the whole eligible pool.
In the 121 replies 15 of 101 names changed, so 12 changed rows need about 80 new names with today's question. The question alone cost
$0.0067 for 30, so about $0.02, but the pathway files for 80 new names do not exist. Free way: every live run from now on saves its reply;
replay A on them and label once 12 have changed. Fix finding 2 first, or A will be judged on false gaps.
Row 18 is the only fresh row with a gap and no dashed step. It is better. One row decides nothing.

## Rules
Unit tests: 713 passed, 0 surviving processes. Files under 400 lines, no `t2pw` import, no environment read, no mocks, only files of the brief.
No name or id was added. Prompt line is general. Lines: `t2pw_slim/` +101 -43, `tests/` +55 -3.
Could go: nothing large. `told` beside `routes` is a second copy, kept so that drawing.py need not change.

## What the report left out
Row 03's lost confirmed step. Spermidine lost by the new guard. That the pool made A = 0 certain. That the pyrimidine and phylloquinol gaps are not
real. It says the map's marked row differs in 9 rows; the drawn file differs in 2.
What it said and I confirm: marking, SBML untouched, M4's last line fails, 713 tests, line counts, 14 changed rows, $0.0067.

## Not checked
The wording of the 103 replies of job 244 whose route did not change (routes compared, text not read). Whether the 7 answers change by chance. overview.svg by eye: only its marks were counted.

## For Angad
Nothing needed. His ruling (dashed steps allowed when marked) holds; the marking part of this job works. The choice of route does not.
