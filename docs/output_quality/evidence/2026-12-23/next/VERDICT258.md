# Verdict, job 258 (and with it 252 and 255): APPROVE

Commit 7ff9e09c on slim/fetch-j258. Read: aa2e0585..7ff9e09c, and the whole against slim/loop 7134e6d9. Labels are AI-made. RESULT.md was read after my own numbers.
Rows: the 77 pool rows and my 104 others, 181 in all, 144 with a picture. My check (`judge.py`) reads the finished SVG and pathway.json and imports nothing from t2pw_slim.

## Marks, by my own count
| Mark | Mine | Coder |
|---|---|---|
| M1 false notes | 0 on 144 pictures. 1167 "made in, used in, moved at" claims read back: 0 false (2 hits are my script on a name with "<->"). 6 title lines, all true. 63 marks, none on a molecule the title does not name | 0, and 5 "doubtful" |
| M2 chains the same as aa2e0585 | 0 of 144 differ in boxes, arrows, heads of arrows, step order, places, enzymes, side texts, headings | 0 |
| M3 description ends against slim/loop | 20 sentences in 18 files change. Each only loses names. 0 name a cofactor, water or an ion in place of a main molecule. No other line of a file changes | 18 rows, 0 |
| M4 true lines lost | 1 (g_90, D-Galactose) | 1 |
| M5 bytes of pathway.json, SBML, pathway.svg | 0 changed on 7 rows, old against new, and slim/loop against the trial merge | 0 on 15 |
| M6 unit tests | 714 passed on the branch, 716 on the trial merge, 0 surviving processes | 714 |

B1, B2 and B3 of my last verdict are repaired. False notes were 25 on aa2e0585 by the coder's check run on my drawings, 0 now. s_sulfate starts from Sulfate again.

## The questions
### 1. The 5 doubtful notes: TRUE, all five. M1 passes
| Row | Piece | What the piece does | What is shared |
|---|---|---|---|
| pb36_6, p_6 | R9 | a modified deoxycytidine diphosphate becomes its triphosphate | ADP left over from ATP |
| p_5 | R46, R45 | sulfate to PAPS | ATP taken in, ADP and diphosphate left over |
| p_5 | R93, R94 | dIDP to dITP to dIMP | the same |
| p_5 | R38 | NDP to nucleoside triphosphate | ATP taken in, ADP left over |
In each the shared molecule only gives or carries off phosphate. It is written under the arrow, not in a box of the piece, and the sentence says "main molecule".
No box of these pieces stands in any box above. That is what a reader can check by eye, and it is where g_89 failed. 72 of the 98 such notes also share water, H+, ATP or the like at the side.
If those were false, the note could hardly ever be said. I judged this from the file and the picture's words. No reader was asked.

### 2. The longer notes: true. Partly of use
- Of use: UMP, UDP, CDP, UTP, CTP, GTP, AMP in pb36_6, p_6 and p_5. There they are the pathway, and the note now ties pieces together that looked loose.
- True but of no use: a long list for a common carrier. ADP "also made in" 9 steps (pb36_6, p_6), ATP "also used in" 7 to 9 steps (w05, p_5), NAD+ in p_3, oxygen in s_heme.
- 29 lists on 144 pictures hold 6 steps or more. Most were there before this job (ceramide, malonyl-ACP, L-glutamate).
- Not a fault. If it is ever touched: name three steps, then "and n more". One line.

### 3. M2 holds
0 of 144. So the readings of 255 carry over by the brief's own rule. Of the 12 rows the readers saw, three changed in more than the wording of the mark: g_89 (row 03, R29 now says "AMP, also used in R27"), g_43 (row 06, one note gained "from oxygen, made in R3", true) and g_9 (row 11, D-Serine lost its mark).

### 4. The two choices in B2: both right
- An L- form the title does not name keeps its mark and gets no line. Right: a bare amino acid title means the L form. No true line is lost by it in 181 rows. The price is that a missing "L-X" will never be reported under the title "X".
- "Makes no X" is silent only when a product is X itself or a form of it. Right: it keeps the true line of g_87 (uridine). Silence on any name that holds the word would have lost it.

### slim/loop
The trial merge with 7134e6d9 has no conflict (tree 521f9c06). The change in `currency.py` touches `is_subject` and two new constants. Only `render.py` reads those. The chain picture and the description read `CURRENCY`, `family` and
`is_currency`, which did not change. Proof: all 144 chain pictures and all 181 descriptions are the same bytes with and without the merge, and pathway.svg is the same as on slim/loop on 7 of 7 rows.

## Notes, none blocks
- N1. **I missed this in the last verdict.** When both sides of a step are nucleotides, an end box can hold the left-over carrier. pb36_6 and p_6, R20: ATP + CDP gives ADP + CTP, and the chain reads CDP to ADP, under the heading "UTP to ADP". CTP is only under the arrow.
  p_5, R32 and R33 show ADP with AMP under the arrow. s_heme, R15 shows oxygen beside Fe2+. 4 rows, 5 end boxes. p_5 also joins R63 to R34 through diphosphate.
  Every molecule is named and nothing written is false, so it does not block. But a reader who follows only the boxes is led wrong. It came in with job 252, and M2 rightly kept this job from touching it. Worth a row in ERRORS.md and a job of its own.
  A general rule to try: among currency molecules, prefer the one that is not the other half of the step's own ATP/ADP pair (`pair_group` in `currency.py` knows the pairs).
- N2. Title "D-serine biosynthesis" with L-serine in a box: L-serine is marked "named in the title" too (literal case, `overview.py`, `named`). 0 in 181 rows. Repair: skip an L- form as well when the title names the D- form.
- N3. "Makes no X" knows the prefixes L, D, DL, S, R, alpha, beta. A product called "all-trans-X" would not be seen as X. 0 in 181 rows.
- N4. A nitrite to ammonia step still ends in the box NAD+ (literal case, the same cause as N1).

## Counts
- Pathway steps gained 0, lost 0. Nothing in the model changes.
- Lines, this job: t2pw_slim +54 -55 (overview.py +52 -53, describe.py +2 -2), tests +39 -4. Against slim/loop: t2pw_slim +190 -65, tests +99 -14, README +1 -1. overview.py is 392 lines (limit 393 in the brief).
- No names or ids in the rules, no t2pw import, no mocks, no environment read.

## Against the report
It agrees with my numbers. It says itself that M1 hangs on the 5 doubtful notes. It does not mention N1 to N3.

## Not checked
Any picture by eye. The readers' folders. The live site, a live run, hold rows. M5 on more than 7 rows.
The first unit run on my merged copy failed one test (`test_lookups.py`, a PathBank name) because my copy had only `slim/` and not the tracked files in `data/`. With them all 716 pass. The same gap explains the one failure I reported last time.

Scripts: `draw_all.py`, `judge.py`, `judge_side.py`, `five.py`, `dd.py`, `marks.py`, `lit.py`, `m5.py`, all in C:/t/slimfetch/j258rev.
