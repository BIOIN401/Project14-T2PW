VERDICT: CHANGES
Reviewed: oq/OQ-41-consolidation b38c2d5c..0b730f88 (round 9 code 0b730f88; merge 448eab6a of oq/train-1 is the plain automatic merge, no hand resolution).
Reviewer: independent delta review 7 (Opus), 2026-12-12. R = src/t2pw/service/final_payload_reactions.py. Scripts and output: C:/t/vis-runs/scratch/oq/OQ-41/rv7/ (scan7, syn7, real7, fix7).

Most of review 6 is closed and all real folds are right. One new hole is blocking: round 9 no longer reads all quotes of the enzyme-less row, so a spontaneous step that round 8 kept apart now folds into an enzyme's step.

Findings

  [BLOCKING] 1. R:1514-1526 and R:1569-1574. The word guard and the "other enzyme" test read only the row's name and the sentence BOTH rows share. Every other quote of the enzyme-less row is ignored. Round 8 read them all.
    Case, art-h1 of OQ-30 with its enzyme row "AaDHAADH reaction (DHAA to ART)" (`real7.py` A and B). The combination is mine, the two quotes are from saved runs:
      enzyme row quote: "LC-MS was used to analyze the changes in the contents of AA, DHAA and ART";
      enzyme-less row quotes: the same LC-MS sentence, and "DHAA can spontaneously oxidize to form ART".
      Round 8 code: two rows. Round 9 code: one row, and drawing and SBML both show AaDHAADH on the step that the paper calls spontaneous.
    How near it is: the saved run art-f1 (before its fold) has an enzyme-less row that ends up with exactly these two quotes, art-f2 one of the same shape. Only their name ("non-enzymatic conversion of DHAA to ART") protects them today.
      `merge_duplicates` runs first and chooses the name that names most molecules, so a neutral name can win. I ran that too (`syn7.py`): the copy named "M4 spontaneous" is merged away and the rest folds.
    The same hole takes "M4 is also formed by an unknown enzyme" and "CES1 converts irinotecan to M4" as a second quote, in an `evidence` list, in `evidence_quotes`, or from a second copy (13 of 13 cases fold).
      It also takes a quote over 600 characters that holds the shared sentence and says "non-enzymatic" elsewhere: the long one is never read.
    Fix, tried in memory (`fix7.py`): once a shared sentence exists, read the guard also on (a) every quote of the enzyme-less row, long ones sentence by sentence, (b) the names in its `consolidated_from`; and read the "other enzyme" test
      also on its quotes up to 600 characters. Take "chemical reaction" out of the word list, the lipid A caption says "a series of chemical reactions catalyzed by LpxD ...". Result: all 14 cases stay apart, and the scan still gives 16 folds.

  [should-fix] 2. R:1524: a quote that is no sentence counts as "the same sentence". An enzyme row quoting only "M4" or "irinotecan" folds with any sentence that contains the word. 229 saved rows have a quote under 4 words. Ask for at least 4 words,
    or for a substrate and a product; the shortest shared quote of the real folds has 5 words ("removal of UMP by LpxH").
  [should-fix] 3. R:1292 word list, for ONE sentence that states both routes: "by CYP3A4 or chemically", "abiotically", "by photolysis", "by acid hydrolysis", "by heat", "other enzymes", "another P450" and "a further oxidase" still fold.
    One is real: PMC10055903 "a further kinase in addition to MNK is able to phosphorylate external ManNAc". Not blocking: it needs both rows to quote that one sentence, the quote stays on the step, and 0 saved rows do it.
    Add "further / additional / other" beside "another", and chemically, abiotic, photoly, "by heat", "acid hydrolysis". Do not chase further words.
  [nit] 4. `cofactors_differ` compares per side: NADPH on the input of one row and NAD+ on the output of the other still merge. A partial list (NADPH beside NADPH + O2) stays apart, which is the safe side, but the docstring says otherwise.

Review 6, point by point
  Finding 1 (other routes): the same-sentence rule works. All 27 sentences and the two from papers stay apart, also when both rows quote the same one. Open only through finding 1 above.
  Finding 2 (cofactors): closed. NADH beside NADPH and ATP beside GTP stay apart and are flagged.
  Finding 3 (report): closed. All four flags are in the stage report's `flagged`.

Real data, my own scan of the same 1,185 payloads, anchoring off and on: 16 folds in 8 payloads, 12 different, the same 12 as in review 6, each judged right there. No participant, quote or enzyme lost, 0 errors, the second run changes nothing,
  switch off changes 0 payloads. New flag on real rows: 3 payloads of one run (PMC9544450), "Spontaneous elimination of SEPHCHC to SHCHC" beside "MenH-catalyzed conversion". Both stay, which is right.

Not checked: the focused run oq41r9-f1 (still waiting for the lock, no result read), SMOKE, golden, vision and web suites, the kit, a rendered picture, live runs. OQ-72, which came in with the merge, has its own reviews; I read only its two lines in this stage.
