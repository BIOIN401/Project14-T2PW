VERDICT: APPROVE after rounds 10 and 11 (deltas at the end of this file); round 9 was: CHANGES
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

---

# Delta on round 10 (c2aae981) and the merge of oq/train-1 (0c4e0cf0), 2026-12-12

VERDICT: APPROVE. The blocking finding above is closed. One should-fix to take before `T2PW_CONSOLIDATION` is set ON; it does not hold the merge, the switch is off and no saved row has the case.
Scripts and output: C:/t/vis-runs/scratch/oq/OQ-41/rv10/.

Closed
  Finding 1 (blocking): the art-h1 case keeps two rows, in the payload, the drawing and the SBML. The 13 second-quote and merged-name cases and the long paragraph all stay apart, flagged.
  Finding 2: a shared quote under 4 words no longer counts. "M4", "irinotecan" and empty quotes stay apart.
  Finding 3: 9 of my 10 "one sentence, two routes" cases stay apart, and so does the MNK sentence of PMC10055903. Left: "by a non-CYP route" (nit, do not chase).
  Nit 4: the docstring now says what the code does.

New
  [should-fix] 1. `_OTHER_ENZYMES` is read only on the shared sentence. A row with the shared sentence and a second quote "M4 is also formed by other enzymes" or "Other oxidases also convert irinotecan to M4" still folds into CYP3A4.
    I do not block on it: the CYP3A4 step itself is true, the quote names no enzyme and stays on the step, and none of the 1,185 payloads has it. But the ruling says a second enzyme is never folded.
    Fix: read it also on the row's own quotes up to 600 characters, as the "other enzyme" test already does. The long lipid A caption, the reason for the limit, stays out that way.
  [nit] 2. Four words are enough to be "a sentence": a list of names ("irinotecan APC M4 NPC") still counts.

Real data, 1,185 payloads, on the merged tree: the same 16 folds (12 different, all judged right in review 6), with anchoring off, with anchoring on, and with the new OQ-50 stage `resolve_states` run first as in the pipeline.
  No participant, quote or enzyme lost, 0 errors, the second run changes nothing, switch off changes 0 payloads. The only flagged pair is still MenH beside the spontaneous elimination (3 payloads), right.

Merge 0c4e0cf0: identical to git's automatic merge. One source file was changed on both sides, `final_payload_reactions.py`: OQ-50 in `_Places` (a default place keeps the generic key), round 10 in the fold. Both are there.
  The stage's full result is byte-identical before and after the merge on all 1,185 payloads. The stage order is right: `resolve_states`, ChEBI check, anchoring, consolidation.
  The 8 payloads with folds, on the merged tree: every step is in the drawing and the SBML, an enzyme is on both or on neither, no `duplicate_step` finding.

Not checked: the focused runs oq41r9-f1 and oq41r10-f1 were still waiting for the lock, so I have read no pytest result for this round; a green oq41r10-f1 is needed before the merge. Also not: SMOKE, golden, vision and web suites, the kit,
  a rendered picture, live runs. OQ-50, OQ-12b and F2 have their own reviews; I read only where they meet this stage.

---

# Delta on OQ-41b (18a9f415, branch oq/OQ-41b-enzyme-words), 2026-12-12

VERDICT: APPROVE. No wrong or lost biology, no false statement in an output, no crash. Two should-fix, both only leave a flagged duplicate. Scripts and output: C:/t/vis-runs/scratch/oq/OQ-41/rv41b/.

Claim checked: "other dehydrogenases", "another esterase", "a different aldo-keto reductase", "other isoenzymes" and five more of my sentences keep the row apart.
Saved payloads, 1,185: the same 16 folds in 8 payloads, lists identical to round 11 with anchoring off, on, and with `resolve_states` first. Nothing lost, second run changes nothing, switch off changes nothing.
Real text, old against new expressions: no quote or sentence that was caught before is missed now. 6 of 1,289 different saved quotes and 65 of 39,365 paper sentences are caught in addition. Many are right ("other hydroxysteroid dehydrogenase
  enzymes", "other cyp isoforms"), many say nothing about a second enzyme ("second step of the pathway", "other genes of the pathway"). None of them touches a fold today.
The flag text appears in neither the drawing nor the SBML, and the two agree on the number of steps.

  [should-fix] 1. The texts are joined with a space and the gap may now be three words, so a hit can run from the end of one text into the start of the next. "This oxidative route yields M4 and other metabolites", quoted by both rows, reads as
    "other metabolites this oxidative route" and stays apart; round 11 folded it. It is close to the irinotecan sentence this rule was made for. Join with " | " (both expressions).
  [should-fix] 2. "further" as an adverb: "irinotecan is further converted by CYP3A4 monooxygenase to M4" stays apart, round 11 folded it. Real wording, saved quote of PMC12421875: "isochorismate, which is further converted by six enzymes".
    Take "further" only after "a" or "more", or not before a word in -ed.
  [note] 3. "lyase" is not matched (two letters before -ase), nor are DNase and RNase. Lyase is a real class and stands 35 times in the saved papers; "another lyase" still folds. Add lyase to the list. Round 11 missed it too.

Tests: no pytest result for 18a9f415 yet (oq41b-f1 still waits). oq41r10-f1 is green, 302 passed, but finished before this commit. A green oq41b-f1 is needed before the merge.
Not checked: SMOKE, golden, vision and web suites, the kit, a rendered picture, live runs.

# Delta on round 11 (258ed516), 2026-12-12

VERDICT: APPROVE. The should-fix of the round 10 delta is closed for the wording it named. Scripts and output: C:/t/vis-runs/scratch/oq/OQ-41/rv11/.

Rule, 13 own second quotes beside the shared sentence: 6 stay apart ("other enzymes", "other oxidases", "several other hepatic enzymes", "a second pathway", "a parallel, non-CYP mechanism", "different enzymes").
  4 plain quotes that state no route ("unlike other metabolites, M4 is inactive") still fold, as they should.
Limit: a quote of 560 and of 600 characters (normalised) is read, one of 601 and of 700 is not. It works as described.
Real data: 1,185 payloads, the same 16 folds, anchoring off and on and with `resolve_states` first; the fold lists are identical to round 10. Second run changes nothing, switch off changes 0 payloads, 0 errors.

Open, none blocking; 0 saved rows have any of them
  [should-fix, before the switch is set ON] 1. The enzyme words are a fixed list of six. "Other dehydrogenases", "another esterase", "other carboxylesterases", "other monooxygenases", "other isoenzymes" and "additional CYP isoforms" still fold.
    Use the ending instead of a list, `\w+ases?`, plus isoforms and iso(en)zymes, in both expressions. A false hit ("other diseases") only keeps a flagged duplicate.
  [nit] 2. "by the gut microbiota" folds. An agent named without any such word cannot be caught by words; do not chase.
  [nit] 3. The limit has a price: a text over 600 characters whose own sentence says "M4 is also formed by other enzymes" folds. Accepted, the lipid A caption needs the limit; the spontaneous and unknown-enzyme words are read at any length.

Not checked: no pytest result read (oq41r10-f1 has none yet, and I found no log for round 11); a green focused run on 258ed516 is needed before the merge. Also not: SMOKE, golden, vision and web suites, the kit, a rendered picture, live runs.
