# Now: the one question

Product owner, 2026-12-24: why are reactions not extracted, or why do extracted reactions not reach the pathway? Every job sits under one of these two.
Read this first. Update it after each job. Detail: `ROUNDS.md`. State and commands: `HANDOFF.md`.

## Where the 1,450 known steps are (code `3b8e7248`, 100 rows with a known list)

827 are solid. 623 are not:

| Why | Steps | What we know |
|---|---|---|
| **A. Never extracted** | **338** | 136 have a KEGG reaction, 121 of those with a gene of the organism. 202 have none in KEGG as matched |
| only one side's compounds are in the file | 172 | 62 with a KEGG reaction and a gene |
| nothing in the run touched it | 137 | 54 with a KEGG reaction and a gene |
| both compounds in the file, never proposed | 29 | 5 with a KEGG reaction and a gene |
| **B. Extracted, not in the pathway** | **285** | |
| dashed: no gene found, or no EC to check | 59 | own map 30, search loop 16, other KEGG 13. Making them solid adds far more wrong than right, so the gene lookup itself is the lever |
| dashed: other KEGG map, gene present | 28 | job 148 took 25 of 53. The rest do not join |
| dashed: paper only, joins, other | 29 | |
| record fetched, then dropped | 91 | 44 on a map the loop opened (stopped by a safety filter, jobs 128, 150, 151) |
| in the file, written the other way round | 61 | mostly faults of the known list: 14 of 16 checked in job 140 |
| in the file under another compound identity | 17 | |

Recount: `C:/t/slimfetch/miss4/` (`p1.py`, `p2.py`, logs beside them).

## Jobs, in the order the product owner approved

| # | Job | Question | State |
|---|---|---|---|
| 1 | 153: repeated ketone step, enzyme drawn as a molecule | B, identity | merged `21b3202c`. Known steps 0, wrong steps 0: names and shapes only. Review found and closed an SBML crash |
| 2 | First 100 plant rows on `3b8e7248`, out `C:/t/slimfetch/plant/p3` | does job 148 help on unused names? | done, job 148 stays. Solid 640 to 674, thin rows 38 to 38. Of 35 new steps 27 are right and connected (77%), 6 random (2 of them wrong), 2 unclear. `PLANT_RAISED35_VERDICT.md` |
| 3 | 154: steps dashed for no gene: real gap or our lookup? | B, 59 known steps here | stopped by a safety filter, not retried. First sort of the 59, made before the stop and not checked: 21 real gaps, 17 our lookup missed a gene, 14 no EC number, 4 no enzyme, 3 other organism. No fix measured (A147) |
| 4 | 155: records cited that no search returned: how many are real? | B | do not build: 0 of 90 ids fit, the model makes them up (A148) |
| 5 | 157: where papers get lost | A | 86 rows with no paper: search returned nothing 63, relevance dropped all 19, other species 4. "X biosynthesis" is searched, X alone is skipped in 58 rows. Fix is one line (job 159) |
| 6 | 156: solid loop steps whose record is another reaction (one shared compound is enough today) | wrong steps | do not build: 432 of 459 hold every main compound; only 2 steps are solid because of a wrong record (A149) |
| 7 | 158: look a dashed step up by its molecules, ignore the cited id (product owner, Dec 24) | B | not built: 64 of 1,084 dashed steps match, 45 are copies, 1 known step, 10 right new ones. The wall is before it: 636 have a molecule with no KEGG id (A152) |
| 8 | 159: search the bare molecule name too | A | on hold. 33 rows live: with a paper 1 to 23. Review: 47 new solid steps, 33 right, 7 wrong; 18 gone, 15 of them right. Net right +18. A paper pushes out steps found without one, so job 163 first |
| 9 | 160: molecules with a short name get no id | B | not built: best safe rule gives 112 ids, 38 of 40 checked right, but 0 known steps, at most 15 right others and 16 repeats removed (A153) |
| 10 | 161: do the papers we hold state the never extracted steps? | A, 338 known steps | **No. Only 10 of 338 are stated in a paper the run held.** 146 sit in 33 rows where no paper reached extraction. The lever is finding papers, not reading them better (A154) |
| 11 | 162: the whole pathway name is searched as one exact phrase, so many names find nothing | A, part of the 146 | dropped. 27 rows live: with a paper 1 to 10, but on the 12 open rows known solid 32 to 31 and backed 37/43 to 34/48. 9 of 24 papers were about the pathway (A155) |
| 12 | 163: does a paper push out the steps we find without one? | A, 192 known steps in rows with papers | no, not where the database already gives steps: 12 rows, 0 known steps gained. It does happen in rows with no database steps (job 159) |
| 14 | 165: job 159 made safe: with no database steps, the paper adds to the no-paper pathway | A | MERGED ef885cc7. Live, 12 rows with no database step: solid 62 to 95; 17 right, 4 other pathway but joined, 1 loose, 8 repeats, 3 wrong, 0 lost. The 33 plant rows alone gained 9 and lost 10 on the direct route: that part is job 171. Cost 0.137, of it 0.063 for the second loop |
| 13 | 164: three small faults from the review of 159 (route step dropped, "light" read as H+, same molecule on both sides) | B | merged `7261cc11`. Right steps gained 2 (plant rows g_68 R01127, h_164 R00948), lost 0, wrong 0. Known steps 0. The review also found why dev24 moved: see Baseline |
| 15 | 166: where do the 121 never extracted steps with a KEGG gene sit? | A | measured, nothing to build: 39 rows, most on maps of other pathways that the known list pads in (glycolysis, tRNA charging, pentose phosphate). 18 of the 39 rows read no KEGG module or map. The one new rule for finding a map (the name's word inside a title's word) matches 6 names: right for 1, two lactose names reach the galactose map by accident of spelling, wrong for 3 (A161) |
| 16 | 167: ids by written-out name (160) and lookup by molecules (158), together | B | closed, not merged. Reviewer: 7 right new steps (at most 9), mark 10; 1 wrong, 3 repeats, 0 lost when every database answers. The lookup by molecules adds 1 or 2 steps for 98 lines: do not build it again. The ids by name add 5 right, 1 wrong, 2 repeats, 2 either way for 73 lines: could return as a new job after 175 |
| 17 | 168: a step stays solid on a record that says the organism has no gene | B, wrong steps | MERGED ed7a308c. 5 wrong steps dashed, 2 right ones (g_24 r2, h_134 r1), nothing gained |
| 18 | 169: can a gate rule open the second loop on the plant rows of 165? | A | closed, not built. It rested on what 171 tested, and that failed |
| 19 | 170: the KEGG check is skipped when a paper is an abstract only | A | not merged, mark not met. 23 open rows: 11 right new solid steps, 9 real but another pathway, 8 repeats, 4 right lost. The loss and the off-pathway steps come from two older rules in build/scope.py: job 174 |
| 20 | 171: does the second loop bring the lost steps back at all? | A | assumption FAILED: the loop itself brings back 2 of 6, not 3 (the reviewer reran the 6 rows with it switched off; R00259 is solid without it). It made 8 steps solid: 4 right, 2 other pathway but joined, 2 repeats, 0 wrong. No gate rule is built. Two of the missing steps were listed by a tool and never written down: job 173 |
| 21 | 172: a search loop step is never checked against KEGG one-way arrows (A167) | B, wrong steps | see row 28 |
| 22 | 173: a Rhea reaction a tool listed and the model never wrote down is lost (A168) | A | STOPPED by a safety filter during a follow-up count, not to be retried. Nothing built. Before that: 1 right and new step with a gene among the candidates with a cached record, mark 4; 77 of 159 candidates never labelled, so the question is open. No gate makes a dashed Rhea step solid |
| 23 | 174: a new step turns a shared molecule into a hub and dashes right steps; a module found by molecules counts as the pathway's own (A169) | B | see row 29 |
| 24 | 175: the KEGG line a paper step gets may be another reaction, or one that is already a solid step (A170) | B, wrong steps | MERGED d7132139. 5 solid steps gone: 2 wrong, 3 repeats, 0 right; one sentence and enzyme moved onto a step it does not support (g_58 r20). 624 tests. g_43 r21 (from 172's turn) now repeats r5 |
| 25 | 176: sort all 1,450 known steps once, blind: real, list fault, other pathway | the ruler itself | MERGED 2678a349. 37 labels moved after review. See "Known steps, corrected" |
| 26 | 178: 532 of 1,567 solid steps have no place; 347 of them because the enzymes are recorded in several | the output itself | MERGED: only the note that says why. No placing rule met the mark, reviewed. 758 unplaced solid steps (open and plant): 420 because the enzyme is recorded in several places, 149 no reviewed entry in the organism, 95 a name only. Best rule 97 steps, 87% of the decided right (mark 90%). Built: a note that says why |
| 27 | 177: KEGG join steps (lookup/kegg_link.py) are always dashed; let those with both ends on solid steps pass job 148's checks | B | MERGED `a423348f`. 27 dashed KEGG joins become solid (reviewer's labels): 11 right, 11 joined neighbour, 2 tied only by a hub, 1 repeat, 1 wrong, 1 unclear; 0 solid steps lost, 6 pathways better, none with more pieces or a larger gap. 24 of the 27 seen in replay, 3 on rows no replay holds |
| 28 | 172: a search loop step is checked against its own maps' arrows | B | MERGED e2338702. 7 solid steps that ran backwards now run right (steroids, androgens, selenium), 1 right gained, 1 turned step unclear, 0 lost; pieces 197 to 197, 622 tests |
| 29 | 174: job 170 with scope rules H and M | A | NOT merged. Ergosterol 8 right and in one piece, but 7 loose or other pathway and 5 repeats: mark not met. H and M are safe but gain nothing alone, held for 179 |
| 30 | 179: job 170 repaired, steps only from a module that holds the subject | A | MERGED, without rules H and M of job 174 (they gain nothing here and brought a repeat). 203 rows, 176 scored: 8 right steps gained, all in ergosterol, 1 joined neighbour, 0 wrong, 0 right lost. Three of the 8 have no place. With it: a tie between two spellings of a long name no longer changes a run (g_99) |
| 31 | 180: where the steps of the real large gaps are lost (10 rows, a count) | the gaps | DONE, not reviewed. 73 gap steps: 47 in no source the run opened, 7 in an opened source and not proposed, 0 proposed and dropped, 16 dashed, 3 no gap. No single cause a function decides: 30 have no record found (16 of them dev24_122, a doubtful gap), 14 are in KEGG with a gene on a map never opened (5 pathways), 8 dashed for the map, 7 for no record. Over all open rows the largest group of missed real steps, 57 on 11 rows, is past the 20 reactions a map lists: that line was stopped by a safety filter and stays stopped |
| 32 | 181: a Reactome pathway whose name has a gloss in brackets is not found (omega-3) | the gaps | CLOSED by its mark (coder's labels, not reviewed). Three names match, all the same pathway: 24 right gained, 3 wrong, 2 other pathway, 3 repeats, 0 lost; omega-3 1 to 20 solid steps, gap by stage 8 to 1; but fresh24_211 1 to 6 pieces and pb36_3 1 to 2. Replay incomplete: 16 model calls not cached |
| 33 | 182: two molecules joined on a shared short name; Reactome frames in pieces (on top of 181) | the gaps | STOPPED after the causes, nothing built: the pieces mark cannot be met. pb36_3's loose step holds only cofactors (NAD and NADP); fresh24_211 joins a class of molecules to its members, 5 of 11 steps in the biggest piece |
| 34 | 183: two molecules joined on a shared short name (own_names), on slim/loop alone | B, wrong steps | CLOSED alone: 19 net lines against about 15, for a fault no saved row has. Works on the omega-3 input, so it goes on with 181 as job 192 |
| 35 | 184: a cause for every gap of 3 steps or more (28 rows, a count) | the gaps | DONE, labels not reviewed. 27 rows, 146 steps. See "Every gap gets a cause" and `shape/gap_causes.csv` |
| 36 | 185: when the chain breaks, search the databases for 1 to 3 reactions from the first molecule to the second | the gaps | STOPPED by a safety filter on 2026-12-26 while its coder read saved database answers, before any count. Not retried, not reworded, not moved to another model. Nothing measured, nothing built. The papers half is not started: it is the same line |
| 37 | 186: the own KEGG map is not recognised when KEGG calls it "X metabolism" | the gaps | CLOSED, nothing built. 4 rows have such a map (63 steps). Best rule: 9 right, 4 repeats, and only biotin gains (mark: 3 rows). Labels not reviewed |
| 38 | 187: one reaction solid twice (rest of A170) | clearness | MERGED. 71 of 157 solid pairs on 203 rows are one step twice; 23 of the 71 are now joined at the end of the run. The reviewer read all 23: 23 repeats, 0 real pairs, no right step lost, no removed id left in the SBML or the drawing. Solid 2,299 to 2,278 by this join, pieces 303 to 303, gap unchanged on 100 of 100 rows. g_5 counted per place goes from 7 pieces to 8, but its chain now stands once in one lane. Left: 9 more pairs share a KEGG id and the first block of the InChIKey, all 9 repeats (small later job); g_81 r43 shows a wrong EC from its KEGG entry (older fault). LABELS: AI-made, not human |
| 39 | 188: a place we hold from a record is lost (reviewed entry tied, Rhea id comes late, Reactome place dropped on a join) | the output itself | CLOSED, a no after two tries, not merged (coder's labels, AI-made, not reviewed). Second try on top of 187 with 93 Rhea answers asked: 29 steps placed, mark 30 (27 right, 1 wrong, 1 unclear). It missed by one step. Solid steps 0 gained, 0 lost on 203 rows; known steps 851 of 1,450 in both arms; pieces unchanged; one row with a smaller largest gap, none larger. One right place taken away (set32_s_caffeine r10). Pieces by place rose on five rows, two of them worse to read. The first try's lost step (r20) came from one KEGG answer missing in the replay, not from the join. Three rows had a KEGG answer missing, so a live run could differ there. Code stays on `slim/fetch-j188` (c5f8d0fa, 7 lines) |
| 40 | 189 (TOP): why the gap filler already in the code searched nothing on 85 of 103 open rows, then repair it | the gaps | CLOSED after part 1, reviewed; nothing built. Cause: the filler only knows a break on one route to one molecule named like the pathway, and it runs before the search loop. 85 rows: 18 had no solid step yet when it ran, 29 have a name with no single target, 10 have the target under another name or not in the file yet, 28 counted the target as reached (8 of them because it is the first step's input). A general repair picks a gap on 60 of 62 rows, but 29 of 158 picks touch a known step we lack (lower bound, mark 80%). Where it did search, 18 rows and 50 searches gave 1 step. The review labelled 40 of the picks: 8 real gaps (20%, at most 13 with every doubtful one), 19 molecules that only enter or leave there, 9 steps we hold under another name or backwards, 3 bad names, 1 unclear. 80% cannot be met. Taking the ends from the chain and running later is the rule that was measured |
| 41 | 190: show every recorded place of a step, marked as recorded | the output itself | running |
| 42 | 191: the place of a step from the enzyme in the Reactome record it cites (39 unplaced steps, found by the review of 178) | the output itself | MERGED with the reviewer's fix (only the step's own record counts). 33 solid steps in 5 pathways get a place, 33 of 33 right by the reviewer's reading (AI-made labels). No solid step gained or lost, pieces and joins unchanged on the 30 rows replayed. Nearly all are in pb36_13 and pb36_17, all human. The coder's hide test (133 of 142) tests another kind of step and says nothing about this rule; on the right kind 8 right, 4 nearby, 0 wrong of 12. Pieces by place: pb36_13 17 to 8, pb36_17 14 to 18 (2 of the 4 only because golgi and golgi membrane are two places), set32_s_sulfate 4 to 5 (true boundary). On 7 steps UniProt records several places and the step takes the one in its own reaction's record. Not checked: a live run |
| 43 | 192: 181 and 183 as one change (omega-3 found in Reactome) | the gaps | MERGED on 2026-12-26 with one mark not met, on a go-ahead given in this session's chat under Angad's delegation of Dec 23. WHY: 3 rows gain 32 solid steps, 28 right, 2 another pathway, 2 repeats, 0 wrong, none lost. NOT MET, in the brief's words: "The largest gap of omega-3 falls, and no row gets a larger one." It stays at 8 by gap_shape.py and at 7 by score_real.py; no row got a larger one. Counted by stage by the reviewer it goes 8 to 1, because the known list names free acids and the steps are CoA forms. PIECES, in the brief's words: "Pieces reported by both rules. Passing only by the looser rule is no pass: it waits for a yes from Angad", changed on Dec 26 to: the looser connected rule stands. Omega-3 passes it, 1 piece to 1 by both rules. pb36_3 is 1 to 2 strict, 1 to 1 looser. fresh24_211 rises by both rules, 1 to 6 strict and 1 to 5 looser: it is NOT connected by the looser rule either, and that was accepted with the merge. Paid omega-3 run at 578d35d6: the same 20 solid steps as the replay, 19 of the 19 right Reactome steps, the faulty record dashed, $0.0073. Run again on the merged code: the same 20 steps. LABELS: AI-made, not human |
| 44 | 193: enzymes UniProt files under the pathway without a step number (left out by job 98 because their steps were unlisted, never labelled) | the gaps | CLOSED, a no, nothing built. 29 right steps (mark 30), and the lines bring too much else: of 122 gains from the member lines 26 right, 56 repeats, 38 another pathway, 1 wrong, 1 unclear; best filter still 12% other or wrong and 61% repeats. 11 solid steps lost, some of them right. 16 rows without all their KEGG answers. Not reviewed, one reader's labels (A188) |
| 45 | 200: a molecule under two names or a step drawn backwards makes a false break (9 of 40 loose ends in the review of 189) | clearness | CLOSED, a no at the count, nothing built (coder's labels, AI-made, not reviewed). 203 rows: 36 pairs of compounds share a record id, 16 of them one molecule. 32 solid steps have a cached record that says the other direction: turning is right for 5, wrong for 19, unclear for 8, so no step is turned by it. Within the brief 13 faults could go (9 repeats, 4 loose ends), 15 with oxygen counted as a false break; mark 15. The false breaks of the review of 189 are mostly repaired since, or dashed. Left as a small later job: the 9 repeated steps, all with a general and an exact form of one molecule |
| 46 | 194 (MAIN JOB): is a loose end a real gap or a normal exit, and is the gap ruler itself right? | the loop itself | labelling: 170 loose ends of finished files by two blind readers, and a check of the ruler. Then a check is built on half of the labels and read once on the hidden half Labels done: 170 ends, two readers, the same label on all 20 shared ones. 126 exits (74%), 35 real gaps (21%), 6 drawn under another name or backwards, 2 bad names, 1 unclear. Of the 35 gaps 28 are in the file but dashed, 7 nowhere: most filling is a question of trust in steps we hold. The check is being built on half of the labels; the ruler is off, see 196. Part C: a rule from the file alone finds 18 of 21 real gaps on the design half but only 18 of its 34 calls are right (mark 70%). Hidden half not used. Goes on as 197. The main question is open: see 199. LABELS: AI-made, not human |
| 47 | 195: a plain description of each pathway, written by code from our own output; where it cannot go on is a candidate gap | clearness | MERGED. description.md and the top of pathway.html, written by code from the finished file, no model call and no step changed. 203 rows: 0 crashes, each of 2,201 solid steps told once, glance and main route 73 words in the middle, 197 at most; the reviewer read 15 rows and ran an own check on all, five faults found and fixed. The step numbers match the drawing. Weak: large maps are long after the main route; one molecule under two names counts as two (row 45, dev24_103). Not seen in a live run or a browser yet |
| 48 | 196: repair the ruler. Of 60 missed steps 26 are missing, 17 dashed, 15 solid in our file under another name or direction, 1 list fault, 1 unclear; 3% of finds are false; 13 of 27 large gaps have the wrong size | the measure | MERGED, the parts that a fresh sample upheld. Its marks were NOT all met: old sample 52 of 60 (mark 54), fresh sample 42 of 58 in the right class (72%, mark 90%). Met on the fresh sample: finds 39 of 39, no true find lost, gap sizes right in 16 of 17 rows. Name rules that fitted two rows were cut. Quote these (j187, 1,336 known): found 834 = 62.4% (25 of them in pb36_18, held on the carrier protein where the list has the free acid; 809 without), solid the other way 54, as a class 11, dashed 109; rows with a gap of 3 or more 22 (old ruler 29). j165 834, j153 832: no real difference between them. Never quote the 328 left as missing: some are steps we hold and the ruler does not match by name. By hand the truly missing share is about 18% (13 to 23) and the found share about 64% (62 to 69). fastscore, pbscore and backed moved too: score both sides with the same tree. LABELS: AI-made, not human |
| 49 | 197: 194's rule as a sieve, then one closed question to the cheap model: does the waiting step belong to this pathway, or is the end a start, by-product, product or another pathway's | the gaps, main job | CLOSED, a no by the larger test of 199 (57 of 133 calls right). First read on 13 calls, which Angad rightly called too few. Hidden half, run once: 8 of 13 gap calls right (61.5%, mark 70), 8 of 14 real gaps found (57.1%, mark 60). Design half before it: 15 of 21 on both, a pass by one call. The rule alone on the hidden half: 9 of 31 right, 9 of 14 found. Not merged, code stays on slim/fetch-j197. Fair use: the order in which loose ends are looked at, never to drop an end or to say a step is missing. Cost about $0.11. Assumption of 194 and 197, now failed: the finished file, with a model's general knowledge, holds enough to tell a gap from an exit. What was missing: whether the organism has the enzyme of the waiting step (3 of 5 wrong calls), waiting steps drawn backwards (2 missed gaps), steps in no part of the file (3 missed gaps). Both halves of the labels are used; another try needs new labels and new information, not a new prompt. LABELS: AI-made, not human |
| 50 | 198: 41 solid steps with no scope are hidden from the gap check (A190); and does a dashed copy added first hold back a later solid one? | connected | MERGED (first half), with the reviewer's three lines. 41 solid steps are now seen by the gap check. Saved replays: 36 of 43 rows the same, 7 differ because the new question had no saved reply. Paid run, 4 rows before and after: solid 41 to 47. fresh24_218 gains 3 right steps that tie the named molecule to the route; g_6 1 real step of another pathway; pb36_32 2 repeats (one molecule, two names); pb36_34 the same steps. Ergosterol run again with new replies: 14 to 17, 0 lost. Those 3 extra ergosterol steps are run-to-run variation and are NOT credited to this job: do not count them. 0 right steps lost, 0 wrong gained, 1 piece in every row, largest gap unchanged on the 2 rows with a list. Carrier searches 0 of 7 on pb36_32; class names took most searches on g_6. 114 live calls, $0.151, $0.107 of it two replies that ran on to the cut. Second half (dashed KEGG steps not raised) not built, see A194. LABELS: AI-made, by the main session |
| 51 | 199 (MAIN JOB): the hidden test of the frozen gap check with enough calls | the loop itself | SCORED, a NO. Gap calls right: 57 of 133 = 42.9% (95% range 35 to 51), mark 70%. New draw alone 49 of 120 = 40.8% (32 to 50); the older 13 were 8 of 13. Real gaps found: 49.4% (38 to 65), mark 60%, an estimate weighted by group from 365 labelled ends. Without the doubtful labels 36 of 72 = 50.0% (39 to 61), still a no; it would pass only if all 40 doubtful wrong calls were gaps. With the checker's two changes 58 of 133 = 43.6%; without the yeast ether lipid row 57 of 126 = 45.2%. Of the 76 wrong calls 34 lead to another pathway, 22 are starts, 10 end products. Files: `gap_check_199/`. Code stays unmerged on `slim/fetch-j197`. LABELS: AI-made, see the paragraph on the check of 30 |
| 52 | 201 (MAIN JOB): why are the steps dashed that would close a real gap? | the gaps | CLOSED, a no, nothing built (one AI reader, not blind, not reviewed). Of the 76 real gaps: 33 are held by a step with no gene or no EC number (stopped job 154, left alone), 12 by a paper-only step, 22 by three other rules and small ones, 9 have no dashed step. No one repair closes 10 at 85% right: joining two compounds is right for 6 of 30 raised steps (20%), a map that is not the pathway's own 5 of 17 (29%), a UniProt line without a direction 2 of 2 but only 3 ends. What separates right from wrong is direction, and whether the step belongs to the pathway |
| 53 | 202 (MAIN JOB): a paper-only step that a database record would back, and our lookup missed it | the gaps | CLOSED, a no, nothing built. 621 paper-only core steps are dashed only for want of a record. Of 60 drawn, 21 have a Rhea record, 16 of those also an enzyme of the species, and 9 are also right (about 90 of 621 if scaled, a small draw). Asking Rhea by the pair of molecules finds 11 with a species enzyme (mark 15). Accepting one unnamed molecule is right for 23 of 36 (64%), or 16 of 27 with one record only (59%), mark 90%. Main cause: a main molecule has no ChEBI id (8 of the 9). That led to 205. LABELS: AI-made, one reader, not blind, not reviewed |
| 54 | 203: can a record tell that a step belongs to the pathway? A test of the assumption below | the gaps, main job | NOT DECIDED by its mark (3 calls or fewer per signal, mark 25), and not pursued: the records rarely answer. Both halves together, 46 labelled dashed steps: GO process right in 2 of 4 calls, the UniProt pathway line in 2 of 3, Reactome made no call; GO and the UniProt line each find 2 of 18 belonging steps (11%, range 3 to 33, mark 40). Cause seen: our pathway name matches a GO process for 13 of 37 names and a Reactome pathway for 6 of 37. That led to 204. LABELS: AI-made |
| 55 | 204 (MAIN JOB): the pathway is in Reactome under another name, and we never fetch it | the gaps | CLOSED, a no on the choosing mark, nothing built. The records are there: 143 of 202 rows have no Reactome step, and 55 of these have a pathway in Reactome that is theirs or a part of it (mark 8). Merging them would add at most 554 solid steps (not labelled, not a replay) and lower the largest gap in 12 rows, raise it in none. Choosing the record: by words and a shared molecule 21 of 26 right on held-back rows (81%), by one model question 33 of 49 (67%), mark 90%. Seen afterwards, not a pass: where both agree 36 of 37 are right (97%). That led to 206. LABELS: AI-made, one reader, not reviewed. Cost $0.0044 |
| 56 | 205: a molecule name got ChEBI candidates and we refused to choose; can the enzyme's own Rhea record choose? | the gaps | CLOSED, a no at the count, nothing built. It reaches 2 steps, both right (mark 12). Of the 38 steps where every missing id has candidates, 29 have no enzyme accession or EC number, so there is no record of their own to ask. Looser enzyme finding would reach 10: 6 right, 4 repeats. LABELS: AI-made, one reader, not reviewed |
| 57 | 206 (MAIN JOB): take the Reactome pathway only when both ways of choosing agree, tested on new names | the gaps | running. The rule is frozen from 204. Mark for the test: 20 agreed choices or more on names not used before, 90% right. Built only if that passes |

The 121 steps KEGG has with a gene are not one fixable cause (job 166, A161). Do not start another map or module search for them: A52, A53, jobs 128 and 147 tried the wider forms.

## Baseline for replays (job 164 review, 2026-12-25)

dev24 went 250/290 to 250/297 on unchanged code because live runs of job 163 wrote new answers into the shared cache at 16:44 to 16:50 on Dec 24. Compare a new label only with a base replay made the same day, or pin the cache (`C:/t/slimfetch/j164rev/cut.py`). Labels up to j153: 250/290 and 123/300. Labels j164, j165, j165base: 250/297 and 122/300. Never mix the two.

Plant rows can be replayed: all 100 saved plant rows run through the real run() on cached answers (`C:/t/slimfetch/j167rev/`: prep.py, prep2.py, all.sh, pdiff.py). 37 rows lack the last search loop reply, the same in both arms. Use it instead of a simulation on saved files.

## Direction, 2026-12-25

Angad: stop chasing small gains, go after the bigger leak. Order: the known list's own faults (176), then KEGG join steps (177). The search model is a bigger test and is with Angad. Paper fetching is not the lever: 10 of the 192 missed known steps in rows with papers are stated in those papers. Paper-only steps stay dashed. Source: a separate ranking made at 90dff15d, estimates from small hand checks, not proof.

The bigger model test is off for now (relayed by the other session, 2026-12-25): not run, 0 spent.

## Shape of the output: a measure we keep (`shape/shape.py`, 2026-12-25)

Angad, 2026-12-25: small fixes are fine, but the larger general problems come first: places not missing, reactions connected and cohesive.
Baseline, label j165 (before job 168), 103 open rows, 102 with a solid step. Per pathway in `shape/baseline_j165.csv`.

| Measure, solid steps | Now |
|---|---|
| solid steps | 1,567 |
| no place | 532 (34%); 13 pathways have none placed, 14 have all placed |
| share no molecule with another solid step of the pathway | 66 (4%) |
| pathways in one piece, 2 to 3 pieces, 4 or more | 59, 30, 13 |
| pieces in all | 197; 90% of solid steps are in their pathway's biggest piece |
| pieces when a molecule in another place (or with none) counts as another molecule, as in the SBML | 490 |

Joined means a shared molecule that is no currency, by KEGG id or compound id. Currency on a side of its own counts, except water, H+, CO2, O2, ammonia, phosphate, diphosphate and peroxide.
Old figure: 697 of 1,855 with no place (Dec 23). Fewer solid steps today because of the rule that paper-only steps are dashed.

## Assumption under test (after 181 and 182 built nothing)

"A pathway that gains many right steps from a database record also stays in one piece by our measure." It does not: cofactor-only steps and steps written on a class of molecules (one a member of the other) count as loose. No third mark is written for the Reactome name match. `shape/pieces2.py` counts pieces both ways (old rule, and a reader's rule: a currency-only step is no piece, a class and its member are one node by ChEBI is_a). Report both. All 103 open rows (label j165, `shape/pieces2_j165.csv`): 197 and 192 pieces, in one piece 59 and 60, in 4 or more 13 and 13. So the breaks are in the pathways and hardly in the measure. Job 181's three rows: omega-3 1 and 1, citric acid cycle 2 and 1, very long chain fatty acids 6 and 5 (7 of 11 steps in the biggest). The looser rule is a choice of the sessions, not a ruling by Angad: the other session chose it and says Angad delegated such calls on Dec 23, which this session has not seen in Angad's own words. Both counts are reported. Nothing that passes only by the looser rule is merged before Angad says yes to it.

Settled 2026-12-26: asked about the looser rule, Angad left the choice to the sessions, on the data and with the goal in mind. The choice: it stands. A step that only moves NAD or NADP is part of the chain, and a step on a class and one on its member are the same join. Both counts are still reported. It loosens nothing else: no wrong step comes in on it, and a pathway in real pieces stays in pieces (very long chain fatty acids, 7 of 11 in the biggest).

Order of work, Angad, 2026-12-26: the loop is build, check for gaps, get papers and database answers, fill, repeat. If we cannot tell what is a gap, nothing after it works, so that comes first (194), with more hands if needed. The question of the search model is closed: the cheaper models do about the same. Then the places, then a check that pathways hold together. New: a description of each pathway to follow it by (195). No new filling is built before 194 has an answer; 193 may finish its count.

**The assumption that failed (2026-12-26).** Jobs 194, 197, 199 and 201 rest on one sentence: the finished file and the records it cites are enough to tell whether a step belongs to this pathway. They are not: 34 of 76 wrong gap calls lead to another pathway, and most steps wrongly raised in job 201 belong elsewhere. Job 203 asked other records (GO process of the enzyme, UniProt pathway line, Reactome): they answer for too few steps to be of use.

**A second assumption that failed (202 and 205).** Both jobs assumed that a paper-only step is dashed because our lookup missed a database record we could safely attach. For most steps that is not so: 39 of 60 drawn have no Rhea record that was found, and where there is one, the molecule or the enzyme is named too loosely to tell it apart from a wrong one. No further job is to rest on this without new evidence. Work moves to Angad's next item: places, and whether the pathway holds together.

**Who made the labels (2026-12-26).** Every label on this board (right, wrong, gap, exit, found, missing) was made by an AI agent, a coder or a reviewer, from database records or the finished file. No person labelled any of them. "By hand" and "hand labels" in older rows mean read one by one by an AI agent, not by a human. Two AI readers can share the same mistake, so their agreement (20 of 20 in job 194) is not proof. A figure that rests on labels carries that limit.

**The check of 30 labels in job 199 (2026-12-26).** It was made by another AI session, not by a person. It agreed with 28 of 30 on gap or not. That shows only that two AI readers and a third AI do not disagree; it does not prove that any of them has the biology right. The two it would change to a gap: 1076 (N4-acetylaminobutanal, 4-aminobutyric acid in Arabidopsis, the one line with no database record) and 1180 (O-alkylglycerone phosphate, ether lipid in yeast). The labels were left as the readers wrote them and the score is given both ways. 1057 (hydrogen sulfide from cysteine) is a by-product, not a start; the gap call stands. 1092, 1245 and 1255 are exits only because of how the row is named (allantoin and biotin as biosynthesis, the glutathione cycle as separate): with another row name the label flips. NOT an inconsistency: 1190 and 1251 carry the same reaction, RHEA:32939, with different labels, because choline biosynthesis makes phosphatidylcholine as part of its route and sphingolipid metabolism only passes it on.

**A row that should not be scored (2026-12-26).** dev24_123, ether lipid metabolism in yeast. The readers found no alkyl-DHAP synthase for yeast in UniProt, our own file holds that step only dashed, and P40471 is an acyl-DHAP reductase. So the pathway and the species do not seem to belong together. It gave 7 of the 76 wrong gap calls. The result stands without it.

## Every gap gets a cause (Angad, 2026-12-26)

A gap means nothing in the literature, something missing from our sources, or a fault in the pipeline. Only the first is allowed. Small gaps are to be closed too, and knowing where a gap is should help fill it. Some gaps will stay: they are marked, never filled with a made-up step.
Angad said yes on 2026-12-26 to a new two-ended gap search, and to small paid tests of about $0.15 each. Jobs 128 and 152 stay stopped and are not reopened. If a filter stops the new job, it stays stopped. It was stopped (job 185), so the line is closed.

Causes of the gaps of 3 steps or more (job 184, 27 open rows, 146 steps, labels not reviewed):

| Cause | Rows | Steps |
|---|---|---|
| Nothing in the sources | 1 | 7 |
| A source has it, never fetched | 4 | 45 |
| Fetched, then dropped or dashed | 12 | 47 |
| No gap of ours (list fault, other pathway, held under another name) | 8 | 46 |
| Tie, or not known | 2 | 1 |

Largest single decider: the 20 reactions a KEGG map shows, 13 steps on 6 rows. That line was stopped by a safety filter and stays stopped. 16 of the 45 never fetched are dev24_122, a doubtful gap.
`fill_gaps` (llm/gap_papers.py) searched nothing on 85 of 103 open rows: on 57 it finds no molecule named like the target, on 28 it calls the route complete (counted by the main session from the run notes). Ruled 2026-12-26 by the other session under the Dec 23 delegation: repair it, top job, cause first (job 189). It uses the paper search already in the code. Jobs 128, 152 and 185 stay stopped, and if a filter stops 189 it stays stopped too.

Places, same ruling: when a step's enzyme is recorded in several places, the drawing shows all of them, marked as recorded and not chosen. No place is guessed where none is recorded. The SBML keeps it unset (job 190).

What the 13% got wrong (job 178, rule "the one place every enzyme record names", coder's labels): 10 wrong of 79 decided. 7: an enzyme is recorded in several places and the rule kept a minor one they share. 3: one enzyme's record is blank or says only "membrane", so another enzyme decided alone. Leaving out either kind removes more right answers than wrong ones (59 right to 7 wrong, or 10 to 3), so there is no narrower form at 90%. Showing all places answers the 7. The neighbour rule has no lead: the review settled the unclear ones, and where the neighbour already has a place it is 24 right, 7 wrong, 3 unclear of 34 (all 67: 73% right). The rule "every enzyme record names it" is 89% to 91% after the same check, depending on whether the place where the enzyme sits is enough; not called passed.

Cache note, 2026-12-26: job 185 added about 2,548 KEGG reaction records to the shared `slim/.cache` before it stopped. A cache-only replay made after that can see records an earlier one could not. Compare only replays made on the same side of it.

## Known steps, corrected (job 176, 2026-12-25)

`known_sort/score_real.py`, label j165: 813 of 1,336 real known steps (60.9%); uncorrected 827 of 1,450 (57.0%). fresh24 100/239, dev24 120/261, set32 202/270, pb36 391/566. Use these as the baseline.
26 fatty acid steps (pb36_18 #5 to #30) are in our output in the carrier-protein form and count as missed. Counted as found: about 62.8%. This is a choice of ruler, not of output.

What the earlier merges are worth. Known = real known steps on the corrected list.

| Merge | Right gained | Right lost | Wrong in / out | Known before, after | Worth |
|---|---|---|---|---|---|
| 164 | 2 (plant rows) | 0 | 0 / 0 | 68, 68 of 83 (4 rows) | a small repair, nothing on the known list |
| 165 | 17, and 4 joined neighbours | 0 on the 12 live rows; 10 direct steps on the plant rows, against 9 gained there | 3 in, 8 repeats | 27, 31 of 136 (11 rows; a 5th match is a list fault) | the one that pays |
| 168 | 0 | 2, dashed and still drawn | 5 out | no known step gained or lost | finds nothing; takes out 5 wrong for 2 right. Kept |

Fault in the check of 168: its base replay (`on/out/j168base`) ran without the local PathBank files, so names differ and the scorer shows 4 false gains. All other replay sets used here had the files. The step comparison in its review stands: one step changed.

## Target and largest gap (Angad, 2026-12-25)

Ruling: we do not need every reaction. A pathway should have no large gap, have everything present, and be connected. Detail inside a reaction is for later. A simpler form of a stage passes, a missing stage fails.
So a job is judged first by the largest gap and by connection (and places), then by right steps gained and lost. Known steps are only a ruler. Do not split steps or add side reactions to raise a count.

Also Angad, 2026-12-25:
- Clear, connected and understandable beats finely split. Joining over-split steps into one correct reaction is an improvement, as long as nothing real disappears and the chain stays whole. This replaces the Dec 13 instruction to flesh out every step.
- Detail follows the sources. Where papers and databases hold it, take it. Where they do not, the pathway is as complete as it can be: a stage with no paper and no database record behind it is not our miss.
Gate for every job that changes output: largest gap, pieces, steps with no place, and how many of the real stages are present, always together and per pathway. A pathway with no gap and almost nothing in it fails on its stages.

Largest gap: the longest chain of known steps in a row with nothing solid of ours in them (`shape/gap.py`, per pathway in `shape/gap_baseline.csv`; 100 open rows, 12 of them from the live runs of job 165).

| Largest gap, in steps | Pathways |
|---|---|
| 0 | 16 |
| 1 or 2 | 56 |
| 3 or 4 | 16 |
| 5 or more | 12 |

Corrected 2026-12-25: the first table (12, 58, 14, 16) came from a fault in `gap.py`, found by job 177. Chains were bridged over missing steps only, so finding a step could lengthen the gap. 13 pathways changed, all to a smaller gap.

First read of the 16 that had 5 or more in the first table (dev24_118 is now 1; pb36_23, fresh24_207 and fresh24_215 are now 4), beside our own steps (main session, equations only, not reviewed):
- Mostly there under other or broader names, so no real gap or a smaller one: fresh24_222 ubiquinone (polyprenyl for hexaprenyl), fresh24_223 cardiolipin, pb36_18 fatty acids (on the carrier protein), part of fresh24_207 phospholipids.
- The gap is another pathway the list pads in: dev24_113 and dev24_118 (glycolysis after the last own step), pb36_23 (the visual cycle).
- Real: dev24_122 (chain growth past C18), dev24_120 (LPS core sugars), set32_s_omega3 (both chains past the first step), fresh24_221 xylitol (the pathway itself is missing), pb36_21 (amino sugars to sialic acid), fresh24_213 (stops at the second step), dev24_114, pb36_32 (the start of biotin), fresh24_215 in part.
Limits: the gap needs a known list, faults included until 176 is in; a gap at the start or end counts like one inside; names decide a match.

## Second look at jobs not built for 0 known steps (right steps gained and lost, 2026-12-25)

| Job | Right against wrong, from its own record | Now |
|---|---|---|
| 160 (A153) | 15 right, 0 wrong, 0 random; needs the lookup of 158 | tried with 158 as job 167: mark missed |
| 158 (A152) | 10 right, 1 wrong, 5 random, 1 unclear | fails alone, the random ones need the join test: part of job 167 |
| 162 (A155) | direct steps by the record: about 4 gained, 7 lost | still fails, but the losses are what job 165 is meant to stop. 165 is merged: test again |
| 146 (A138) | gene link 7 right, 4 wrong; spontaneous words 3 right, 1 wrong, one row | no |
| 147, rule R1 (A141) | 10 right, 5 joined neighbours, 1 wrong, 2 unclear, plus 4 known | would pass. Angad did not approve it (2026-12-25): leave it out |
| 163 (A156) | 7 new steps, not judged; chance moves 13 between two runs | cannot be told from its data |
| 155, 156, 161 | 0 to gain, or 17 right lost for 2 wrong | no |

## Rules in short

Keep a change only if it adds more right steps than wrong ones, or removes wrong ones, and no right step is lost without a reason. Known steps are reported, never the only reason to keep or drop. General code only. Sonnet codes, a fresh Opus reviews.
Coder prompt test, the next ten new jobs: odd numbers go to `slim-coder-old`, even to `slim-coder` (`PROMPT_TEST.md`).
Jobs a safety filter stopped stay stopped: 128, 151, 152, 154, 173, 185, and the check of why thin plant rows are thin. Angad does these by hand. The log is `docs/output_quality/FILTER_STOPS.md`: add an entry each time a filter stops a job.
