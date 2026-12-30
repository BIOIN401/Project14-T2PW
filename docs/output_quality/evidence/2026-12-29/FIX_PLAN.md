# Fix plan, 2026-12-29

Angad asked on 2026-12-29 for a detailed plan to fix the faults and for it to be carried out, without the code growing. This lifts the pause of 2026-12-27.
The draft came from another Claude session; its claims about the code were checked at 803166dc before this was written, and four parts were held (see below).

**Language: Python stays.** The faults are in rules and checks. A rewrite would remove none of them and would add new ones.

## Size budget

**Ruling by Angad, 2026-12-30:** "That's fine that's a small number of lines it's only an issue when we have thousands of file adds".
Read as: the zero-line limits below are dropped, and a reviewed fix is not held over tens of lines. Every job still reports its lines, writes no code for single examples, removes what it replaces, and packs nothing. The text below is kept as the record.

| | Start (803166dc) | Now |
|---|---|---|
| `slim/t2pw_slim/**/*.py` lines | 24,616 | 24,406 |
| `slim/tests/set/*.py` lines | 1,458 | 1,641 |

Neither the package nor the sum of the two may be higher at the end. No file over 400 lines, nothing packed onto long lines. Each job reports lines added and removed.
Job 281 adds to `tests/set`, so the package must shrink by as much. Candidates: `checks/verify.py` (44) and `possible/extend.py` (148), both off by default. `run.py`, `config.py` and
`tests/unit/test_extras.py` also name them. They go only if nothing else uses them and a reviewer agrees.

## Jobs

| Job | What | Status |
|---|---|---|
| 281 | Scorecard with separate marks, so a wrong pathway cannot pass | A NO on M7, not merged. See below |
| 281b | The same marks, no overall pass | MERGED d67edc25, reviewed. 754 unit tests pass |
| 282 | Count only: is the title molecule in the file, confirmed, dashed or absent, in the 44 finished rows of `PLANT_RUNS_2.md` | DONE, table below |
| 283 | One title match in place of three (`second_look.target_ids`, `title.title_matches`, the names from `target.target_names`) | MERGED 84b77d2d, reviewed. 764 unit tests pass. See below |
| 284 | First line of the page and a plain field in `summary.json` say when no confirmed step makes the title molecule. Built on job 276, which mended some of these sentences | MERGED d657fb70, reviewed. 790 unit tests pass. No step or SBML changed. +30 -13 package lines. Findings in A222 |
| 285 | One reaction drawn twice (h_207), label names (h_219), two names for one molecule. Join only on equal ids or structure. Read job 200 first. Now: one Rhea reaction, drawn once; counted before anything is built | DROPPED, no real gain. See below |
| 290 | The repeats again, under Angad's two rulings below | MERGED 230463ff, reviewed. 761 unit tests pass. See below |
| 291 | One molecule, one entry in `pathway.json`: a general form folds into its exact form where ChEBI links them. Count first. The package may not grow | MERGED 3e0cc78a, reviewed. Angad accepted the 25 extra lines. See below |
| 292 | Count only: how often a model reply is not the JSON we asked for | DONE. Mark met on paper, but a schema would not mend it. See below |
| 293 | Two small gaps in reading replies: the key "steps" written twice loses the first list, and synonym pairs written as objects are dropped. No schema | after 283, count of what it changes first |
| 294 | Checked base first: count only, how many first steps do not hold later, and how much the search built on them | DONE, both marks met. See below |
| 295 | Checked base first, smallest form: show the search which first steps have no database record, and let it back them | DROPPED after the live test, 37 of 40 runs, $0.2535. 1 step gained in both runs and 0 lost; the missing 3 runs could bring it to 4 at most against a mark of 5. No pathway got better as a whole. See `../2026-12-30/live295/RESULT.md` |
| 296 | A and B of the design review: do rejected records count as proof; how many paper steps rest on Rhea alone. Count only | Reviewed. A is 4 against a mark of 5: not met, not built. 8 of the 10 steps in its widest reading are described by their records, so a strict field would dash right steps. B is **194 of 2,816 (6.9%)**, plants 154 of 1,116 (13.8%). The first count, 166 and 133, was too low: it took the same Rhea id cited twice as other support. B waits for a ruling |
| 297 | C: exact ids dropped on the way in. Count only | Reviewed. Molecules: the first count of 18 missed 3 (records wrongly called not cached). It is 21 in total, 18 to 20 distinct, against 20: met on the total only. Repeated steps: 11, 10 distinct, met. An id on `Part` would fix no confirmed step for sure, so it is not built. Job 300 is the smaller fix |
| 298 | D: a note in the SBML when a direction is not known | MERGED 60e55528, reviewed. 779 unit tests pass. The note says it is not recorded whether the step also runs backwards |
| 299 | "Runs both ways" only when a source says so: unsure KEGG map steps get it today with none, and it spreads to confirmed steps | MERGED ce95d96c, one line. 44 saved rows replayed: 593 steps, 591 of them dashed, no longer say "both ways", none gained or lost. Mark R1 was 0 and is met only for database steps: 11 paper steps keep the value the model gave, 3 of them against their quote (A223) |
| 300 | C, the smaller fix: when Rhea's record is put on a step and exactly one molecule on a side has no ChEBI id and is the only one left, it takes the record's id, then same ids join as today | MERGED 9d89e8e6, reviewed twice. In the replay of 267 rows 7 ids written, 0 wrong, 5 repeated steps joined, no other solid step lost. 786 unit tests pass. +85 -7 package lines. Joined molecules now also keep their other database ids |
| 301 | P1: AraCyc (PlantCyc) matched by molecule ids. Today a step is taken only when the pathway name is the same. Count first: faded paper steps with no database record that AraCyc backs with a gene. Build only at 10 or more in Arabidopsis rows and 90% right in a reviewed sample. If built: one general lookup beside the KEGG one, predictions labelled as such | Reviewed, NOT built. The marks were met (12 distinct after review, 15 of 16 right) but the gain is too small: under today's rules it would confirm 4 more reactions in 152 rows, and 1 wrong one. Of 20 steps on Rhea alone, 15 have a true AraCyc entry and 4 a wrong one. Job 305 repairs the reader |
| 302 | P2: MetaNetX, count only: repeated steps left after 290 and 291 that share one MetaNetX reaction id. Licence CC BY 4.0 as reported, to be checked | next |
| 303 | P3: BRENDA. Not downloaded: its licence is Angad's to accept. After 301, list what we would use it for | after 301 |
| 304 | A "not found" from a database is kept for good, also when it was wrong. ChEBI has GABA (59888), our cache says it does not. Count first, build at 20 false answers or 5% | MERGED, reviewed. 56 of 56 ChEBI "not found" answers asked again were wrong; ChEBI says it for everything in short spells. Asked again after 1 day now, and a dead host is tried once. Cached replay of 6 rows: 1 right step gained, 0 wrong, 2 steps of one row not judged. 789 unit tests pass. +38 -7 package lines. Cached replays count more misses now |
| 305 | The PlantCyc reader drops reversible reactions (`<-->`): 484 of 3266, and 49 of 804 pathways lose all of theirs. The run then says there is no such pathway | DROPPED, mark not met. With the Rhea stage in: 3 right new steps (one weak), 5 repeats against a mark of 0, 0 lost. Fault logged as A218, open |
| 307 | What keeps whole pathways from being good: a ranking by counts | DONE, last section |
| 306 | Follow-up of 304: once ChEBI answers for the charged form of a molecule (59888), the molecule takes that id and loses its HMDB, PubChem, CAS and DrugBank ids in 4 rows, because only that one entry is read for them. KEGG stays | CLOSED, logged as A220: it changes 4 of 267 rows, too few for a job |
| 286 | Setting only: `SLIM_SEARCH_PAPERS` 6 against 3. Judged only on steps that come from papers 4 to 6: right, wrong or repeat. Dropped if that cannot be read cleanly for under $0.15 | A NO, the setting stays at 3. See below |
| 287 | Each step on the page: confirmed by a database, stated in a paper, or inferred; list where two sources disagree. Display only | after 284, same files |
| 288 | Confirmed steps with no place | CLOSED without a job. Job 178 counted the causes on 758 such steps, no placing rule met its mark, and the page already says "place: not stated" and why |
| 289 | Remove the two unused parts, to pay for the new lines | MERGED 46d62ff4, reviewed. 752 unit tests pass |
| last | Live check: 10 names never used, and the 7 rows whose title molecule no confirmed step makes | last |

## Held for Angad, not started

They come too close to jobs a safety filter stopped, or to what `OFFLIMITS.md` says not to work on.

| Part of the draft | Close to |
|---|---|
| Search the papers for the title molecule when nothing makes it | 152 and 185, code that searches loose ends or a break in the chain |
| Count by which rule a step to the title molecule was dashed | 154, steps dashed for no gene |
| Count where papers were lost, and why 23 rows had none | the check of why plant rows are thin or empty |
| Why the 6 failed rows failed | the same |

So the largest fault, a product that nothing makes, will be named correctly and shown plainly by this plan. It will not be closed by it.

## Keep or drop

- Marks are written before the code and do not move after a result is seen.
- One small change at a time, before and after on saved runs. Judged by right steps gained and lost and by the marks of 281. No gain means dropped.
- Merge to `slim/loop` only after a fresh Opus review and passing unit tests.
- Live calls: under $0.15 a test, under $0.40 for the round. Model gemma-4-31b-it. Weekly usage stops at 90% (60% at the start).
- Stop after two rounds with no real gain. A job a filter stops is logged and left.

## Job 282: where the title molecule stands, 44 finished rows

Counted by script from the saved files, using both title matches the code has today. No reasons were looked for.

| | Rows | |
|---|---|---|
| Made by a confirmed step | 18 | 202 205 207 208 211 212 213 214 217 224 225 230 231 232 234 239 246 250 |
| Made only by a dashed step | 12 | 218 219 221 222 226 229 235 238 243 245 247 248 |
| Only used, by a confirmed step | 1 | 215 |
| Listed, in no step | 1 | 242 |
| No molecule matches the title | 12 | 203 206 216 220 223 227 228 233 236 237 241 251 |

- In 11 of the 32 rows with a match, only the wider match (synonyms, stereo marks) finds it. `second_look.target_ids`, which the gap search and the page use, does not. That is the case for job 283.
- At least 3 of the 12 rows with no match do make the molecule in a confirmed step under another name (203, 206, 237, read from the step lists by an AI). So the 12 are a mix of names and real misses.
- Dashed steps make the title molecule in 12 rows. Which rule dashed them is held (see above).

## What older jobs already settle (NOW.md, checked 2026-12-29)

- **189**: the empty gap search is an old finding. It searched nothing on 85 of 103 rows, on 57 of them because no molecule matched the title. A general repair touched a known missing step in 29 of 158 picks,
  and where the search did run, 50 searches gave 1 step. Not rebuilt here. Job 283 gives the gap search a wider match but does not claim it finds steps.
  If Angad releases the held search for the title molecule, it is narrow: only that molecule, only when nothing confirmed makes it, databases first and papers last. Asking databases across a break is what 185 was stopped on, so it stays held.
- **243**: two equal runs often differ, and one row needs about 3 to 26 runs a side to see a gap change of 2. One run a side settles nothing. So 286 and the last live check are read step by step and not by comparing totals.
- **200**: of 36 pairs of compounds that share a record id only 16 were one molecule. An equal id alone is not enough for 285. Left over from it: 9 repeated steps, all with a general and an exact form of one molecule.

## Job 281: the score, reviewed 2026-12-29 (AI-made)

- The fault is real: today's score passes 32 of 32 keys with every enzyme swapped, the wrong organism, every step doubled or junk steps added, and 2 of 32 with every step reversed.
- The single marks catch these: enzymes, organism, repeats, extra steps and backwards each fail 32 of 32. The missing title step fails in 19 of 19 keys that can be judged.
- M7 failed: 12 clean keys fail a mark, 2 by a fault of the scorer and 10 by a badly chosen limit (the route must end at the title molecule).
- The headline failed: a pathway of one step, the title step, passes all nine marks on 18 of 19 keys. So 281b drops the headline and keeps the marks.
- The enzyme mark compares names only. On 32 saved runs 30 of 139 pairs count as right, and at least 34 of the 109 misses are the same enzyme under another name.

For Angad: what should count as an overall pass? The reviewer proposes at least half of the known steps found, on top of the marks. Even then a full key with as many wrong steps added passes on 13 of 32.

## Job 281b: merged 2026-12-29

- Each mark prints on its own, beside today's score. Nothing says a pathway passes overall. **Never quote the marks without the score line**: a one-step pathway still gets nine times "pass", and only that line speaks against it.
- Some wrong pathways still pass today's score and all nine marks: half the enzymes wrong 7 of 32, every enzyme on every step 7, first half of the steps missing 6, whole key plus as many wrong steps 5.
- Lines: `tests/set` +185 -2, `tests/unit` +113, the package 0. The 183 are owed: the package has to shrink by as much (289 first).
- Small and open: a run file with no organism stops the whole batch (`marks.py:47`, `:89`; none of 336 saved runs is like that); mark 3 says "wrong" where only the name differs (`marks.py:118`).

## Job 289: merged 2026-12-29

- `checks/verify.py`, `possible/extend.py` and their two settings are gone: package +3 -227, tests -44 (2 tests). Package and test tools together are 26,047 lines, 27 under the start.
- All 50 plant runs recorded both settings as off. A `.env` that still names them does nothing and raises nothing.
- **M2 is recorded as missed.** `run.settings` in `pathway.json` no longer lists the two settings, and the mark said 0 changed bytes. The brief contradicted itself (M1 wants every name gone).
  The reviewer calls it harmless: nothing reads those keys, 0 steps gained or lost, SBML, pictures and text the same bytes. Merged on that approval.
- `slim/.env.example` could not be read (deny rule). It may still name the two.

## Job 285: dropped 2026-12-29 (labels by the coder, AI-made, not reviewed)

- Cause in h_207: two different KEGG records keep the steps apart although both carry the same Rhea id.
- Count over 261 finished rows: 57 pairs of confirmed steps share a Rhea id, in 35 rows. 39 are one reaction twice, 8 the same reaction in two places, 5 in two directions, 4 a doubtful Rhea match, 1 other. Today's code already joins 9 of the 39.
- The rule that is safe joins 1 pair in 1 row, h_207 itself. A wider one joined a wrong pair. It also keeps the fuller equation, which takes both ammonia and glutamine, and folds the cleaner one into it.
- So it is not merged: 1 repeat gone, on the row it was built from. Code 3ddf4c54 on `slim/fetch-j285`, on this machine only.
- What would pay: 24 of the 29 repeats left apart write one molecule as two compounds, or lack a molecule. Joining those needs Angad's word on the open question of job 200: do a general form and its exact form (UDP-glucose and UDP-alpha-D-glucose) count as one molecule?
- Names with a radioactive label stand in 0 confirmed steps of the 261 rows, only in dashed ones. Nothing to build.

## Job 286: six papers against three, a no, 2026-12-29

All 9 rows of the plant batch that kept 3 papers, run again with 6 allowed on the same code (`C:/t/plant50/n6`, marks written first in `C:/t/slimfetch/j286/JOB.md`). Cost $0.042.

| Mark | Result |
|---|---|
| M1 rows that keep more than 3 papers, at least 5 | 6 of 9, pass |
| M2 confirmed steps that only a new paper brings, at least 5 | **2, a no** (h_218, h_251) |
| M3 right or wrong | not asked, because M2 failed |

- 11 papers came in over 6 rows and 31 steps name one of them. The other 29 are faded, or also rest on a paper the first run had.
- Seen beside the marks: confirmed steps went up in 3 rows (h_218 7 to 8, h_222 4 to 5, h_213 7 to 10) and down in none. Four of these five do not hang on a new paper alone, so chance cannot be told from gain (job 243). They were not judged.

## Ruling by Angad, 2026-12-29: general and exact form

"Yeah count as one if they have same rhea id". A general form of a molecule and its exact form (UDP-glucose and UDP-alpha-D-glucose) count as one molecule **when both reactions carry the same Rhea id**.
This answered the open question of job 200, and job 290 was built on it. The third ruling below goes further.

**Second ruling, 2026-12-29 (his words: "Yes, count as one").** Two steps with the same Rhea id and the same main molecules count as one reaction, even when their KEGG records differ.
It covers only steps whose main molecules are the same. It was asked about h_207.

**Third ruling, 2026-12-29.** On UDP-glucose and UDP-alpha-D-glucose: "The glucose ones are the same molecule bruh they should be combined". And: "we shouldn't be writing a bunch of extra code for specific examples I think we need to enforce our json better".
Read as: one molecule, one entry in `pathway.json`, by one general rule where compounds are joined, and not by repairs step by step. Job 291 counts first and then builds it. Alpha beside beta, and D beside L, stay apart.

The four held parts are still held.

## Job 290: repeats joined, merged 2026-12-29

| What | Result |
|---|---|
| Listed pairs that join | 11 of 30. That is 8 boxes fewer and 5 different reactions, in 6 of 267 saved rows (two of them replay one pathway) |
| Wrong joins | 0 of 11 (labels by an AI reviewer) |
| Sources, enzymes, ECs, papers lost | 0 |
| Rows without a join | 261, all byte-equal in `pathway.json` and SBML |
| Lines | package +41 -16, tests +85 |

- It finds no new step. The mark counted pairs, and 11 pairs met "at least 10"; counted as boxes it would have been missed.
- In h_207 the kept step uses glutamine and not ammonia, as the Rhea record does.
- The review found two holes no saved row hits, both closed before the merge: two stereo forms under one Rhea id could fold into one step, and a record read for the reverse direction could keep the wrong equation.
- **Not covered:** a general form that states part of its stereo does not join its exact form. The example of the first ruling, UDP-glucose and UDP-alpha-D-glucose, is one. It stays drawn twice until job 291 is in.
  The ChEBI parent and child link is read by `sources.chebi_compound` but not used for joining. 12 more of the 30 have a molecule with no id.
- A smaller version without the h_207 part (766b00fc) was made before the second ruling. It is on `slim/fetch-j290` and not used.

## Job 292: model replies that are not the JSON we asked for, a count, 2026-12-29

250 plant rows, 1,703 different replies kept. Labels AI-made, not reviewed.

| What | Count |
|---|---|
| Not valid JSON | 1, mended |
| Thrown away for their shape | 3, all in the search loop |
| Steps dropped because one side is an empty list | 71 |
| Steps lost because the reply wrote "steps" twice | 13, in 6 replies |
| Synonym pairs dropped because written as objects | 92 of 639 in the run files |

- The mark was 2 lost in 100 replies kept. As written it is met, 4.8. The mark was badly put: it set steps against replies and did not say if an empty side is a fault of shape. Without the empty sides it is 0.9.
- A strict schema is not proposed. Those 71 steps have the right keys and types: the model named no product or no substrate. A schema could only force it to write one, which may be invented.
- What code can mend is the two lines at the end of the table. That is job 293. None of the 13 steps has met the quote rule yet, so how many would count is not known.
- Not known: the reply text of the search loop for the 200 older plant rows.

## Checked base first (jobs 294 and 295)

Angad, 2026-12-29: "I think in our json we need to enforce everything before we start actually applying it". He means the first pathway goes in with things mixed up and is then filled out on that base.
The code agrees on the order: `run.py` runs the second look, the gap search and the search loop first, and the lookups, Rhea, joins and database checks after.

1. **294 counts first.** A new order is worth a test only if at least 15 in 100 confirmed first steps do not hold later, and at least 10 in 100 added steps or search calls hang on one.
2. **295 moves checks, it writes none.** After the backbone and before the second look: the lookups, one entry per molecule (job 291), the organism check, and Rhea where it can run that early. `look_up_added` already looks up only what came later.
3. A first step with no database record is SHOWN to the search as not confirmed. Its status is not changed yet, and it is not deleted.
   Reason, in the code (`scope.dash_unconfirmed`): dash it before the search and a database step that is linked only through it falls too. The final rule dashes it at the end, as today.
4. The final checks still run at the end over everything.
5. Prompts change, so the cache cannot settle it. A small live test under $0.15, read step by step: right steps gained and lost, wrong steps gone. No clear gain means dropped.
6. The package may not grow.

### What 294 found (44 finished plant rows, replayed from the cache; labels AI-made, not reviewed)

| Mark | Count | Asked for |
|---|---|---|
| C1 confirmed first steps that do not hold | 159 of 341, 47 in 100 | 15 |
| C2 added steps that hang on one | 31 of 101, 31 in 100 | 10 |
| C2 search loop calls spent on one | 60 of 380, 16 in 100 | 10 |

- **It is almost all one thing:** 154 of the 159 are steps that a paper states and no database confirms. All of them are faded at the end, but the search was shown them as settled. None of the 162 steps from a database alone was faded.
- Steps that were joined wrongly or turned round are rare: 0 gone, 0 turned, 4 joined into another step.
- A faded step may be right. This count shows what the search leaned on. It does not show that a new order finds more.
- 10 of the 13 gap targets are molecules that stand only in such steps. 74 of 398 first molecules have no database id.
- 15 of the 31 hanging steps have the same main molecules as the failed step, so they may be the search confirming it, which is good. Without them it is 16 in 100.

## Job 291: one molecule, one entry, merged 2026-12-29

The rule: a general entry folds into its exact form when ChEBI links them by "is a", both have the same skeleton, and the exact form is the only one there. It runs where compounds are looked up. No names or ids of examples in the code.

| 267 saved rows | Result (labels by an AI reviewer) |
|---|---|
| Entries folded | 22 in 19 rows, all right. UDP-glucose and UDP-alpha-D-glucose are one of them |
| Confirmed steps joined as repeats | 14, all right. 4 dashed copies folded in |
| Rows without a fold | 248, byte-equal |
| Sources, quotes, ids lost | 0. Three enzymes of dashed copies stand in no step, as under today's rule |
| Lines | package +25, tests +111 net. 775 unit tests pass |

- **The size mark (B6, 0 or fewer lines) is failed and does not move.** Angad was shown the 25 lines and said "Yeah merge it".
- The first version was refused: 3 of its 33 folds were wrong (all-trans into 9-cis retinoate among them, which spoilt six confirmed steps), and it could fold L into D forms. All closed; 0 wrong in 463 further name pairs.
- Two entries with different KEGG ids never fold. So D-glucose and alpha-D-glucose stay two entries, and three right folds are lost.
- Limits: a general entry can fold into the only form beside it when a KEGG id is missing. Compounds added by the late KEGG check or by Rhea are not folded. What the early fold changes in a live run is not measured.
- The +25 counts in the whole: see the size rule at the top before the round is closed.

## Job 283: one title match, merged 2026-12-29

- The page and the gap search now use one function to find the title molecule. On the 44 plant rows they differed in 11 by the mark's measure, now in 0. With the ChEBI names only the gap search holds it is 5, was 12.
- 83 molecules in 62 of 267 rows are newly matched, all right by an AI reviewer. No step and no SBML byte changed. Package 1 line shorter.
- The first version was refused: three pages said no confirmed step makes thyroid hormones, catecholamines or phospholipids, although steps make members of them. The page now says nothing of an entry with no full formula.
- Price: that also silences a real molecule whose record was not read. 1 row of 267 today, and 17 would go silent if ChEBI were down.
- **For 284:** a missing formula must be told as "cannot tell". `pathway.json` cannot separate a class from a failed lookup today; `lookup/compounds.py` near line 110 is where it could be saved.
- For later: two real loose ends leave the second look's list in three rows (2-oxobutanoate, hypotaurine). No lost step shown.

## Job 295: why it starts smaller than planned

- Of 179 first steps that rest on a paper, 21 hold at the end. So "only a paper says this" already tells nearly all that the early lookups would tell.
- The search is shown such a step as "stated", and its rule 5 says not to repeat a listed step unless it is "possible". So it is told to leave alone the steps that need a record.
- 295 therefore changes what the search is shown and that rule. Moving the lookups comes only if this is not enough. It is judged by a live test on ten rows, two runs each way, marks in the brief.

## From the design review, 2026-12-30 (read at 3a97dbce)

General rules only. Count first, build only if the mark is met. The round stands 22 lines over its start with the test tools counted (26,096 against 26,074), which is fine under the ruling of 2026-12-30.

| Part | Fault | Mark | Fix if met |
|---|---|---|---|
| A (296) | A database record that was turned down still keeps a step confirmed. `scope.dash_unconfirmed` reads the verdict from the words of a note, and not every place writes those words | 5 or more confirmed steps with no Rhea match that rest only on such records | One accepted or rejected field on `Evidence`, set where a record is judged, read by scope, `quote_org.kegg_lines`, SBML and drawing. `_no_gene` and its patterns go. Decide what an old file without the field means |
| B (296) | Count only: confirmed paper steps whose only support is a Rhea match, as a share of confirmed steps | none | The number goes to Angad for a ruling |
| C (297) | Rhea, Reactome and KEGG give the exact molecule, but `llm/schema.py` `Part` holds only a name | 20 molecules with no id that a cited record names, or 10 repeated steps | An optional id on `Part`, used first when merging. The repair code it replaces goes |
| D (298) | An unknown direction is written in SBML as one way: 614 of 630 reactions in 41 rows | small build | Done: a note on the reaction |

**For every fix from now on the reviewer also asks: where else in the code is the same thing decided?**
Left out: why a gene is missing, the other jobs a filter stopped, and the four held parts.

## Focus from 2026-12-30: extraction from papers and databases

Left out of 301: new steps that AraCyc offers next to a gap (close to stopped jobs 152 and 185), and steps faded because no gene was found (stopped job 154).

## Watch list, from Angad's words of 2026-12-30
No excessive code, no hyper focus on one thing, watch the bigger picture. So:
- With each merge, report the package line count.
- Before a new job, say how many saved pathways it would change. A handful: log it in `ERRORS.md` and move on.
- Judge a change by whether whole pathways get better.

## What keeps whole pathways from being good, ranked 2026-12-30 (job 307, counts only)

Script `C:/t/slimfetch/j307/count.py`, results `counts.json` beside it. It reads the 267 saved rows with today's joins replayed (the output of job 300), through the package's own title match, pieces and loose ends.
248 different pathways, 10 of them with no step at all. 185 have a title that says synthesis. No step was judged right or wrong, and no reason for a missing step was looked for.
Older rows were run on older code, so a fault here may be rarer in a new run.

| Rank | Fault | Of 248 pathways | Of the 50 plant rows | Can we work on it |
|---|---|---|---|---|
| 1 | Holds at least one faded step | 217. In 150 at least as many faded as confirmed | 36, 23 | in part. The gene part is stopped (154) |
| 2 | The chain waits on a faded step | 153 | 15 | no, loose ends are stopped (152, 185) |
| 3 | A confirmed step with no place | 153. In 61 it is half or more of them | 20, 12 | no. 178, 210, 211 and 245 tried, no rule met its mark, no place is guessed |
| 4 | No confirmed step makes the molecule of the title | 95 of the 185 | 31 | the search for it is held. Saying it plainly is job 284 |
| 5 | No paper | 79 | 23 | no, held |
| 6 | Confirmed steps in two pieces or more | 64 | 7 | no, stopped (185) |
| 7 | No confirmed step at all | 36 | 13 | no, the thin rows are stopped |
| 8 | A confirmed step stands twice | 23, 32 steps | 0 | small now. 290, 291 and 300 did the bulk |

Only 10 of the 248 have none of faults 2, 3, 4, 6 and 8.

**Inside rank 1.** 664 faded steps, in 136 pathways, are paper steps that no database confirmed. For 420 of them, in 110 pathways, a main molecule has no ChEBI and no KEGG id, so no record could be matched.
390 such names. Some are no single molecule at all ("amino acids") and can never match. Others are plain molecules in a paper's spelling. How many are which is not known.

**Inside rank 4.** The page's first line on those 95: 34 have no confirmed step at all, 18 say that no confirmed step makes it, 20 say that no molecule has the name, and 23 say nothing of it.
The gap search looks up the ChEBI names of the title and the page does not. With those names 14 more titles find their molecule (tetradecanoate for tetradecanoic acid); in 5 of the 14 a confirmed step does make it, so it stands among the 95 only by its name.

### The three jobs

| Job | What | Pathways it touches |
|---|---|---|
| 284 | The page's first line and `summary.json` say whether a confirmed step makes the title molecule: yes, no, or cannot tell. The page gets the ChEBI names the gap search already holds | 95 at most, 23 of them silent today and 14 matched by name |
| 287 | The page says for each step what backs it: a database record, a paper, or inferred | every pathway with a step |
| 308 | Count first: molecules with no id whose name one general spelling rule would find in ChEBI, and how many faded paper steps a record would then confirm. Built only at 20 right steps in 10 pathways or more, with at most 1 wrong | 110 at most |

284 and 287 change what a reader is told and add no step. 308 is the only one of the three that can add confirmed steps.
Not taken up: 293 (13 steps in 6 replies), 302 (at most 23 pathways) and 303 (needs the BRENDA licence). They stay logged.

**308 is a NO, not built (counted 2026-12-30, labels AI-made, not reviewed).** Four spelling rules give 21 molecules an id and confirm 0 new right steps, against a mark of 20. Two steps they do confirm are repeats. 179 of the 390 names are no single molecule. So the missing ids inside rank 1 are not a spelling fault. ERRORS row A221.

**Change, 2026-12-30: target first (job 310) goes ahead of these.** The other session asked Angad: "Should I have the new session test it on 10 pathways before building anything big?" He answered: "Yeah just test it do whatever".
This releases one held part, the search for a database reaction that makes the title molecule, for that molecule only. The three other held parts stay held and the stopped jobs stay stopped.
It aims at rank 4, 95 of 185 synthesis pathways, where 284 only says it plainly. A count comes first: at least 8 of the 44 plant rows must have a gene-backed making reaction that no confirmed step holds, and 90% of these must be right.
To stay at three fixes, 287 waits. 284 and 308 were already started and go on.

**Later the same day: a safety filter stopped 310 during its count, and 311 (outline first) before any code.** Both stay stopped, and 312 and 313 fall with them. See `../2026-12-30/IDEAS.md` and `FILTER_STOPS.md`. 287 takes the free place.

**287 is merged (2026-12-30, `90e629d0`).** Under Details the page lists, for each drawn step, what backs it: a paper and a database record, a record alone, a Rhea match alone, a paper only, or nothing. A fresh Opus reviewer asked for two fixes first: 43 steps backed by a UniProt entry were called a Rhea match, and 66 refused model proposals were called "inferred or common sense". Both are fixed and checked. 791 unit tests pass on the merged tree. `t2pw_slim/` +33 -3, now 24,613 lines; `tests/` +21 -1. Page text only: no step gained or lost, SBML equal on 267 of 267. What it leaves out is ERRORS row A224. "Where two sources disagree" was not built, because no stored check says it clearly.
