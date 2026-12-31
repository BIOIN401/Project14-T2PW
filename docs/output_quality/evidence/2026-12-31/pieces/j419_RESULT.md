# Job 419 RESULT: would a name lookup give paper-only steps a record. Answer: NO
Count only. No tree changed, no commit, no model call. Rests on 2 runs (gemma@o1, gemma@o2, code 123287ad, frozen tree C:/t/frz-e3dc), the 29 rows of job 417. Every figure is given per run (o1 | o2).
Network: ChEBI (OLS4), Rhea, UniProt and KEGG only through the package fetcher (`lookup/net.fetcher`, KEGG gated by `lookup/limit.py`), one process, one request at a time. No refusal (403) or FetchError in parts 2 to 4.
Scripts in this folder, run with run1.sh j419 C:/t/frz-e3dc: p1.py (p1.out, p1.json), p2.py (p2.out, p2.json), p2sum.py (p2sum.out), p3.py (p3.out, p3.json), p4.py (p4.out), p5.py (p5.out).
Base reproduced: 111 | 98 paper-only steps (group A of job 417 cls.json); 85 | 74 have a main compound with neither a ChEBI nor a KEGG id (as job 417). Those steps hold 89 | 83 such compounds (one per row and compound id), 114 distinct names over both runs.

## Part 1. Did the run already try, and what came back (o1 | o2, compounds)
The run asks every compound: `compounds.fill_compounds` calls `_chebi` (OLS4 exact label or synonym, the name, its synonyms, the long form of "long (SHORT)"), then `_pubchem` (only if no ChEBI), then `_chebi` again with `sources.respelled` (Greek letters as words, subscripts, PDF dashes). KEGG ids come only from ChEBI cross references (compounds.py header); the run never asks KEGG find/compound for a compound by name (kegg.py does it for the pathway target only).
| group | o1 | o2 |
|---|---|---|
| tried, nothing found (ChEBI exact, PubChem, ChEBI respelled: no hit, no note) | 73 | 70 |
| refused: short name matched ChEBI only through an alias (`compounds._chebi`, `guarded()`) | 5 | 3 |
| refused: several exact ChEBI entries, none safe (`chebi_pick.pick` and `fallback`) | 1 | 1 |
| refused: PubChem gave several rows, or an id of a stranger, or a PubChem id with no ChEBI (`compounds._pubchem`) | 8 | 9 |
| not tried: ChEBI or PubChem could not be reached (a `*_lookup` unknown check on the compound) | 2 (12,13-epoxylinolenic acid, monogalactosyldiacylglycerol) | 0 |
| not tried for another reason (no paper evidence, added later) | 0 | 0 |
| total | 89 | 83 |
Reading: 82% | 84% were asked and ChEBI/PubChem have nothing under the name. The 109 distinct names that rescue also found nothing for (list in none.txt) are mostly not molecules a database lists: class names ("benzoxazinoids", "free fatty acids", "membrane lipids"), enzyme-product placeholders ("COR product", "salutaridine reductase product"), polymer parts ("glucan chain", "growing glycogen chain"), clusters ("[Fe4S4]", "FeMo-co"), abbreviations ("THCA", "TMH"), and long conjugates of the paper ("p-coumaroyl shikimate", "sinapyl ferulate", "mycarosyl-erythronolide B"). Some are real compounds a database should know ("1-hydroxymethylbilane", "3-phosphoadenosine-5-phosphosulfate", "uroporphyrinogen (urogen) III", "trimethylhistidine"); the lookup did not find them under the forms tried.

## Part 2. Rescue lookup (name, normal forms, stereo dropped)
Method (p2.py): ChEBI `sources.chebi_by_name` (a guarded short name needs the exact label, as in the run) and KEGG `find/compound` (a hit only when one of KEGG's names equals the written name). Stages, the first with a hit decides: exact (as written); normal (`sources.respelled`, charge dropped, spacing, "-ic acid" against "-ate"); stereo dropped (leading (S)-, (13S)-, cis-, trans-, D-, L- and the like, tried only after the others, marked as such). Found = exactly one distinct ChEBI id (or, with no ChEBI hit, one KEGG id). Several = ambiguous, not counted.
| per compound (o1 \| o2) | o1 | o2 |
|---|---|---|
| found, exact name | 1 | 1 |
| found, normal form | 0 | 1 |
| found, stereo dropped | 1 | 1 |
| several (ambiguous) | 2 | 1 |
| none | 85 | 79 |
Per distinct name (114): found 3 (coniferyl ferulate: KEGG C17855, exact; N-alpha-acetyl-L-2,4-diaminobutyric acid: KEGG C19929, normal form; L-mycarose: ChEBI 31010 as "mycarose", stereo dropped), several 2 (phosphatidylcholine: 3 ChEBI ids; R-homocitrate: 3 ChEBI ids), none 109. The only new routes are the KEGG name search the run never makes (2 of the 3 finds) and the dropped stereo mark.
Check that the lookup works: the three finds and the two "several" came from live answers of both databases; 109 empty answers are ChEBI exact-name and KEGG exact-name misses, not failures (no error was raised).

## Part 3. Steps whose compounds all have ids: a record with the same two sides?
Steps whose no-id main compounds are all found: o1 1 step, o2 2 steps (p3.out). Rhea by the package's own `rhea.queries` and `rhea.orient` (with the compound id set in memory, families from ChEBI records), KEGG by the shared reaction of the main compounds' KEGG ids (`link/reaction/cpd:`).
| step | run | try | Rhea | KEGG reaction |
|---|---|---|---|---|
| 502 r6 coniferyl alcohol + feruloyl-CoA -> coniferyl ferulate | o1, o2 | exact (KEGG C17855) | none (no ChEBI id on the product, so no pair query and no fit) | none (the three compounds share no reaction) |
| 516 r6 ectoine -> N-alpha-acetyl-L-2,4-diaminobutyric acid (ectoine hydrolase) | o2 only | normal form (KEGG C19929) | none (the product has no ChEBI id, `_fit` needs a main compound with an id on both sides) | R09800, EC 3.5.4.44 |
Steps that gain a record: **0 | 1**. By try: exact 0 | 0, normal form 0 | 1, stereo dropped 0 | 0. The one step is 516 r6 (o2), KEGG R09800.
**Mark: NO.** 0 and 1 are far below 10 steps per run. The assumption is wrong: the missing id is not why most paper-only steps lack a record. In job 417, 85 | 74 steps had a no-id main compound; 3 names (4 compounds a run) can be rescued, 1 step in all.

## Part 4. Species gene check on the steps that gained a record
Only 516 r6 (o2), through the package's `kegg.genes` (EC from the record 3.5.4.44, KEGG genes by EC, then reviewed UniProt) and the KO route (p4.out): organism Halomonas elongata, code hel. Genes by EC: HELO_3665. KO K15783: gene hel:HELO_3665. So it passes the gene check: 1 of 1 (o2), 0 of 0 (o1).
Label from the record read (p5.out, pathway 516 "Ectoine biosynthesis"): r6 runs ectoine -> N-alpha-acetyl-DABA by ectoine hydrolase, which is KEGG's degradation of ectoine, not the synthesis; the pathway's own r4 makes ectoine from the acetyl-DABA isomer. Real step, other pathway (ectoine catabolism): it would be a solid step of the wrong pathway, so it would not be a gain. Build candidate (at least 10 exact or normal-form steps per run): not met, and the single step is not right for this pathway.
Not reported separately: stereo-dropped steps that would be solid (none gained a record).

## Beyond the brief
- The two largest routes the run itself does not use: KEGG compound name search (found 2 of 3) and ChEBI search on the stereo-dropped name. Both together add 4 compounds a run and no right step. Not worth a build.
- Group A's real cause stays what job 417 said: the paper names a step no database lists in any species ("Rhea asked, no record fits" 72 | 71, "Rhea not asked" 38 | 26). The id of the main compound is not the barrier: 109 of 114 names are not in ChEBI or KEGG under any form tried.

## Not checked
- Synonym lists of the compounds were not tried in the rescue (the run tried them in ChEBI; they were written by the run, the brief says by name).
- PubChem was not asked again in the rescue (not a package route to a Rhea record, which needs ChEBI).
- Normal forms are the ones listed; word-order variants, Greek-letter symbols instead of words, and hyphen against space were not tried.
- No paper read for 516 r6 beyond the saved description; the direction is read from the KEGG record (R09800, ectoine hydrolase) and the saved step.
- Rhea pair-only fits would go to the package's model check; none was met, so no model call was needed.
- Weekly usage: 83% at start, no reading taken since.
