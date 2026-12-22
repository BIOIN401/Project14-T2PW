# Job 72: KEGG modules and maps a pathway should read

Base 5cdac216. Branch `slim/fetch-j72`, head b5623a64. Not merged, not pushed. No pipeline run. Hold rows not loaded.
Baselines: `ck69` and `dev/ck69`, with `j71b` where a row has one. 79 rows = 24 dev, 23 pb36 tuning, 32 scored.

## Built: rule a, gated, with the review's four repairs (`j72rev/VERDICT.md`)
The frame also reads the other modules of the pathway's name that the organism has whole.
1. 1484c2f2: alternatives that differ only in currency keep one whole equation: the first with an organism gene by EC, else the first.
2. 50b2de8e: for a further module only a stated step counts as the near-duplicate, so the joining step is kept (R04293).
3. d0a0529d: not whole when a REACTION line cannot be read, when there is no step, or when no step lists an ortholog.
4. c350e30f, 8c059919: a shared-only transfer with the acceptor dropped stays possible: every alternative loses a non-currency
   molecule on both sides AND one side of what is kept is all currency (SAM -> SAH). Without the second test homocysteine ->
   methionine (its alternatives differ in the donor) went dashed and pb11 lost 2 gold steps.
8c059919 committed one test file empty by my script error; b5623a64 restores it.
`t2pw_slim/` +89 -20 against base (kegg.py 387 lines), `tests/` +67. `tests/unit` 369 passed, 0 surviving processes.

## Measured on the final code (solid and dashed apart)
| measure | found | extra | dashed found / extra |
| replay on saved runs, committed code | +6 | 0 | 0 / 0 (dev124 +5, pb7 +1) |
| frame on an empty pathway, 79 rows | +13 | -1 | -4 / -1 (12 rows change) |
Cofactor check (`cof.py`): solid KEGG steps whose main compounds match a cited reaction and lack a cofactor it has.
| output | base | 869ce7a9 | repaired | rows that rise |
| empty frame | 11 | 18 | 0 | none (8 rows fall) |
| saved replay, database-written steps | 6 | - | 6 | none |
| saved replay, any step citing KEGG | 13 | - | 14 | dev124 |
The dev124 rise is a paper step (NaMN -> NaAD) that gained a KEGG citation from M00912; its sides are unchanged and it
lacked ATP before.
Before the repairs, measured alone: b own map per subject +5 found, +21 extra, +51 dashed extra (replay, 2 rows);
c linked maps, joins made solid +5 found, +48 extra; a without the gate +5 found, +5 extra.

## Every added or changed solid step, read by hand (empty frame against base)
| row | steps | label |
| dev124 | 6 new, tryptophan to quinolinate (R04293 last) | right, in PathBank |
| pb4 | G6PD and 6PGD regain NADP+; R08575 and R01056 turned | right |
| pb4 | R01529 now Xu5P -> Ru5P | real and reversible, but against PathBank's direction: 1 gold step lost |
| pb7 | R01364 turned, solid | right, in PathBank |
| pb7 | R00734 new: tyrosine -> 4-hydroxyphenylpyruvate | right step, drawn without 2-oxoglutarate and glutamate |
| pb11 | R00177 turned; R00192, R01290 new; R00367 now possible | right |
| pb18 | 14 reductions turned, with NADPH; 6 condensations reordered | right; PathBank writes free acids |
| pb1, pb2, pb10 | NAD+/NADH back on GAPDH (both ways) and aminoadipate semialdehyde dehydrogenase | right |
| pb6, caffeine | NADPH back on 2 pyrimidine reductions and caffeine demethylation | right |
| pb13, pb14 | NADH back on 3 reductions (R01451, R04819 line, R04825 line) | real KEGG reactions; see open |
Wrong steps added: 0. Gold steps lost: 1 (pb4, R01529 direction; found on pb4 is still +2). Saved replay loses none.
Open: (1) where the organism has a gene for both, the first listed cofactor is taken; on pb13 and pb14 I believe the cell
mostly uses NADPH (not looked up). (2) R00734 lacks its acceptor: its other alternative (R00729, oxidase) loses no acceptor
that the rule counts. (3) The off-route ortholog test the reviewer tried is not built; M00129 and M00866 are rejected by the
two tests above (unit tests), not by it.

## Why b and c were dropped
- b: only 2 rows have a subject with an own map. dev107 (map00220) solid +4 found +5 extra, one doubtful (R00669), plus
  bacterial LysW steps dashed. s32omega3 solid +1 found +16 extra, most wrong: plant jasmonate beta-oxidation in human.
- c: 5 found for 48 extra solid (ribokinase, cysteine desulfhydrase and the like on many rows). It adds no new step.

## Step 1: absent steps (not found even with dashed steps solid), `facts.json`
| set | absent | no KEGG reaction | no organism gene | on what we read | on KEGG, not read |
| dev | 169 | 70 | 10 | 12 | 77 |
| pb | 156 | 78 | 12 | 26 | 40 |
| s32 | 51 | 12 | 13 | 9 | 17 |
Of the 134 "not read": on an unread module of the pathway's own name 3 (all dev124), on some map 119, no map or module 12.
The rest sit on maps of other names (dev101/104 fatty acid degradation, dev113/118 glycolysis and pyruvate, pb15
steroids, pb21 map00541). No rule tried picks those maps without adding far more than it finds.
"No KEGG reaction" is by name match of both compounds, so it includes class compounds and protein carriers.

## The 10 "there under a name the scorer misses" (rows 110, 111, 123, 124)
Job 71 did not save its list. This is my reading of the four runs (`names.py`, `dump.py`); I find 11, one more than 10.
| row, gold | gold name | our name | fault |
| 110, 1 | [thyroglobulin]-3,5,3'-triiodo-L-thyronine (aminoacrylate) | [thyroglobulin]-3,3',5-triiodo-L-thyronine (dehydroalanine) | scorer: locant order |
| 111, 3 | TG(16:0/16:0/16:0) -> DG(16:0/16:0) | triacylglycerol -> 1,2-diacyl-sn-glycerol | scorer: species vs class |
| 111, 4 | DG(16:0/16:0) -> MG(0:0/16:0/0:0) | 1,2-diacyl-sn-glycerol -> 1-acylglycerol | scorer: species vs class (position differs) |
| 111, 5 | MG(0:0/16:0/0:0) -> glycerol | 1-acylglycerol -> glycerol | scorer: species vs class |
| 111, 9 and 12 | PA(16:0/16:0) -> DG(16:0/16:0) | phosphatidic acid -> diacylglycerol | scorer: species vs class |
| 111, 10 | DG -> TG(16:0/16:0/16:0) | diacylglycerol -> triacylglycerol | scorer: species vs class |
| 111, 14 | DG(16:0/16:0) -> PA(16:0/16:0) | 1,2-diacyl-sn-glycerol -> phosphatidic acid | scorer: species vs class |
| 123, 2 | Lyso-PAF C-16 -> 1-O-palmityl-2-palmitoyl-GPC | 1-organyl-2-lyso-GPC -> 1-radyl-2-acyl-GPC | scorer: species vs class |
| 123, 3 | 1-O-hexadecyl-2-palmitoyl-sn-glycerol -> that GPC | 1-alkyl-2-acylglycerol -> 1-radyl-2-acyl-GPC | scorer: species vs class |
| 123, 4 | the same -> ...-GPE | 1-alkyl-2-acylglycerol -> 1-alkyl-2-acyl-GPE | scorer: species vs class |
| 124, 3 | NaAD + glutamine -> NAD + glutamate | nicotinic acid adenine dinucleotide -> NAD+ | OURS: no ATP, no glutamine or glutamate on the step |
Ten are scorer cases (9 species against class, 1 locant order). 124-3 is ours, not the scorer's: the step NaAD -> NAD+ has no
ATP and no nitrogen donor, so it has no glutamate to match. Under the PO ruling on S3/S5, nothing built.

## Downstream, not replayed
- Between check: not reached on these rows (the name frame ran). Unchanged.
- Orient: turns map steps only by KGML; module steps keep the module's direction. The new steps carry a module note.
- Search loop, gap search, second look: see more steps already present on the 5 rows.
- Paper search: the database scout runs the same frame, so EC names of the new steps can change the queries on
  dev124, pb4, pb7, pb11, pb18. On an empty frame the name list did not change, but `_ec_names` was not run.
- Open papers still read run["kegg"], which stays the first module.

## Live rows to run (frozen b5623a64)
dev24: 124. pb36: 1, 2, 4, 6, 7, 10, 11, 13, 14, 18. Scored: s_caffeine. Controls that must not move: pb32 and s_urea.

## Scripts (C:/t/slimfetch/j72/), `bash run.sh <label> <script> [args]`, `bash unit.sh`
common.py, measure.py (facts.json), analyze.py, tally.py, fits.py, proto.py (a, a g, b), proto_c.py, show.py,
frame_empty.py with run_base.sh, cmp.py, replay.py, cof.py, lost.py, all.sh (all six), names.py, dump.py, fix*.py. KEGG throttled 1.1 s,
one fetching script at a time.

## ERRORS.md row A53 (text only, not committed)
| A53 | a module or map holds absent steps and the frame does not read it | dev24, pb36 tuning, set32: 376 absent steps, 134 on a KEGG reaction with a gene that we did not read | `_frame` reads the first module that fits and one map (kegg.py) | job 72: also read the other modules of the name that the organism has whole, keep whole cofactor equations (empty frame +13 found, -1 extra; saved replay +6); own map per subject rejected (+5 found, +21 extra); linked maps rejected (+5, +48) | part |
