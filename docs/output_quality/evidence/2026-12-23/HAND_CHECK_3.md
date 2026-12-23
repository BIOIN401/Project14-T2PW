# Third hand check: 60 random solid steps (U1 to U60)

Outputs `on/out/r2`, code `C:/t/frz-e988` (e988a64c), 103 open rows. No hold folder or hold row opened. No model calls. No repo file changed.
No KEGG refusal. 0 surviving processes.

Sample: `hand3/sample.txt`, seed 20261223, drawn by `draw.py` and saved before any record was read. There are 1517 solid steps (1511 reactions, 6 transports).
95 were left out because they match a step of the first two checks (same row and same record or same molecules). The 60 came from the other 1422. All 60 are reactions.

## Counts

| | Right | Wrong | Unclear | Total |
|---|---|---|---|---|
| All | **51** | **8** | **1** | 60 |

- 85% right, 95% range 74% to 92%. The second check gave 36 of 50 (72%, range 58% to 83%). The ranges overlap, so the gain is likely but not proved.
- Of the 51 right steps, 2 are damaged (U18, U43) and 3 copy another solid step (U11, U19, U36).
- Judgement calls: U9, U10, U12, U58, U59 (does it belong), U51 (direction). If the five wrong ones were all called right, the count would be 56 of 60.

## Wrong, unclear, damaged and copied steps

| Step | Row and id | Verdict | Reason and record read |
|---|---|---|---|
| U6 | set32_s_carotenoid r36 | WRONG: organism | 3-Hydroxyechinenone to adonixanthin (R07570). Arabidopsis has no gene for the ketolase that starts this branch (EC 1.14.99.63: none in KEGG or UniProt). UniProt gives Q9SZZ8 and Q9LTG0 beta-carotene only |
| U9 | dev24_122 r20 | WRONG: organism | Linoleoyl-CoA hydrolysis in yeast (R08177). Yeast has no gene for EC 1.14.19.6, which makes the substrate. UniProt P41903 lists palmitoyl-CoA only |
| U10 | fresh24_208 r14 | WRONG: pathway | Progesterone to 11-deoxycorticosterone (R02213, module M00108, corticosteroids) under androgens and estrogens |
| U12 | set32_s_ketone r31 | WRONG: pathway | Succinate to succinyl-CoA (R00405). KEGG files it under the citrate cycle and propanoate, not ketone bodies |
| U28 | set32_s_heme r35 | WRONG: compound | R11329 makes coproporphyrin III. The step says coproporphyrinogen III. It is also the bacterial route (M00926) |
| U32 | fresh24_214 r14 | WRONG: direction | Ammonia to nitrite (R05712). UniProt P0ABK9 (nrfA) and module M00530 run nitrite to ammonia |
| U58 | pb36_17 r3 | WRONG: pathway | Myristic acid activation (RHEA:33619, P33121, real). The model marked it a neighbour, and only dashed steps use the product |
| U59 | dev24_116 r5 | WRONG: pathway | Allantoin hydrolysis (R02425, P77671, real). E. coli has no gene for urate oxidation (EC 1.7.3.3, 1.14.13.113), so adenosine breakdown never reaches it |
| U53 | pb36_12 r46 | UNCLEAR | KEGG R08572 with GLYCTK gives 2-phosphoglycerate. UniProt Q8IVS8 gives 3-phosphoglycerate |
| U18 | set32_s_ketone r4 | RIGHT, damaged | CoA and water missing. R01978, R-HSA-73918 |
| U43 | dev24_103 r2 | RIGHT, damaged | Drawn in the cytosol. R-HSA-70975 says mitochondrial matrix |
| U11, U19, U36 | set32_s_carotenoid r29, pb36_15 r23, pb36_17 r30 | RIGHT, copy | Copies of r78, r11 and r18 |

## Right steps, records read

| Steps | Records |
|---|---|
| U1 to U5 | R08754 (Q9CA67); R06963, RHEA:53124; R04904; R07263, RHEA:26562; R02687 |
| U7, U8 | R04549 (P43341); R11173, RHEA:30367 |
| U13 to U17 | R04826, RHEA:46752; R01214, RHEA:24813; R01248, RHEA:14105; R04725; R04435 (Q9NR45) |
| U20 to U27 | R04905; R05692; R-HSA-2408539; R00678, RHEA:24536; R03174; R02050, RHEA:18393; R00277, RHEA:15817; R01990 (Q9BSE5) |
| U29 to U31 | R08724 (Q9H2F3); R04967; R-HSA-2408559 |
| U33 to U35 | R02565, RHEA:15305; R00509, RHEA:24152; R01135, RHEA:15753 |
| U37 to U42 | R00135; R07210 (P80645); RHEA:14053 (Q6NQL4); R00685; R00311, RHEA:21764; R02100 |
| U44 to U52 | R01989, RHEA:75939; R01567; R08781 (P27680); R01881, RHEA:17157; R02125; R00238, RHEA:21036; R01057; R01836, RHEA:14929 (P37059); R01492 (Q96EY8) |
| U54 to U57, U60 | R04657, RHEA:20700; RHEA:48428 (O95870); R00111; R01565 (Q9UI17); R07600 |

- U39: could not read the PlantCyc record itself. It was judged on UniProt Q6NQL4 and Q9AV97.
- U20 and U40 rest on KEGG's reaction and human gene. UniProt P46597 and P20711 do not list these substrates.

## Causes

Paths are under `slim/t2pw_slim`. Counts are solid steps of the 103 rows.

| # | Cause | Sample | How many | Where |
|---|---|---|---|---|
| 1 | **A branch the organism cannot enter stays solid.** Each step passes on a gene for its EC, but the step before it has no gene | U6, U9, U59 | A scan flags 92 steps in 30 rows. By my reading of the list about 25 are wrong, in 6 or 7 rows: 8 in dev24_123 (yeast ether lipids), 7 in dev24_122, 5 in set32_s_carotenoid | `lookup/kegg.py` `_frame` |
| 2 | **A neighbour's step stays.** With no subject compound the scope rule judges nothing | U10, U12, U58 | 637 steps in 41 rows are not judged for this reason, most of them right. 163 steps in 52 rows rest on the search loop's database hit alone | `build/scope.py` `mark` |
| 3 | **A step runs against KEGG's own arrow** | U32 | 5 map steps in 3 rows, and 8 loop steps in 4 rows | `build/orient.py` `_verdict`, `orient` |
| 4 | **Coproporphyrin III joined to coproporphyrinogen III** | U28 | 2 steps in 1 row (ERRORS A113, open) | `lookup/compounds.py` |

Damage and copies:

- Missing side molecules that the step's one KEGG record lists: 15 steps in 12 rows (U18).
- Copies: about 25 pairs cite the same record in the same direction. 4 pairs, all in pb36_15, differ only by square brackets round a name (U19).
- Place: of 161 solid Reactome steps, only U43 is drawn in a compartment its record does not name.

## Proposed fixes

**1. Read the whole side when the main compounds give no direction (cause 3, map steps). Worth it.**

- Fault: thioredoxin and cytochrome c count as main compounds, so ADP or ammonia, the molecule KEGG draws, is ignored. The arrow then says nothing.
- Change: in `orient._verdict`, when the main compounds match no arrow, compare every molecule but water and H+ with KEGG's one-way arrows. Modules can still overrule, as today. 8 lines, `hand3/orient.diff`.
- Mends 5 solid steps: fresh24_214 r14 (U32), pb36_5 r77 and r78, pb36_6 r42 and r43 (ribonucleotide reductase drawn backwards, UniProt P23921). 2 dashed ones are also turned the right way.
- Harms 0 right steps. It also turns set32_s_heme r35, which is wrong either way.
- Arrows only. With modules it would also turn right kinase steps (pb36_6 r20, pb36_5 r38).

**2. Read "[name]" and "name" as one name (copies). Worth one line.**

- Change: `build/merge.py` `name_key` drops square brackets that enclose the whole name.
- Should remove 4 copies, all in pb36_15. Harms 0: only 4 such names exist in the 103 rows. Counted, not run.

**3. Orient the search loop's KEGG steps too (cause 3, loop steps). Borderline.**

- Fault: `orient` reads the map from the step's note, and a loop step's note names none. So it keeps KEGG's writing order.
- Change: take the maps from the reaction's own KEGG entry, and treat the written direction as weak.
- Mends 5: fresh24_208 r6 and r12, pb36_15 r14 and r16 (steroid reductases, UniProt P18405, P31213, P51857), fresh24_217 r11 (selenate reductase, on KEGG's arrow and name alone).
- Harms 2: fresh24_208 r11 and pb36_15 r13, which UniProt P37059 lists as written, with NAD+. dev24_121 r49 is wrong either way.

Fixes 1 and 2 together mend 9 of 1517 solid steps (0.6%). Nothing cheap is left for causes 1 and 2, which hold 6 of the 8 wrong steps here.

## Tried or measured, not proposed

- **Dash a branch behind a step with no gene (cause 1).** It would drop about 25 wrong steps and 50 or more right ones: vitamins from food, bile acids, valine and leucine breakdown.
- **Add the KEGG record's missing side molecules.** Mends 13 damaged steps, spoils 2: fresh24_201 r1 (NADP+ on the NAD+ alcohol dehydrogenase) and dev24_124 r6 (ammonia where yeast uses glutamine). A missing side molecule does not fail a step, so it is left out.
- **Dash a neighbour step that supplies nothing when there is no subject compound.** Touches 1 step (U58).

## Limits

- Fix 1 was run as a changed copy of `orient.py` on the 103 finished files, not as a full replay. No unit test was run.
- Fix 3 was counted by a script with the same rule, not run.
- The 92 steps of cause 1 were labelled from the list, without reading each record.
