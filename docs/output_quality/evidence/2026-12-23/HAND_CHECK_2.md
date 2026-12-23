# Second hand check: 50 random solid steps (T1 to T50)

Outputs `on/out/fin`, code `C:/t/frz-b780`. All 50 records were read (KEGG, Rhea, UniProt, Reactome, the paper quote in the run). No KEGG 403.
No model calls. No repo file changed. No hold row opened. Labels that are judgement: T12, T18, T32, T45, and the unclear T19 and T47.

## Counts

| Set | Right | Wrong | Unclear | Total |
|---|---|---|---|---|
| T1 to T40 (rest on a database) | 31 | 8 | 1 | 40 |
| T41 to T50 (papers alone) | 5 | 4 | 1 | 10 |
| **All** | **36** | **12** | **2** | **50** |

- 72% right, against 40 of 60 (67%) in the first check. With 50 steps the 95% range is about 58% to 83%, so this is not proof of a gain.
- Of the 36 right steps, 5 are damaged (T8, T27, T44, T46, T50) and 4 copy another solid step (T37, T44, T46, T50).

## Sample

| Step | Row and id | Verdict | Reason and record read |
|---|---|---|---|
| T1 | dev24_122 r10 | RIGHT | KEGG and Rhea agree |
| T2 | fresh24_205 r4 | WRONG: participants | "free ammonia" and ammonia are both inputs. The step itself is glutamine synthetase |
| T3 | pb36_5 r43 | RIGHT | KEGG, EC 3.6.1.9 |
| T4 | dev24_108 r5 | WRONG: enzyme, organism | Enzyme is "fish enzymes" in a human row. The human gene KEGG links is CMAS (hsa:55907) |
| T5, T6 | pb36_6 r22, r31 | RIGHT | KEGG records agree |
| T7 | set32_s_glutathione r21 | RIGHT | RHEA:28807 |
| T8 | pb36_5 r8 | RIGHT, damaged | Water missing. Superoxide stands beside H2O2 |
| T9 | dev24_107 r55 | RIGHT | KEGG record agrees |
| T10, T11 | pb36_17 r50, pb36_23 r2 | RIGHT | KEGG records agree |
| T12 | dev24_108 r12 | WRONG: pathway | Cytochrome b5 reduction. It only serves r33 and r36, dashed because human has no gene for EC 1.14.18.2 |
| T13 | set32_s_taurine r1 | RIGHT | On the human taurine map |
| T14 | set32_s_plastoquinol r10 | RIGHT | UniProt files the enzyme under EC 2.6.1.5 |
| T15 to T17 | pb36_17 r31, pb36_6 r20, dev24_118 r1 | RIGHT | KEGG; T17 also RHEA:14573 |
| T18 | fresh24_211 r1 | WRONG: pathway | ACSL3 and ACSL4 activate long, not very long, chains. Reactome files it under insulin secretion. It is the row's only solid step |
| T19 | fresh24_202 r24 | UNCLEAR | Real in human (Q3LIE5), but it frees choline phosphate, and it is on no KEGG map |
| T20 | pb36_7 r27 | RIGHT | Three of the ECs shown have no human gene |
| T21 | set32_s_sulfate r5 | RIGHT | KEGG record agrees |
| T22 | set32_s_carotenoid r10 | WRONG: compound | The all-trans forms are the bacterial route. Arabidopsis PDS (Q07356) makes the di-cis forms, already drawn as r42 to r46 |
| T23 to T26 | pb36_5 r88, pb36_17 r48, pb36_7 r48, set32_s_shikimate r6 | RIGHT | KEGG records agree |
| T27 | fresh24_202 r5 | RIGHT, damaged | ATP, phosphate and diphosphate missing |
| T28, T29 | dev24_106 r27, dev24_107 r51 | RIGHT | KEGG records agree |
| T30 | pb36_5 r109 | RIGHT | KEGG record. UniProt P47989 does not list adenine |
| T31 | pb36_4 r34 | RIGHT | KEGG record agrees |
| T32 | set32_s_caffeine r20 | WRONG: cofactor | The NADH version (R07959, EC 1.13.12.-, no human gene) was joined to the CYP1A2 step R07943 |
| T33, T34 | dev24_111 r20, set32_s_folate r20 | RIGHT | KEGG records agree |
| T35 | dev24_111 r17 | WRONG: participants | NAD+ and NADP+ are both used, NADH and NADPH both made |
| T36 | pb36_5 r61 | RIGHT | KEGG record agrees |
| T37 | pb36_17 r58 | RIGHT, copy | Copy of r77 (R-HSA-429786) |
| T38 | fresh24_207 r18 | RIGHT | KEGG record agrees |
| T39 | set32_s_heme r32 | WRONG: organism, substrate | Human MMAB (Q96EY8) works on cobalamin. No reviewed human entry for EC 2.5.1.17 |
| T40 | dev24_109 r7 | RIGHT | RHEA:19497 |
| T41 | fresh24_223 r4 | WRONG: organism, not a reaction | Mammalian ALCAT1 in yeast. Mature cardiolipin on both sides |
| T42 | set32_s_cysteine r77 | WRONG: not one reaction | Cysteine to glutathione, no enzyme |
| T43 | pb36_17 r4 | WRONG: enzyme | Serine palmitoyltransferase does the first part only. r20 and r32 are the real steps |
| T44 | fresh24_203 r37 | RIGHT, damaged, copy | Glutamate dehydrogenase shown as a second enzyme. r3 is the same step with another aspartate id |
| T45 | fresh24_203 r22 | WRONG: pathway | Putrescine oxidation. R01151 is on the arginine and proline map only |
| T46 | fresh24_223 r15 | RIGHT, damaged, copy | Diphosphate missing, no ids. r22 and r23 are the same step |
| T47 | fresh24_203 r25 | UNCLEAR | Real (P30038), but R00245 is on the proline map only |
| T48 | pb36_3 r2 | RIGHT | Pyruvate dehydrogenase |
| T49 | dev24_110 r20 | RIGHT | EC should be 1.11.1.8, the step says 1.11.1.14 |
| T50 | set32_s_aba r13 | RIGHT, damaged, copy | Glucose and water missing. Copy of r14 |

## Causes

Paths are under `slim/t2pw_slim`. Rows are out of the 103 open rows (1870 solid steps).

| # | Cause | Sample | Rows | Where |
|---|---|---|---|---|
| 1 | **The molecules of two database records are added into one step.** ATP and GTP versions, or NAD and NADP versions, count as the same step, and the join adds up the side molecules | T35, T32 | 13 steps in 11 rows | `build/merge.py` `Merger.add_step`, `build/rejoin.py` `_absorb`, `lookup/rhea.py` `apply` |
| 2 | **A gene for the EC number is taken as proof of this exact reaction** | T22, T39 | At most 23 rows, 39 steps. Many of those are right | `lookup/kegg.py` `_frame`, the own-map rule |
| 3 | **Another pathway's step stays.** The scope check cannot judge a step with no subject compound, or lets it in because a paper states it | T12, T18, T45 | Not countable by a scan. Steps of carriers only: 37 in 11 rows, nearly all right | `build/scope.py` |
| 4 | **Several reactions drawn as one paper step** | T42, T43 | With no enzyme named: 13 steps in 12 rows. With an enzyme or not: 39 steps in 23 rows, an upper bound | No check exists |
| 5 | **The quote names its organism in words** ("fish", "mammals"), and the check reads Latin names only | T4, T41 | Not countable by a scan | `lookup/quote_judge.py` |
| 6 | **One compound under two names in one step** | T2 | 3 steps in 2 rows: fresh24_205 r3 and r4, set32_s_heme r8 | `build/merge.py`, the paper side |

Damage on right steps, not wrong steps:

- 169 steps in 43 rows show an enzyme (EC) with neither a KEGG gene nor a reviewed UniProt entry in the organism.
  A filter is not safe: 147 of 375 labels without a KEGG gene do have a UniProt entry, and 34 steps got their Rhea record through such an EC.
- pb36_4 has 5 solid steps (r74 to r77, r79) with one compound named "Adenosine + Orthophosphate". One row only, from the search loop (`llm/agent.py` `_take`).
- set32_s_heme r27 and r35 join coproporphyrin III with coproporphyrinogen III. One row only.

## Proposal

**One cheap change is left: do not add the molecules of two rival database records together (cause 1).** After it, nothing cheap is left.

- Rule: when both steps rest on databases only, and each has a molecule the other lacks (water and H+ aside), keep the first step's molecules.
  Sources, enzymes and ECs still join. The same rule stops a Rhea record from adding its cofactors beside those of another record. Its H+ may still be added.
- It has no names, ids or word list beyond the existing `family` helper. Size: 21 lines added, 5 removed, all in `t2pw_slim/`. No test was written. Diff: `hand2/trial.diff`.
- Replay on all 103 open rows: 1870 solid steps before, 1870 after. No status changed. 11 solid steps in 9 rows changed, all for the better:
  dev24_111 r17 (T35), dev24_121 r50, fresh24_214 r10, pb36_1 r52, pb36_5 r31, pb36_6 r16 and r26, pb36_9 r4, pb36_13 r7 and r9, set32_s_pantothenate r1.
  Two dashed steps also improve (fresh24_201, pb36_30).
- The gain is small: 11 of 1870 solid steps (0.6%), and 1 of the 12 wrong steps here.
- Not fixed by it: T32 (set32_s_caffeine r20) and set32_s_catecholamine r7. The second record's enzyme also stays: pb36_1 r52 still lists ADPGK, the ADP enzyme.
- Two warnings. My first version blocked the whole Rhea record and dropped an H+ from right steps in many rows, so H+ must pass. Water must not pass, or pb36_9 r4 keeps a spare water.
- How it was run: the first version ran on all 103 rows. The final version ran on the 23 rows that changed. The two differ only in letting H+ through. Unit tests on the final version: 516 passed. 0 surviving processes.
- An earlier trial of mine ran without the repo's `data/` folder. Its results were thrown away and are not used here.

## What was tried and is not proposed

- **Dash a paper step with no enzyme when no single KEGG reaction joins its main compounds.** It takes 13 steps in 12 rows, all lumps.
  On 620 older runs it also dashed 4 to 5 right single steps (cystine to cysteine is one). So it does lose right steps.
  Many of the lumps are true net conversions, which is the open product owner question from the first check.
- **Ask for a reviewed UniProt entry for the EC (cause 2).** It catches T22 and T39 and also drops many right steps, such as squalene synthase and thiamine pyrophosphokinase.
- **Causes 3 and 5** need the live model or a word list. I have no code-only test for them.

## Not checked

- BACKED and COVERED scores of the trial.
- The live gap stage: some rows ask the model a new question after the change, and a replay cannot answer it. The change adds such a question in pb36_5 and pb36_6.
- Places, beyond a look. Causes 3 and 5 over all rows. 261 of the paper-only steps have a main compound with no KEGG id, so the lump scan could not judge them.
