> Read with `job73_review.md`. Corrected by the review: (1) "no database knows it" mostly means the lookup was never asked, because a
> side had no KEGG id (38 of 231 steps were asked; 3 of 73 in proposal 1). (2) Proposal 1 also touches RULES 1, 5 and 9. (3) Its 73 steps
> hold 10 right or gold ones, not 2. (4) 45 of the 271 steps match gold, so a paper-only step is an extra about 5 times in 6, not 19 in 20.
> (5) The 13 "gold step missed" labels are about 6 gold steps. Proposal 1 is replaced by the reviewer's path form: 30 steps, 30 extras, 0 found lost,
> 4 of the 30 right or gold. Nothing is built; it waits for the PO.

# Job 73: audit of solid steps that only a paper states (report only)

No code change, no commit, no live run, hold rows not opened. 79 rows: dev24 24, pb36 tuning 23, scored 32
(`ck69` runs of 5cdac216's line). "Paper only" = every evidence entry on the step is a paper quote.
CSV of the 138 labelled steps: `labelled.csv`. Scripts: `common.py`, `dump.py`, `signals.py`, `why.py`,
`more.py` (run with `bash q.sh <script>`; `labels.txt` and `soft.txt` are inputs). ERRORS.md has no row A54.

## 1. The source table reproduces, but misleads
`src.py` rerun through the wrapper gives the same numbers. It misleads four ways.

1. "paper" means ANY paper evidence (`cls`: paper wins over map, module, loop, Reactome). Split, leave-group-out:

| set | paper only: steps / extra / found | paper plus database: steps / extra / found |
|---|---|---|
| dev24 | 85 / 78 / 4 | 40 / 24 / 13 |
| pb36 tuning | 78 / 63 / 7 | 38 / 13 / 18 |
| scored 32 | 108 / 84 / 7 | 108 / 44 / 43 |

   So a paper-only step is an extra about 19 times in 20 by this measure (225 extra, 18 found), not 6 in 7.
2. Leave-one-out counts "found" only for gold steps no other source also matches, so copies hide found.
3. `score.py` `run_steps` counts summary steps (`summary_of` set) that SBML (`out/sbml.py:109`) and the drawing
   (`out/drawing.py:113`) leave out: 23 steps on 79 rows, 18 extras, and 2 "found" gold steps nobody can see.
4. "Extra" includes gold steps the scorer misses (label f2 below).

## 2. Labels
All 78 dev24 paper-only extras, plus a seed-73 sample of 60 of the 148 pb and scored ones.

| set | n | a wrong | b not a reaction | c other pathway | d vague/class | e right, not in PathBank | f1 copy or lumped | f2 gold step missed |
|---|---|---|---|---|---|---|---|---|
| dev24 | 78 | 9 | 2 | 17 | 13 | 11 | 14 | 12 |
| pb sample | 26 | 1 | 2 | 6 | 8 | 2 | 7 | 0 |
| scored sample | 34 | 6 | 2 | 5 | 3 | 3 | 14 | 1 |
| all | 138 | 16 | 6 | 28 | 24 | 16 | 35 | 13 |

Bad (a to d) 54%, copies 25%, right (e, f2) 21%. Plain wrong is only 12%.

Limits (labels): my own biology judgement, from the quote; paper text was opened only for a few
(s_omega3 r11, d117 r3, d121 r3/r4). No online reference was read. 25 rows are marked `borderline` in the CSV.
The e/f1 and c/e boundaries are the soft ones.

| label | examples (row step, evidence id): what it is |
|---|---|
| a | s_omega3 r11, PMID:32013225: desaturase the same paragraph says humans lack. d122 r2, PMID:26782308: foreign enzyme expressed in yeast. s_histamine r2, PMID:41900964: protein-bound residue written as the free compound |
| b | d122 r6, PMID:26782308: lab synthesis of an assay standard. s_ketone r14, PMID:41744825: histone modification. pb15 r1, PMID:42444403: extracellular purine signalling |
| c | d107 r14, PMID:43092943: nitrate reduction in arginine metabolism. d123 r5, PMID:28827025: phospholipid synthesis in ether lipid metabolism. pb16 r3, PMID:43115583: cystine reduction in arachidonate |
| d | d106 r18, PMID:36512915: NADP to NADPH, no substrate. d112 r1, PMID:33869213: methylation of "cellular substrates". pb17 r14, PMID:40944268: lipid class to lipid class |
| e | d110 r15, PMID:41979536: T4 to T3. d124 r11, PMID:41999890: NMN to NR. pb17 r5, PMID:40944268: enzyme side product |
| f1 | s_b6 r1, PMID:2192606: unexported summary step. d110 r9, PMID:41979536: coupling already drawn. pb4 r10, PMID:38944124: two drawn steps lumped |
| f2 | d105 r2, PMID:36990386: gold step, product has no id. s_shikimate r2, PMID:38170905: gold step, renamed substrate. d111 r3, PMID:25290914: gold lipase step per substrate |

## 3. Signals, all 271 paper-only solid steps of the 79 rows
Each signal dashes (makes `possible`) the steps it picks, then rescores. Columns after "found" count the
labelled steps hit (of 74 bad, 35 f1, 13 f2, 16 e).

| signal | steps | extra removed | found lost | bad | f1 | f2 | e |
|---|---|---|---|---|---|---|---|
| all paper only (upper bound) | 271 | 225 | 18 | 74 | 35 | 13 | 16 |
| no database knows it (no Rhea, no KEGG reaction on its compounds) | 231 | 197 | 12 | 66 | 29 | 12 | 13 |
| a main compound has no KEGG id or is a class | 177 | 152 | 6 | 52 | 20 | 11 | 8 |
| a main compound has no ChEBI and no KEGG id | 148 | 129 | 4 | 42 | 20 | 9 | 6 |
| no enzyme with a UniProt id | 171 | 147 | 9 | 49 | 24 | 5 | 7 |
| quote does not name input, output or enzyme | 97 | 85 | 6 | 29 | 10 | 8 | 2 |
| shares no main compound with a database step ("touches nothing") | 89 | 84 | 3 | 34 | 10 | 2 | 4 |
| database steps already join its input to its output (depth 4) | 40 | 26 | 1 | 5 | 9 | 0 | 0 |
| no cited paper names the pathway in its first 2500 characters | 36 | 34 | 2 | 20 | 2 | 5 | 2 |
| one main side is only cofactors | 34 | 26 | 5 | 13 | 5 | 0 | 4 |
| model labelled it neighbour | 28 | 25 | 3 | 12 | 1 | 0 | 0 |
| every cited paper is abstract only | 22 | 20 | 1 | 10 | 5 | 0 | 1 |
| summary step | 17 | 15 | 1 | 3 | 4 | 0 | 0 |
| second look, gap search or loop | 11 | 6 | 3 | 2 | 2 | 0 | 1 |
| unknown to databases AND no id | 144 | 126 | 4 | 41 | 19 | 9 | 6 |
| unknown AND quote flag | 83 | 76 | 2 | 25 | 9 | 7 | 2 |
| unknown AND touches nothing | 85 | 80 | 3 | 32 | 10 | 2 | 3 |
| same, only rows with 3+ database-backed steps | 73 | 69 | 2 | 29 | 10 | 0 | 2 |
| no id AND touches nothing | 61 | 59 | 2 | 19 | 8 | 2 | 1 |

Extraction path and abstract-only do not separate, and dashing all paper-only loses every right step: 72 of the 74 bad steps came from the first read, 10 from
abstracts only. Signals were chosen and measured on the same rows, and the 3+ guard after seeing results, so
expect less on new pathways. All 79 rows have at least one database-backed step; a row with none was not tested.

## 4. What the existing checks let through (74 bad, a to d)
- **Quote check**, `checks/evidence.py:47-69`: flags only, never changes status. 29 flagged steps stayed solid.
  45 passed, because line 61 onward asks only that some main input, output and enzyme name occur in the quote,
  not that the sentence states that conversion, direction or organism.
- **off_route**, `checks/off_route.py:70`: looks only at `scope == "neighbour"`; 62 of 74 were labelled core
  (`llm/prompts/extract.txt:17-20`: when unsure, core). The 12 neighbour ones stayed solid because they share a
  compound with the route (pb1 r4, d105 r6, d122 r5 r6, d123 r9, s_spermidine r10, s_thiamine r15), are a
  summary step (d123 r8), or have only side compounds, so cannot be judged (pb15 r1, d106 r18 r19,
  s_glutathione r13; `off_route.py:11`).
- **Quote organism**, `lookup/quote_org.py:95-101`: 70 of 74 were read as the target's (no other species named
  near the quote; `quote_judge.py:108`), so never confirmed. It asks about organism, not pathway. Foreign or
  engineered genes named with their host pass (d117 r3, d121 r3, d122 r2 to r4), as does s_omega3 r11.
- Of the 4 it did confirm, 3 are right organism, wrong pathway or class (d112 r2, pb4 r8, pb16 r75). d121 r12
  is a fault: a dehydrogenase step was confirmed by the transaminase R00258, because NH3 and cofactors are
  dropped before matching (`lookup/kegg_solid.py:53`, `lookup/quote_confirm.py:59-72`).
- **Second look**, `llm/second_look.py:143-157`: name co-occurrence in the quote; let d106 r68 (glutamate to
  NADP and NADPH) through. Gap search added pb16 r75 from a paper on another organism.
- **build/summary.py** left 26 steps that database steps already join: 17 need every main input and output on the
  chain (or the same place), 9 name an enzyme the chain lacks.
- Also seen: the abbreviation "2PE" merged 2-phenylethanol into 2-phenylethyl glucosinolate (d121 r4).

## 5. Proposals, ranked (each is a PO decision; none built)
1. **Dash a paper-only step that no database knows and that touches no database-backed step**, in rows with 3 or
   more database-backed steps. 73 steps, 69 extras removed, 2 found lost. Labelled: 29 bad, 10 copies, 2 right,
   0 gold. Without the guard: 80 extras, 3 lost, 5 right or gold. About 30 lines in `checks/off_route.py`, with
   the existing `quote_confirm._reactions`; it no longer depends on the model's neighbour label.
   Touches RULES 4 and 6 (a paper step stays in the data, but dashed and out of SBML) and the job 35 ruling that
   a paper about the target organism wins. Needs the PO.
2. **Treat a paper-only step that database steps already join as a summary or copy** (`build/summary.py`):
   40 steps, 26 extras removed, 1 found lost. Labelled: 5 bad, 9 copies, 0 right. Smallest risk, smallest gain.
   Note that 2 of the bad ones are wrong steps the paths happen to span. Touches RULES 4 (merge only true
   duplicates). As `summary_of` it would leave the score unchanged until the scorer skips summary steps
   (section 1.3), which changes what counts as found and so follows the S3/S5 rulings: PO.
3. **Wider: dash a paper-only step that no database knows and that has a main compound with no id.** 144 steps,
   126 extras, 4 lost, but 15 of 75 labelled hits are right or gold, about 1 in 5. Touches RULES 1 (a missing id
   is a note, never a reason to drop) and rules 4 and 6. I would not take this one before name resolution is
   better: the 13 gold misses are mostly names with no id.
