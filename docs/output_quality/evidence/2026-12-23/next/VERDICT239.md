# Review of job 239: does the right paper close the gap?

**APPROVE WITH CONDITIONS.** The measurement is sound and every number was reproduced. The fixed marks give better 2, worse 1, same 7, net 1:
"at most 1, not the lever". Two conditions on how it is written down: the closing sentence must say "abstract only", and it must say that the
band rests on one row. Nothing is to be merged.

## 1. Are the pairs fair?
Yes, all 10 (pair.py, misc.py, frame.py).
- Commit 3d6d216a is 3 added lines in inputs/name_search.py, tests 0. `git diff 7256024c 3d6d216a` shows no other file. Both frozen trees are clean and on the named commits.
- On every row: same queries, same candidates, same database frame, search kept nothing on either side. Only the PMIDs differ.
- Databases answered alike. The one difference is ols4, asked by one side only on r10, r21 and r19 (the other side did not ask it; it did not fail).
- OpenAlex answered 429 on both sides of r26, r12, r02, r18. It cannot favour BASE.
- Row choice: the seed 239 order reproduces, and the ten names and PMIDs match job 237's right.json. given.json is older than the first run. ROWS.txt on disk is a later rewrite (21:07), with the same list.
- search.json of GIVEN still says "kept: []", because the PMIDs are swapped after it is written. Read pathway.json for the papers.
- tests/unit on 3d6d216a: 696 passed, 0 survivors.

## 2. Gap and pieces, recomputed
All 40 values equal table.txt. A stricter side-compound list gives the same pieces on every row.

| row | gap | pieces | solid | dashed | verdict by the brief's words |
|---|---|---|---|---|---|
| r09 Spermidine | no list | 2 to 1 | 3 to 7 | 2 to 3 | **better** |
| r26 Fatty acid biosynthesis | 1 to 1 | 1 to 1 | 42 to 42 | 17 to 18 | same |
| r12 Allantoin, anaerobic | 5 to 5 | 3 to 4 | 3 to 5 | 5 to 13 | **worse** (same gap, more pieces) |
| r10 Anhydro-MurNAc | 4 to 4 | 1 to 1 | 2 to 2 | 0 to 4 | same |
| r21 LPS III | 10 to 10 | 1 to 1 | 12 to 15 | 0 to 6 | same (all three extra steps are repeats) |
| r11 Phylloquinol | 3 to 3 | 1 to 1 | 11 to 12 | 0 to 1 | same |
| r02 Butyrate | 0 to 0 | 1 to 1 | 17 to 16 | 26 to 22 | same (see the lost step) |
| r23 Acylcarnitine | no list | 1 to 1 | 4 to 4 | 4 to 6 | same |
| r18 VLCFA beta oxidation | 2 to 2 | 5 to 5 | 10 to 10 | 2 to 2 | same (no step differs) |
| r19 Taurine | 1 to 0 | 3 to 3 | 8 to 15 | 24 to 42 | **better** |

How firm each decided row is:
- **r19, firm.** r18 (hypotaurine to taurine) is solid because the paper and KEGG R12959 both back it. In BASE the same record alone is dashed. It joins taurine to the cysteine line.
  The gap step itself (cysteinesulfinate to cysteate, R02434) is still dashed on both sides. The ruler counts the gap as closed because the hypotaurine route now bridges it. That is a real join, not a filled step.
- **r09, weak as proof of the paper.** The four new steps are database only. BASE already read PMID 32754173 (found by the KEGG frame), which states the same three routes to putrescine.
  The steps appear because the search loop asked GO:0006596 in GIVEN and GO:0008295 in BASE. Paper or chance: not separable with one run a side.
- **r12, worse only by the letter.** Nothing was lost. The extra piece is one right step (r12, allA) that stands alone, because the step before it is dashed.
  If r12 is read as "same", the net is 2 and the band is "not decided". The brief's words do not allow that reading, but the record must say the band hangs on it.

## 3. Steps lost (1) and gained (17)
The 17 pairs called the same record are the same step in all 17 cases. I read both equations and the record of each.
Names differ only: palmitate and hexadecanoic acid; (R)-lactate and D-lactic acid; lipid IVA and its KEGG long name; demethylphylloquinone and 2-phytyl-1,4-naphthoquinone; carnitine and L-carnitine; Cys and L-cysteine.
r23 holds the acetyl-CoA step twice on both sides.

| side | row, step | label | record read |
|---|---|---|---|
| LOST | r02 r41 acetoacetate + ATP + CoA to acetoacetyl-CoA | right | RHEA:16117, KEGG R01357 on map 00650, human AACS Q86V21 |
| gained | r09 r12 agmatine to N-carbamoylputrescine | right | RHEA:18037, AIH Q8GWW7 |
| gained | r09 r13 N-carbamoylputrescine to putrescine | right | RHEA:22284, CPA Q8VYF5 |
| gained | r09 r14 agmatine to putrescine + urea | right | RHEA:13929, ARGAH1 P46637 |
| gained | r09 r11 arginine to ornithine + urea | real, another pathway | RHEA:20569, P46637. The run's own record says no ornithine decarboxylase gene, so ornithine leads nowhere here |
| gained | r12 r12 ureidoglycolate to glyoxylate + urea | right, stands alone | RHEA:11304, allA P77731 |
| gained | r12 r1 allantoin to allantoate | repeat of r10 in the same file | RHEA:30819 (no stereo) beside RHEA:17029 |
| gained | r21 r12 second Kdo transfer | repeat of r9 | RHEA:28062 beside R05074 |
| gained | r21 r13 lauroyl transfer | repeat of r7 | RHEA:28442 beside R05146 |
| gained | r21 r14 myristoyl transfer | repeat of r8, and its record does not fit | RHEA:69396 is the first acyl transfer (EC 2.3.1.241), not this one |
| gained | r11 r14 phylloquinone + NADH to phylloquinol | right by record | KEGG R03816 on map 00130; FQR1 Q9LSQ5 has the EC, UniProt names no phylloquinone |
| gained | r19 r18 hypotaurine to taurine | right | KEGG R12959, FMO1 Q01740 (RHEA:69819) |
| gained | r19 r5 cysteine to H2S + pyruvate | real, another pathway | RHEA:24931, R00782 on map 00270 only |
| gained | r19 r7 cystine to thiocysteine | real, another pathway | R02408, map 00270 only |
| gained | r19 r10 cysteine to 3-mercaptopyruvate | real, another pathway | RHEA:17441, GOT1 P17174 |
| gained | r19 r15 sulfite to sulfate | real, another pathway, stands alone, wrong record | RHEA:14281 is EC 1.8.2.1 with cytochrome c. The human enzyme is SUOX, EC 1.8.3.1 |
| gained | r19 r48 cholate to choloyl-CoA | real, another pathway | RHEA:23532, SLC27A5 Q9Y2P5 |
| gained | r19 r50 choloyl-CoA to cholate | real, another pathway | RHEA:14541, BAAT Q14032 |

Totals: right 6, real but another pathway 7, repeat 4, wrong or unclear 0. Lost: right 1.
Two solid steps carry a record of a different reaction (r21 r14, r19 r15). That is old code, not this job.

The lost step r02 r41 is not shown to be lost for good. RHEA:16117 was in the loop's answers on both sides (call 4 in BASE, call 5 in GIVEN); the model wrote it down only in BASE.
The row's earlier live run (ck72/fresh24/206), with no paper, does not have it either. It comes and goes without the paper, so the row stays "same". Reading it as "worse" gives net 0, the same band.

## 5. How far the conclusion reaches
**Room.** Only rows with a gap or a break can improve. r02 and r23 had none. r26's gap is a naming artefact: that step is solid on both sides on the carrier protein (base r6, given r7). So 7 rows had room.

**Do the nine abstract-only rows hold the gap step?**

| row | gap or break | in the abstract? | what became of it |
|---|---|---|---|
| r09 | agmatine to putrescine | yes, both routes | taken twice, both dashed: r3 "every record says no gene", r5 marked possible at extraction with no rule note. The database steps filled the break |
| r12 | allantoate to oxalurate and on (5 steps) | in part: the enzyme of the first gap step and the ureidoglycolate dehydrogenase | r2 allantoate to ureidoglycolate, a lump of the first two gap steps, dashed: no database record and no Rhea match. The dehydrogenase was written with the wrong product (r3 glyoxylate), same rule |
| r26 | C4 dehydration | only as an enzyme activity | the step is already solid |
| r10, r21, r11, r18 | GlcNAc-6P to UDP-GlcNAc; the sugar core; geranylgeranyl to phytyl diphosphate; two carnitine steps | no | nothing to extract |
| r02, r23 | none | not applicable | |

I set every dashed step of the given papers to solid and ran the ruler again (sim.py). One gap moves: r12, 5 to 3, from r2 alone. No other row changes its gap. r19's pieces go 3 to 1.
So in 6 of the 7 abstract-only rows with a reference list, no dashing rule stood between the paper and the largest gap (r09 and r23 have no list, and are in one piece).

**The mark of 4 was out of reach.** The texts speak of the gap or break in 3 rows only (r09, r12, r19). "Right paper" in job 237 means two steps named, not the gap's steps.

**Dashed steps of the abstracts: 18.** No database record and no Rhea match 16, no gene 1, no rule note 1. By my reading 9 of the 18 say what the same file already has solid from a database
(r09 r3 r5, r26 r1, r12 r3, r10 r1 r2, r21 r1 r2 r5). r19: 12 dashed (no record 8, no rule note 3, other pathway 1). Total 30, as the report says.

**What the test is good for.** It is close to a best case for a search that finds exactly these papers with today's reader. It does not cover papers readable in full (one row, and it was better), nor rows with a kept paper.

## Where the report and I differ
1. "The fetcher found none" hides the reason. Four of the nine (r26, r12, r10, r11) have a full copy at PMC (PMC26163, PMC94204, PMC1112033, PMC4498204) that the publisher closes to programs. One of the two r21 papers is closed at the publisher too. A person could open them. r12 is among them, the one row whose abstract touches its gap.
2. It does not say that the band turns on r12, nor that the mark of 4 was out of reach with these texts.
3. The ERRORS row's cause, no database match as written, is half the story: 9 of the 18 are second copies of steps already solid.
4. r19's "gap closed" is a bridge, not the gap step.
5. Left out: in GIVEN r11 the paper's wrong dashed step r1 (methylation written before the reduction) stopped a KEGG frame step: "reaction R12255 of M00932 was not added: step r1 already makes its product" (lookup/kegg.py:275-278).
   At that point the paper's step is not yet checked against any record (kegg_look.py:170-176). The step came back through PlantCyc, without its KEGG record and gene name, so nothing was lost here. One case in 20 runs. Note, for a later job.

## 6. One sentence for NOW.md
"Job 239: ten older rows with no kept paper were handed the paper a curated record cites (nine readable only as an abstract); by the fixed marks 2 got better, 1 worse and 7 stayed the same,
so finding these papers does not by itself close the largest gap while only the abstract can be read; the one full text did join its pathway, and full texts are not tested."

## Not proven
- That the paper, and not a different model answer, caused r09's gain.
- That any full text would close r12, r10 or r11. Nobody read them.

## Not checked
- Noise: one run a side, no live rerun.
- More than the abstracts, and the introduction of 32754173. r19's full text was not read against its 19 steps.
- No KEGG request was made; KEGG records from the shared cache only. Rhea, UniProt and Europe PMC: about 50 small lookups. No model call. No safety filter stop.

## For the product owner
Whether to supply by hand the PDFs that are closed to programs. That is the only way seen here to test the full-text half on these rows.

Scripts: C:/t/slimfetch/j239rev (run.sh; pair.py, gold.py, show.py, sim.py, misc.py, frame.py, old.py, kegg.py, ag.py; rhea.txt). All through bounded_run.py, 0 survivors.
Lines on the branch: t2pw_slim +3 -0, tests 0. Never merge; delete with the worktree.
