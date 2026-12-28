# Verdict, job 276, commit 88253728 (base 1ea24d9d)

**REQUEST CHANGES.** One small fix: drop the clause "no confirmed step makes what the file calls X" (two lines in `slim/t2pw_slim/out/title.py`). The rest holds.
All labels here are AI-made (Opus reviewer), read against each `pathway.json` in `C:/t/slimfetch/j264/out/old`.

## M1: the 22 changed sentences. 19 true, 3 misleading (count as false). Mark is 0: failed
| Row | Title | New last clause, short | Confirmed steps in the file | Label |
|---|---|---|---|---|
| 03 | Allantoin | none makes allantoin by that name; one makes S-allantoin | R20 makes S-allantoin (Rhea 26301); the entry "allantoin" has only dashed makers | true, clumsy |
| p3_g_77 | Allantoin | same | R20 | true, clumsy |
| 13 | CMP-Kdo | by that name; one makes CMP-3-deoxy-beta-D-manno-octulosonate | R11 (Rhea 23448); synonym CMP-KDO is right | true |
| 23 | Aminolevulinic acid | makes 5-aminolevulinic acid | R1 | true |
| p3_g_50 | 5-Aminolevulinic acid | makes ALA | R2, R5 | true |
| 26 | Pantothenate and CoA, human | make Pantothenate and CoA | R9 pantetheine to pantothenate (Rhea 13445); R1 dephospho-CoA to CoA (KEGG R00130), CoA is on the product side | true, see note 1 |
| rn2_s_pantothenate | same | same | R9, R1 | true, see note 1 |
| j233-one_g_20 | Tryptophan | makes L-Trp | R66, R69 (R8 only turns IPyA back) | true |
| p3_g_20 | Tryptophan | makes L-Trp | R4, R68, R70 | true |
| p3_g_39 | Nicotinic acid | makes nicotinate | R1 from nicotinamide (Rhea 14545), R14 from trigonelline | true |
| p3_g_43 | Glutathione | makes GSH | R20, R66 (R5 is only GSSG reduction) | true |
| p3_g_44 | 2-Phenylethylamine | makes phenethylamine | R1 (Rhea 19717) | true |
| p3_g_58 | Spermine | makes Spm | R2, R17 | true |
| p3_g_62 | Pyridoxamine 5'-phosphate | makes PMP | R4 | true |
| sc_p_35 | Trehalose | makes alpha,alpha-Trehalose | R8 (Rhea 23420) | true |
| sc_s_spermidine | Spermidine and spermine | make spermidine and spermine | R16, R15 | true |
| j224_b_dev24_120 | Lipopolysaccharide | none makes what the file calls LPS | only R6, dashed; confirmed steps stop at forms of KDO2-lipid A | true |
| p3_g_16 | 4-Aminobutyric acid | none makes what the file calls 4-aminobutyrate (GABA) | R25 R31 R35 dashed; the second entry "GABA" has only R3 R16 R21, dashed | true |
| p3_g_24 | Glucitol | none makes what the file calls sorbitol | R1, R2 only use it, one way | true |
| 12 | Thyroid hormone | none makes what the file calls thyroid hormones | R3 makes T4, R4 and R5 make T3 | **misleading** |
| j233-one_fresh24_207 | Phospholipid | none makes what the file calls phospholipids | R15 PE, R16 PC, R22 and R23 PS | **misleading** |
| sc_s_catecholamine | Catecholamine | none makes what the file calls catecholamines | R10 dopamine, R4 and R11 norepinephrine, R5 epinephrine | **misleading** |

In the three, the same first-screen paragraph says that the route ends in T4, in a phosphatidylcholine, in epinephrine.
A student reads "the pathway does not make its product", which is false. The words "what the file calls" do not tell the reader that the entry is a class.
Note 1: humans do not make pantothenate anew. R9 recovers it from pantetheine, and the route itself starts from pantothenate. True, but thin.

## Findings
1. **Blocks. `out/title.py` lines 42-43: the class entry clause.** Failure case: the three rows above. `is_class` cannot help: it is False for all three entries in the files.
   Second failure, on files the coder did not name: 41 pool files hold SAM (S-adenosylmethionine) with the junk synonym "Acylcarnitine".
   The title "Acylcarnitine synthesis" (a real pool title, rows j223_p06 and j239-base_r23, whose own files hold no SAM) put on those files prints
   "no confirmed step makes what the file calls S-Adenosyl-L-methionine" on 24 of them. A wrong molecule, one step from a real run.
   Smallest fix, trial **A**: delete lines 42-43 and the test line that asks for them. Six rows keep today's sentence.
2. Note. After fix A the same bad synonym still names SAM in 2 of the 41 (files 02 and j221_w04, where a confirmed step makes SAM). No pool row shows it. A record's synonym can be wrong and nothing guards it: worth one ERRORS row.
3. Note. `out/describe.py` line 395: job 272's "see below" without "the full map" was removed and its test assertion deleted. It saves no line (the same line was edited), so the size limit did not call for it.
   Harmless today: 0 of 217 pages lack `<svg`, and `out/drawing.py` writes no page without one. RESULT.md says it was removed, not why.
4. Note. `llm/second_look.py`: the edit is safe but not needed. `inputs/target.py` line 16 already holds the same words as `STRIP`; `title.py` can import that and the file under `llm/` stays untouched. Now the regex stands in two places still.
5. Note. "A and B" with one of them made: the sentence names the made one and is silent about the other (tried on a literal). No pool row.
6. Note. A molecule that only stands on the input side of a both-ways step counts as made, as in the base (tried on a literal). No changed row rests on it: CoA in 26 is on the product side.

## Fix trials, scratch copies, all 217 rows
| | Changed rows | Other lines changed | M1 false or misleading | M2 |
|---|---|---|---|---|
| Branch as is | 22 | 0 | 3 | 11 of 12 |
| **A**: drop the clause, old sentence stays | 16 | 0 | 0 of 16 | 11 of 12 |
| B: drop the clause and the old one too ("Its steps are all joined.") | 22 | 0 | 0 of 22 | 11 of 12 |
A is the brief's own words ("where it is not found, the sentence stays as it is"). It leaves the old, loose sentence on the six rows, the three class rows among them.
B takes that away too, but also a useful warning on sorbitol, GABA and LPS. Product choice; A is enough to merge.

## My numbers against the marks
| Mark | Mine | Coder |
|---|---|---|
| M1 | 3 misleading of 22: no | not labelled, the 3 pointed out |
| M2 | 11 of 12 (farnesene not; list read from `j271/rank/pool.txt`) | same |
| M3 | t08 is pool row j224_a_dev24_120, same file by hash, same words | same |
| M4 | 22 rows, one line each, line 3 of `description.md`; page the same one line; 0 else | same |
| M5 | 0 changed bytes in pathway.json 217, SBML 217, pathway.svg 213, overview.svg 174, both sides | same |
| M6 | 732 passed, 0 surviving; describe.py 398, title.py 47 | same |

- `second_look.py`: no prompt, question or cache key changes. `target_ids` gives the same set on 217 of 217 rows, before and after.
- Stress: 197 pool titles on 217 pool files gave 156 title and molecule pairs. All are the right molecule or a form of it but for the SAM names.
- Odd inputs (empty title, only stop words, no compounds, empty synonym, two entries with one synonym): no crash, nothing wrong said.
- General: no name, id or list of molecules in the code. No `t2pw` import, no environment read, no mocks.
- A new file is right: describe.py is at 398 and describe_terms.py belongs to 275. With fix A it is 45 lines.
- Merge: `git merge-tree` is clean with b2044add and clean with a82e9b0f. All three together: no conflict in `slim/`. Two records under `docs/` (HANDOFF.md, NOW.md) clashed in my one-step trial; that comes from the single base I had to pick.
  On the merged code in a scratch copy the 22 last clauses are the same. Unit tests there: 737 passed, 1 failed (`test_lookups.py`), because my copy has no `data/` folder and that test reads PathBank files from it.
- Lines: `t2pw_slim/` +52 -2, `tests/` +50 -2.
- Steps gained or lost: none. Text only.

## What the report left out
That `target.py` already held the regex; why the no-map switch went; that a synonym in the files can be plainly wrong (SAM). It did name the three class rows and the fix.

## Not checked
The page in a browser. The records online: Rhea and KEGG ids were read from the files, not opened. Unit tests on trials A and B, and a full green run on the merged tree (the copy had no `data/`). No live run.

# Second round: b26df2d9 and b4b94bab
**APPROVE at b4b94bab.** This replaces the verdict above. Labels are AI-made.

1. **M1: passed, 0 false of 16.** Against the base, 16 rows change, each only in the glance line. My own run gives the 16 rows I labelled true above, with the same last clause.
   The three class rows and the LPS, GABA and sorbitol rows are back to the base text. M2 stays 11 of 12 names.
2. **b4b94bab: true and plain enough.** 28 rows change, only in those words: 21 say "its chosen unconfirmed route", 7 say "a chain of steps in this file picked by code".
   - All 21 have no confirmed step and no stored route, so code did choose. All 7 are stored as code-picked.
   - The old word was untrue: a longer way without a repeated step exists in 4 of the 21 (j223_p10 told 11, found 15) and 3 of the 7 (sc_p_17 told 9, found at least 26). Bounded search.
   - The run note is written after the only model call of `choose()`, and nothing reads its text. The question, the route prompt and `target_ids` are equal on 217 of 217 rows. No cached answer is touched.
   - `second_look.py` is byte for byte as on the base.
3. **Merge with slim/loop cf14824e: clean** (tree 0ac59720, scratch copy with `data/`). Unit tests 735 passed, 0 surviving; 732 passed at b4b94bab.
   The 16 rows are the same, and the whole glance line is the same in 16 of 16. In all, 43 rows differ from the loop, only by these sentences and words. describe.py 398 lines, title.py 46.

Earlier failure of `test_lookups.py` was my copy without `data/`: with it the test passes.

Notes, none blocks:
- "its chosen unconfirmed route" does not say who chose. "Its unconfirmed route" would be plainer. Optional.
- `vendor/diagram/render.py` line 2205 can still print "longest chain" on the map. Whether that is true was not checked.
- The docstrings in route.py (lines 3, 84) and describe.py (line 221) still say "longest chain".
- The wrong synonym "Acylcarnitine" on SAM still wants its ERRORS row.

Lines against 1ea24d9d: `t2pw_slim/` +51 -3, `tests/` +50 -0.
Not checked in this round: the pages in a browser, the picture and SBML bytes at the new commits (no code that writes them changed on the branch), any live run.
