# Job 230: solid steps that never touch the main route

LABELS ARE AI-MADE (one labeller, this session), not human and not reviewed. No code change, no commit, no model call, no KEGG request.

## Answer

**It is a real fault, and no tested general test on the file tells the two kinds apart. Build nothing.**

- Corrected count: 288 of 2,419 solid steps (11.9%) on 194 rows are loose, not 355 (14.7%). Rows half or more loose: 20, not 24.
- Of 60 drawn (seed 230, at most 3 a row): own 25, branch 5, other 23, repeat 1, wrong 5, unclear 1. Other plus wrong is 28; the bar for "a fault" was 15.
- So about half are real steps of the pathway or neighbours that join it (30), and about half are not (29).
- Best test on the design half (T1) marks 3. On the held half it marks 7: 3 other or wrong (43%), 4 own. The pass mark was 90% or more, at most 1 own, at least 6.
- The judging gap does not explain it: of the 150 loose steps "not judged: no compound of the pathway is its subject", 126 carry a record of this pathway that `scope._curated` accepts, so judging them would keep them solid. In the sample not-judged steps were right more often (own or branch 15 of 24) than judged ones (15 of 36).

## 1. The count, checked (count.py, flags.py)

| Rule for what joins two steps | Loose | Rows half or more | Rows with any |
|---|---|---|---|
| As loose.py (side flag or hub never joins) | 355 | 24 | 74 |
| Same molecule under two ids or names merged, alone | 354 | 24 | 73 |
| Other hubs join, alone | 287 | 20 | 67 |
| Currency list never joins, alone | 357 | 24 | 74 |
| **Corrected: currency never joins, subject always joins, hubs join, ids merged** | **288** | **20** | **66** |
| Corrected plus synonym match, or plus side-flagged non-currency joins | 288 | 20 | 66 |

- The whole drop is the hub rule (counted by use: n >= max(6, 40% of solid)). Two names or ids explain 1 step.
- Against loose.py: 69 steps stop being loose, 2 become loose.
- Not judged (722 exact "why", 743 with those that add the model's words): 150 loose (20.2%). Judged: 138 of 1,676 (8.2%). Not-judged steps are 52% of the loose ones and 31% of all.
- A class and its member are not merged here (job 181's reader rule). At least one drawn step is loose only for that (fresh24_223:r25).

## 2. What the file already says, by label (tests.py)

Columns: own / branch / other / repeat / wrong / unclear.

| Fact | Value | n | o | b | ot | r | w | u |
|---|---|---|---|---|---|---|---|---|
| scope | core | 60 | 25 | 5 | 23 | 1 | 5 | 1 |
| why | not judged | 24 | 13 | 2 | 8 | 0 | 1 | 0 |
| why | pathway record | 17 | 8 | 0 | 4 | 0 | 4 | 1 |
| why | paper | 16 | 3 | 3 | 9 | 1 | 0 | 0 |
| why | shared compound or subject | 3 | 1 | 0 | 2 | 0 | 0 | 0 |
| source | paper (with Rhea or KEGG reaction) only | 15 | 3 | 1 | 10 | 1 | 0 | 0 |
| source | own KEGG map only | 13 | 6 | 0 | 3 | 0 | 3 | 1 |
| source | search loop only | 9 | 3 | 2 | 4 | 0 | 0 | 0 |
| source | own map and loop | 5 | 1 | 0 | 4 | 0 | 0 | 0 |
| source | Reactome or AraCyc | 5 | 5 | 0 | 0 | 0 | 0 | 0 |
| source | KEGG module (alone or with map, loop) | 7 | 6 | 0 | 0 | 0 | 1 | 0 |
| source | paper and loop | 4 | 1 | 1 | 2 | 0 | 0 | 0 |
| source | map with paper | 2 | 0 | 1 | 0 | 0 | 1 | 0 |
| chosen | KEGG map or module, by name | 27 | 13 | 1 | 7 | 0 | 5 | 1 |
| chosen | Reactome or AraCyc, by title | 5 | 5 | 0 | 0 | 0 | 0 | 0 |
| chosen | no map or module | 28 | 7 | 4 | 16 | 1 | 0 | 0 |
| piece size | 1 | 30 | 12 | 2 | 13 | 0 | 3 | 0 |
| piece size | 2 to 5 | 17 | 6 | 2 | 5 | 1 | 2 | 1 |
| piece size | 6 or more | 13 | 7 | 1 | 5 | 0 | 0 | 0 |

No drawn step came from a map or module chosen by molecules.

## 3. The tests

Split by row, 30 and 30, written to split.json before any record was read. Four tests written before any per-test count.

| Test (design half) | Marks | Other, wrong, repeat | Own |
|---|---|---|---|
| T1 only the own KEGG map, piece of 1 | 3 | 2 (67%) | 1 |
| T2 not judged, piece of 1 | 9 | 5 (56%) | 3 |
| T3 no pathway record (module, own map, Reactome, AraCyc) | 15 | 6 (40%) | 5 |
| T4 no module or Reactome/AraCyc record, piece of 1 or 2 | 16 | 9 (56%) | 3 |

None passed on the design half. T1 was taken as closest (highest share, the only one within 1 own) and read once on the held half: marks 7, other 2, wrong 1, own 4. Fails on all of share and own.

Seen after the fact, not a tested rule: steps with only a paper source were other or repeat in 11 of 15, with 3 own. It does not reach the mark either.

## Weaknesses of this measure

- One labeller for both halves, and the records shown for labelling include scope, why and source. The held half is not blind.
- At most 3 a row, so small rows weigh more than their share of the 288. The 60 shares are not reweighted.
- Some labels lean on biology knowledge beyond the record named (what an organism lacks). "Not in the reference list" was checked on Reactome event names, some of them filtered by key words.

## Not checked

- WikiPathways was not fetched. Plant Reactome answered HTTP 500 on all 7 searches, so plant, yeast and bacterial rows rest on UniProt lines, KEGG notes in the file and one review each, read as matched sentences only.
- No review found for g_51, g_87; the sulfur review search did not finish; some found reviews were weak (selenium, plant purine).
- KEGG cache entries were not opened separately: "as noted in the file" means the KEGG text the file carries.
- Hold rows and job 226 rows were not opened. One early grep over `evidence/2026-12-2[3-6]/*.md` for "loose" included NEW30.md; it returned no line from it. The new30 folder was not opened.
- Two reference runs stopped at their time limit (0 survivors) and kept what they had cached.

## Scripts (C:/t/slimfetch/j230/)

w.sh (bounded wrapper), lib.py, loose.py (the earlier count, reproduced 355), count.py, flags.py, dump.py (records.txt), fetch.py (uni.txt), ref.py and ref2.py (Reactome), rev.py (rev.txt, Europe PMC), labels.tsv, split.json, pick.json, tests.py. New fetches are cached in j230/cache/.

## The 60 labels

| Step | Half | Label | Reason | Record |
|---|---|---|---|---|
| set32_s_glutathione:r20 | design | other | NADPH supply from the citric acid cycle, on the KEGG map only | Reactome R-HSA-156590 (no IDH step); UniProt O75874, P48735 |
| set32_s_glutathione:r40 | design | wrong | Trypanothione is a parasite thiol, not a human one | Reactome R-HSA-156590 (human thiol is glutathione); KEGG R08364 (as noted in the file) |
| set32_s_heme:r31 | held | other | tRNA charging for translation; human haem starts from succinyl-CoA and glycine | Reactome R-HSA-189445; UniProt Q5JPH6 |
| fresh24_217:r10 | held | own | Selenocysteinyl-tRNA formation (SelA) | Reactome R-HSA-2408522 (same step, human form); KEGG R08219 (as noted in the file) |
| fresh24_217:r12 | held | own | Selenophosphate synthesis (SelD) | Reactome R-HSA-2408522; Rhea RHEA:18737 |
| pb36_5:r85 | design | wrong | Humans have no allantoicase; purine breakdown ends at urate | Reactome R-HSA-74259; UniProt: no reviewed human EC 3.5.3.4 |
| pb36_5:r31 | design | own | Diadenosine tetraphosphate to ATP and AMP, a purine nucleotide | UniProt P50583 (NUDT2); PMC7705103 |
| pb36_5:r105 | design | own | dIDP to dIMP | Reactome R-HSA-74259 (NUDT16 step) |
| set32_s_histamine:r14 | held | wrong | Formyl-aspartate route is bacterial; human ASPA acts on acetyl-aspartate | Reactome R-HSA-70921; UniProt P45381; no reviewed human EC 3.5.1.8 |
| dev24_106:r40 | held | wrong | Human NAD is made from tryptophan, nicotinate and nicotinamide, not from aspartate | Reactome R-HSA-196807 |
| dev24_106:r23 | held | own | NADP to NAD by nocturnin | UniProt Q9UK39; Reactome R-HSA-196807 (lacks it) |
| set32_s_pantothenate:r7 | design | other | Uracil breakdown; humans do not make pantothenate from beta-alanine | Reactome R-HSA-196783; UniProt Q14117 |
| set32_s_pantothenate:r4 | design | other | Same: uracil breakdown | Reactome R-HSA-196783; UniProt Q9UBR1 |
| set32_s_pantothenate:r3 | design | other | Polyamine or aldehyde route to beta-alanine, not human CoA synthesis | Reactome R-HSA-196783; UniProt P49189 |
| g_81:r6 | held | branch | IMP to XMP leaves the route at IMP toward GMP | UniProt P47996; PMC10879430 |
| g_81:r10 | held | other | Guanosine breakdown | UniProt Q94BU8 |
| g_81:r8 | held | other | XMP dephosphorylation, purine breakdown | UniProt P47996 (XMP context); no reviewed XMPP entry |
| g_16:r1 | design | branch | Glutamate supply, feeds GABA through glutamate decarboxylase | PMC8468876 |
| g_16:r5 | design | repeat | Same conversion as step r34 (with glycine written) | PMC8468876; file step r34 |
| g_67:r23 | held | other | Melatonin branch, past serotonin | PMC6481276; UniProt Q941D6 |
| g_67:r4 | held | other | Melatonin synthesis | UniProt Q9T003 (melatonin pathway); PMC6481276 |
| dev24_112:r3 | design | other | Methionine synthase, sulfur amino acid cycle | Reactome R-HSA-2408522 (lacks it); UniProt Q99707 |
| dev24_112:r18 | design | own | Selenate activation by PAPSS | Reactome R-HSA-2408525 |
| pb36_6:r11 | held | own | UDP to UTP | UniProt P15531; Reactome nucleotide interconversion (R-HSA-15869) |
| pb36_6:r8 | held | own | Thymine breakdown, last step | Reactome R-HSA-73621; UniProt Q9UBR1 |
| pb36_6:r3 | held | own | Uracil reduction | Reactome R-HSA-73621; UniProt Q12882 |
| g_60:r5 | design | own | Glyoxylate to glycolate (GLYR1) | PMC2762691; UniProt Q9LSV0 |
| g_95:r1 | design | own | Xanthine to urate, on the way to allantoate | PMC10489999; UniProt Q8GUQ8 |
| dev24_124:r5 | design | own | Deamido-NAD formation | UniProt Q06178 pathway line |
| dev24_124:r11 | design | own | NMN to nicotinamide riboside | PMC7072712 |
| fresh24_221:r25 | held | other | Ethanol degradation, not xylitol | UniProt P22281 pathway line |
| fresh24_221:r11 | held | other | Ethanol degradation, not xylitol | UniProt P54115 pathway line |
| dev24_116:r11 | design | other | Diadenosine tetraphosphate turnover, not the AMP breakdown chain | PMC7705103 |
| pb36_14:r15 | held | own | Choloyl-CoA hydrolysis | Reactome R-HSA-192105 |
| pb36_14:r26 | held | own | Thiolysis to chenodeoxycholoyl-CoA | Reactome R-HSA-192105 |
| pb36_14:r27 | held | own | Chenodeoxycholoyl-CoA hydrolysis | UniProt O14734 (Reactome bile acid synthesis); KEGG R03974 (as noted in the file) |
| set32_s_ketone:r12 | design | other | Glutamate dehydrogenase | Reactome R-HSA-74182 (lacks it) |
| set32_s_ketone:r30 | design | other | Medium-chain fatty acid activation | Reactome R-HSA-74182; UniProt Q53FZ2 |
| fresh24_223:r25 | design | branch | Makes the acyl-CoA that the first route step uses (class names differ) | KEGG R00390 (as noted in the file); PMC7018664 |
| dev24_108:r12 | held | other | Cytochrome b5 reductase, electron transfer | UniProt P00387 |
| pb36_13:r36 | design | own | TM7SF2 reduction, dihydro branch of cholesterol synthesis | Reactome R-HSA-191273 |
| g_3:r75 | held | own | Glucan phosphorylase, in AraCyc sucrose biosynthesis II | AraCyc record in file; UniProt Q9LIB2 |
| fresh24_211:r9 | design | own | DECR2 reduction | Reactome R-HSA-390247 |
| fresh24_214:r10 | held | own | Nitrite to ammonia | KEGG map00910 (as noted in the file); PMC10605003 |
| fresh24_214:r11 | held | unclear | Carbamate kinase direction and place in E. coli nitrogen use not settled by a record read | KEGG R01395 (as noted in the file); no reviewed entry found |
| dev24_122:r18 | design | other | Releases a saturated C20 acid, nothing unsaturated | KEGG R08175 (as noted in the file); no reviewed yeast EC 3.1.2.2 |
| fresh24_219:r10 | design | own | Rhamnose isomerase, first step of breakdown | PMC11485043 |
| g_51:r28 | held | other | Arginase; cadaverine comes from lysine | UniProt P46637 pathway lines |
| g_85:r10 | design | branch | NMN to NAD, in the cycle that releases nicotinamide | UniProt F4K687 pathway line; PMC6676473 |
| set32_s_thiamine:r1 | held | other | Pyruvate dehydrogenase; thiamine is only its cofactor | Reactome PDH (UniProt P08559) |
| g_75:r1 | design | own | Arginine decarboxylase, first step to putrescine and spermidine | UniProt O23141; PMC6335389 |
| set32_s_aba:r10 | held | other | Breakdown of abscisic acid, not its synthesis | PMC9515544 |
| pb36_26:r18 | design | branch | Tetrahydrobiopterin synthesis, feeds phenylalanine hydroxylase | UniProt P30793 |
| pb36_7:r44 | held | own | Melanin branch of tyrosine | UniProt P14679; KEGG map00350 (as noted in the file) |
| pb36_35:r3 | design | wrong | Yeast makes glycogen, not amylose or starch | UniProt P32775 (glycogen biosynthesis) |
| set32_s_pterin:r3 | held | other | Molybdenum cofactor synthesis | PMC3916724 |
| pb36_3:r42 | design | own | Transhydrogenase, listed in Reactome citric acid cycle (cofactors only) | Reactome R-HSA-450971 |
| g_87:r2 | held | other | Sucrose synthase, sugar metabolism | UniProt P49040 |
| g_27:r4 | design | other | Propionate breakdown end, not synthesis | UniProt Q0WM29; PMC5756557 (synthesis route lacks it) |
| dev24_117:r16 | held | own | DMSO reduction | UniProt P18775; KEGG map00920 (as noted in the file) |
