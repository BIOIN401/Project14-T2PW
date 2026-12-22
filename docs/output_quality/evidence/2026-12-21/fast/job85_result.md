# Job 85: places from the EC number, then from neighbours. Branch slim/fetch-j85, head 18bd49b4. No model calls, no live runs.

Review: approved with conditions (C:/t/slimfetch/j85rev/VERDICT.md); C1, C2, C3 are done. The SBML wording is commit 40dab8d5.

Base: slim/build-kdfkfd dfbec760 (jobs 82, 79, 83, 78 merged, no conflicts). Commits 1ae4b400, a10ca2ff (merge), 733e5087, ca198c1c, 40dab8d5, 18bd49b4.
Lines against base: t2pw_slim +143 -19 (place_infer +59 -2, db_place +79 -15, sbml +3 -0, run +2 -2), tests +58 -3.
Unit: 391 passed, 0 surviving. run.py is 400 lines.

## Part 1, lookup/db_place.py: a place from the EC number
No enzyme has an accession but the step has a full EC: ask UniProt once per EC and organism (reviewed, strains included, cached).
Place only when EVERY entry has a location and all give one compartment. No evidence line on the step (with one,
checks/off_route.py treats the step as database held: fresh24 204 turned a dashed step solid).
1198 candidates, agree/disagree with PathBank: all located agree 183/30 (425 placed), one shared compartment 214/39 (501),
same first location 235/56 (587), every entry located and agreeing (taken) 178/27 (405).
40 new places by hand (seed 85): 38 right, 2 doubtful (yeast thioesterase TES1 to peroxisome), 0 wrong.

## Part 2, build/place_infer.py spread(): a place from the neighbours
Part 1 split compounds: connected pairs sharing an SBML species fell from 1103 to 835 of 1366 (exact place key).
Forms, spread places alone (PathBank agreement / UniProt agreement / shared pairs):
a  neighbours agree, two or more, both sides    41 placed   84% / 95%    895
b  all placed neighbours agree                 401 placed   71% / 77%    942
c  b repeated                                  743 placed   66% / 74%   1094
c, soluble places only                         385 placed   81% / 81%   1070
c, soluble, with the veto (taken)              335 placed   85% / -      1033   (UniProt is circular under the veto)
No form passed as asked. Soluble only: a membrane place is the enzyme's, not the substrate's, so it does not spread; nor do
places outside the cell or unknown names. Intermembrane space counts as a membrane face. Transport cargo, busy and currency
compounds link nothing. Veto: no place against what UniProt says of the step's own enzymes (run["uniprot_places"]).
Review conditions, added to the form taken:
C1  outside cytosol and plastid a place spreads only when UniProt lists it for the step's own enzyme.
C2  a route-end guess spreads nowhere.
Final: 303 spread places, PathBank 134/15 (90%), 1011 shared pairs. Before C1 and C2: 335, 137/25, 1033.
These rules were chosen on the same tuning rows, so read 90% as an upper estimate.
C3  run.py: the guess stage (route ends, spread, transport sides) has its own soft call. Proof with a real offline failure
(c3.py: the UniProt EC searches miss the cache and the proxy is a closed port), s_carotenoid: 40dab8d5 gives 39 of 51 solid
steps no place; 18bd49b4 gives 22, with 17 from neighbours. pb36 14 and 17 have nothing to spread from, so they stay equal.

## Spread places by hand
Before C1 and C2, 30 of 335 (seed 85): 23 right, 4 doubtful, 3 wrong (citrate synthase cytosol, DMG dehydrogenase cytosol,
acetyl-CoA carboxylase mitochondrion). The reviewer's sample of 22: 13 right, 3 doubtful, 1 wrong, 5 not confirmable.
Not read again after C1 and C2. Spread places are less reliable than direct ones, and are labelled as inferred.

## Saved rows (2015 solid steps): start -> part 1 -> part 2 (final)
set       placed             PathBank agree/disagree        either reference
fresh24    80 -> 120 -> 167    9/2 -> 15/3 -> 28/4        36/4 -> 42/5 -> 65/5
dev24      65 -> 134 -> 183   14/3 -> 29/8 -> 35/11       20/11 -> 35/16 -> 53/17
pb36      103 -> 298 -> 448   55/9 -> 155/24 -> 239/29    56/11 -> 157/26 -> 279/26
set32     153 -> 252 -> 309   71/11 -> 126/17 -> 157/23   86/12 -> 142/17 -> 184/19
all       401 -> 804 -> 1107  149/25 -> 325/52 -> 459/67  198/38 -> 376/64 -> 581/67
Found and extra, solid and dashed, unchanged on every set: fresh24 96/212, 56/263; dev24 110/260, 29/350;
pb36 448/334, 157/504; set32 215/237, 60/432.
Linked pairs sharing a species (of 1366): 1103 -> 835 -> 1011. SBML 0 errors.
Species "place not stated" 4648 -> 3697 -> 2834. Species 6396 -> 7009 -> 6947.

## Full replay, final code, 8 rows (204, 208, 120, 122, 14, 17, s_carotenoid, s_heme), dfbec760 against 18bd49b4
Solid found/extra 136/132 and dashed found/extra 20/124 in both, equal row by row. Solid equations and transports equal.
Placed 42 -> 172. SBML 0 errors.
Drawings to compare: C:/t/j85/full/base and new, pb36/14 and dev24/120 (pathway.svg, pathway.html). Larger areas are
the price of more places (reviewer: 1.3 to 2 times in 6 of 8 rows). I did not look at the pictures.

## 15 of the 60 neighbour pairs in two places (after part 1, seed 85)
11 real crossings (KO/KAO, secreted anserinase, SAT1/MAO, GNMT/PIPOX, G6PC, AKR1D1/CYP8B1, HMOX/BLVRA, ALAS/ALAD, AADC/DBH,
NCED/ABA2, BHMT/DMGDH), 2 errors (TES1 in peroxisome; a route-end guess putting GOT in cytosol), 1 false link through
fumarate as a co-substrate, 1 doubtful (sarcosine to peroxisomal PIPOX). With part 2 the count is 70.

## Not built, still open
- Accession and gene name for a single reviewed entry: 310 proteins qualify, 30 read all right, but 35 would share an accession with
  another protein, ec_source would distrust the EC, and the Rhea and quote stages would change.
- The older accession path still adds an evidence line, so it switches off off_route for its step (pre-existing; separate job).
- The drawing says "place: from the pathway" for EC and spread places alike (review, low).
- 908 solid steps have no place. Rhea-added steps come after the place stage.
- UniProt requests per pathway: median 5, mean 9.8, max 80.

## Scripts (bash run.sh <seconds> <label> <script>)
apply.py before|after|spread, c3.py, ec1.py, an.py, an2.py, meas.py, meas2.py, spread.py, spread2.py, veto.py, rd.py, rd2.py, s3.py, s4.py,
fe.py, audit.py, agree.py, full.py (full8.sh), cmpf.py.

## ERRORS row (text only)
| A66 | Most solid steps have no place | job 85 | db_place asked UniProt only by accession; most enzymes have none but have an EC number. Direct places then split shared compounds between a placed and an unplaced SBML species | Reviewed entries of the EC in the organism, set only when all are located and agree; then soluble places spread to neighbours (organelles only where UniProt lists them for the enzyme, never from a guess). Placed solid steps of the saved rows 401 to 1107 of 2015, PathBank 149/25 to 459/67 | fixed in part (job 85): 908 unplaced; shared pairs 1011 of 1366 against 1103 before; spread places are less reliable than direct ones |
