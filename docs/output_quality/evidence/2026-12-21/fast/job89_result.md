# Job 89: the species conservation check

Branch `slim/fetch-j89`, cut from `slim/loop` at 53459393. Run in a cloud container on Linux, not on the Windows
machine: the laptop paths in the brief (`C:/t/slimfetch/...`) were not reachable, so the work was done from the GitHub
repository. No OpenRouter call was made, by this job or by anything it ran.

## What it does

A step a paper or record states about ANOTHER species is `stated`, and `lookup/quote_org.py` has demoted it to
`possible` since job 35 unless `lookup/quote_confirm.py` could confirm the same reaction in the target organism. Those
confirmations (routes 0 to 4) are all DIRECT: each shows the reaction itself recorded in the target organism.

This job adds one further route, tried only after every direct route has failed, in the new
`lookup/conserved.py`. It proves something weaker and says so: not that the reaction is recorded in the target
organism, but that the enzyme the source names is conserved in it.

- **Route (b), UniProt protein family** (`family_route`). The source enzyme is a UniProt entry on the step whose taxon
  is not the target's. The step passes when a reviewed UniProt entry of the target's taxon is in the same protein
  family. A family is wide, so a shared family alone never passes. The candidate must
  **share the source enzyme's PANTHER subfamily** (`PTHR12345:SF6`, a functional subfamily, not a domain) **and carry a
  full EC number of the step itself**. Pfam and InterPro domains are never read. A partial EC never counts, on either
  side.
- **Route (a), KEGG ortholog group**: not built, and that is a measured finding rather than an omission. See below.

A step that passes carries, in its evidence note and its `quote_organism` check, that it passed by conservation, the
source species, and our accession. `conserved_steps` turns that record into one line of words that `out/sbml.py` puts
in the reaction's SBML notes and `out/drawing.py` appends to the drawn step's name. The wording never reads as if the
source were about the target organism: it says the reaction is NOT recorded in the target organism, names the source
species, and states that the source is the record for that other species.

## Route (a) was built, measured and deleted

An EC-keyed ortholog route (`link/ko/ec:` then `link/<code>/ko:`, the group required to carry the EC in its own NAME)
was written and measured against live KEGG before being removed.

| organism | full ECs on the rows' maps with no direct gene | route (a) passes |
|---|---|---|
| ath (Arabidopsis thaliana) | 97 | 0 |
| osa (Oryza sativa) | 96 | 0 |
| dme (Drosophila melanogaster) | 89 | 0 |
| **total** | **282** | **0** |

KEGG derives an organism's EC gene links from the same ortholog assignment, so `link/<code>/ec:` and the ortholog
detour return genes together or not at all. Hand checks of 1.4.1.2, 2.7.2.2, 2.1.3.9 and 1.14.13.39 in ath confirmed
it: no direct gene, and no gene in any of their KOs either.

So the route cannot add a step. Shipping it would be the fault of ERRORS.md A45, "rules and code that add nothing",
and A45 already records a KEGG ortholog gene test tried and dropped in the frame in job 62. The ortholog test is kept
where it does add something: keyed from the KEGG REACTION, not the EC, in `quote_confirm` route 2
(`kegg_parse.ko_genes`), which stands in for the EC check when the EC is partial or missing. Recorded as ERRORS.md A72.

## Route (b): what the live reading found

Candidate set, chosen by the records and not by hand: every full EC on the saved plant rows' own KEGG maps that the
row's organism has no direct KEGG gene for, i.e. exactly the steps that stay dashed today. 97 pairs. For each, the
source enzyme is a reviewed UniProt entry of some other taxon carrying that EC, taken as UniProt's own first hit.

97 tested, 6 had no reviewed source enzyme of another taxon, **4 passed before the guard was narrowed, 3 after**.
All passes were read against the records by hand:

| EC | source enzyme | our entry | reading | verdict |
|---|---|---|---|---|
| 1.2.1.19 | G5DDC2, *Zea mays*, aminoaldehyde dehydrogenase | Q9STS1 | Q9STS1 carries EC 1.2.1.19 with experimental evidence (ECO:0000269, three publications) and catalyses the same reaction; same subfamily PTHR43860:SF2 | right |
| 1.2.1.54 | G5DDC2, *Zea mays* | Q9STS1 | Q9STS1 carries EC 1.2.1.54, ECO:0000269; same subfamily | right |
| 3.5.3.11 | P60651, *Escherichia coli* K12, agmatinase | P46637 | P46637 (arginase 1) carries EC 3.5.3.11, but by curator inference only (ECO:0000305); same subfamily PTHR11358:SF26. Plant arginases are reported to be agmatinase-like, so this is defensible | right, on weak evidence |
| 3.5.3.7 | A2AS89, *Mus musculus* | P46637 | **false positive, found and fixed.** P46637 does not carry EC 3.5.3.7 at all. It passed because the guard pooled the source enzyme's whole EC list with the step's, and the two enzymes share EC 3.5.3.1 | wrong; the guard was narrowed so the EC that matches must be the STEP's own, and it no longer passes |

So **route (b): 3 of 3 passes right, 0 wrong**, after the fix the false positive forced. Locked in by
`tests/unit/test_conserved.py::test_the_ec_that_matches_is_the_steps_own_not_one_the_two_enzymes_share`.

Three passes is far too few to claim the one-in-ten bar is met. It is not evidence that the route is safe at scale; it
is only evidence that it fires rarely, and that the three times it fired here it was right. The bar should be re-tested
on a real batch on the Windows machine before the route is trusted.

## What could not be tested

- **The replay the brief asked for could not be run at all.** No saved run in the repository carries the quote organism
  check: the only slim runs committed are the 11 plant rows of `evidence/2026-12-15/slim-plants/`, made before job 35
  added the check, so none of them records a step the species check demoted. There is no saved population of
  "steps whose status would change" to read. The candidate set above is a stand-in built from those rows' KEGG maps,
  and it is not the same thing.
- The 11 plant rows hold 151 steps but only **6 with a full EC** and no cross-taxon enzyme on any EC-bearing step, so
  route (b) has zero candidates in the saved runs themselves.
- `C:/t/fast/` (fast12, base24, dev24, fresh24, pb36 outputs) is not in the repository, only the topic lists and the
  scoring scripts. The 36 pb36 folders, the 55 scored pathways and the HTTP cache all live on the laptop.
- No end-to-end pipeline run: it needs OpenRouter, which this job was told not to call.
- The hold rows (`fast/hold10.txt`) were not read or touched. They are human, *E. coli* and yeast rows; the saved runs
  used here are plant rows, so there is no overlap.
- Nothing in the unit suite was left failing. 13 tests did fail on a clean checkout at first (test_gap_papers,
  test_kegg, test_pdf_tie, test_run); the cause was libsbml missing from this container, not the code, and installing
  `python-libsbml` cleared all 13. Measured again afterwards: 412 passed at the parent commit 53459393, 420 passed
  with this change, nothing failing either side, the 8 new tests being the difference.

## Numbers

Unit tests: 412 passed at 53459393, 420 passed with this change, none failing either side.
SBML and drawing checked end to end on a built pathway: both carry the conservation line, the source species and our
accession.

Lines added and removed, against 53459393:

| | added | removed |
|---|---|---|
| `t2pw_slim/` | 183 | 13 |
| `tests/` | 63 | 0 |
| docs (`ERRORS.md`, this file) | 106 | 0 |

`t2pw_slim/` in detail: `lookup/conserved.py` 132/0 (new), `lookup/quote_confirm.py` 27/9,
`lookup/quote_org.py` 15/4, `out/sbml.py` 5/0, `out/drawing.py` 4/0.
