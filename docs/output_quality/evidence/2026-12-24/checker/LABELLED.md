# The checker on 108 labelled steps

`labelled.py`, run live against rest.kegg.jp and rest.uniprot.org on 2026-12-24 (UTC). No model run. Every step is in
`labelled_result.csv`. The 108 lines hold 101 different Rhea reactions; seven reactions stand under two pathways.

| label | supported | neighbour | not placed | undecided | all |
|---|---|---|---|---|---|
| on | 8 | 1 | 24 | 12 | 45 |
| gold missed step | 3 | 0 | 22 | 9 | 34 |
| off | 3 | 2 | 7 | 17 | 29 |
| **all** | **14** | **3** | **53** | **38** | **108** |

No step came out as unrelated, no gene, wrong compounds or backwards.

Found by: KEGG and UniProt 61, UniProt alone 46, nothing 1.

## Printed table

```
202 Betaine Metabolism {'supported': 2, 'outside': 1}
207 Phospholipid Biosynthesis {'not placed': 21, 'outside': 4}
214 Nitrogen Metabolism {'undecided': 5, 'supported': 1, 'neighbour': 1, 'outside': 2}
216 1,6-Anhydro-N-acetylmuramic Acid Recycling {'undecided': 2, 'outside': 0}
218 N-Acetylneuraminate, N-Acetylmannosamine, and N-Acetylglucosamine Degradation {'not placed': 5, 'outside': 2}
219 Fucose and Rhamnose Degradation {'not placed': 9, 'outside': 9}
220 Allantoin Degradation (Anaerobic) {'not placed': 6, 'outside': 5}
222 Ubiquinone Biosynthesis {'undecided': 3, 'outside': 0}
107 Arginine and Proline Metabolism {'supported': 3, 'outside': 3}
108 Nucleotide Sugars Metabolism {'supported': 1, 'undecided': 5, 'neighbour': 1, 'outside': 2}
110 Thyroid Hormone Synthesis {'undecided': 1, 'outside': 0}
111 Glycerolipid Metabolism {'undecided': 4, 'outside': 0}
113 Glycerol Metabolism II {'not placed': 4, 'outside': 3}
114 O-Antigen Building Blocks Biosynthesis {'not placed': 4, 'outside': 4}
115 L-Alanine Metabolism {'supported': 2, 'undecided': 1, 'outside': 2}
117 Sulfur Metabolism {'undecided': 4, 'supported': 1, 'outside': 0}
118 D-Glucarate and D-Galactarate Degradation {'not placed': 4, 'outside': 4}
120 Lipopolysaccharide Biosynthesis III {'undecided': 9, 'supported': 4, 'neighbour': 1, 'outside': 1}
124 NAD Metabolism {'undecided': 4, 'outside': 0}

label by result
  gold missed step: 3 supported, 22 not placed, 9 undecided
  off: 3 supported, 2 neighbour, 7 not placed, 17 undecided
  on: 8 supported, 1 neighbour, 24 not placed, 12 undecided
found by {'KEGG + UniProt': 61, 'UniProt': 46, 'nothing': 1}
```

## A fault of the checker, mended

RHEA:18125 (row 115, dadA) and RHEA:50908 (row 222, COQ7/CAT5) came out as "no record joins these compounds" although the
UniProt answer held both, with the same equation. Both use Rhea's generic acceptor, written `A`. `backed_records.keys_of` drops
keys of one or two characters, so `A` had no key and matched nothing, not even itself. `dbcheck.py` now keeps such a name whole
(`folded`), with a unit test. Before: UniProt alone 44, nothing 3. After: 46 and 1. No step changed its result: both stay
undecided, now for want of a compound id.

The one step still found by nothing, RHEA:87311 (row 111), is a transport, which `uniprot_go.reactions` leaves out on purpose.
For the other 107 the step's own Rhea reaction is among the UniProt records the checker matched.

## What the numbers can and cannot say

- **not placed (53)**: all steps of seven pathway names (rows 207, 218, 219, 220, 113, 114, 118) for which the checker found no
  KEGG map or module by title. The reaction and the organism's enzyme were found, the pathway was not judged.
- **undecided (38)**: 37 have a UniProt record, and 19 of them a KEGG one too, but a compound without an id decides where they
  belong. The labelled file gives names only, so here every compound is without an id and **"unrelated" can never come out**.
  This test therefore cannot show whether the checker catches a step that is off the pathway.
- **on against off** can be read on 17 steps only (supported or neighbour). Too few for a rate. Labelled off, yet placed:
  - supported: RHEA:10152 (row 214), hydrogencarbonate -> carbamoyl phosphate
  - neighbour: RHEA:22984 (row 214), oxamate + carbamoyl phosphate -> N-carbamoyl-2-oxoglycine
  - supported: RHEA:24292 (row 107), L-glutamate + acetyl-CoA -> N-acetyl-L-glutamate
  - supported: RHEA:45468 (row 120), di-trans,octa-cis-undecaprenyl diphosphate + alpha-Kdo-(2->4)-alpha-Kdo-(2->6)-lipid A (E. coli) -> (Kdo)2-lipid A 1-diphosphate + di-trans,octa-cis-undecaprenyl phosphate
  - neighbour: RHEA:27722 (row 120), UDP-4-deoxy-4-formamido-beta-L-arabinose + di-trans,octa-cis-undecaprenyl phosphate -> 4-deoxy-4-formamido-alpha-L-arabinopyranosyl di-trans,octa-cis-undecaprenyl phosphate
- **KEGG from the names alone** found 61 of 108 with a gene. Of the other 47, 45 have a compound whose Rhea name KEGG does not list
  (lipid classes, ACP and Kdo names mostly), RHEA:23336 is KEGG R02810 without an ortholog to ask about, and one is the transport.
- UniProt finding the steps proves only that names are read right: the steps come from UniProt.
- The record named first in `why` can differ between runs when several fit (seen for RHEA:12172, row 108). The result does not.

Step 2 of `CLOUD_RUN.md` was not run: branch `data/model-runs-1224` does not exist.
