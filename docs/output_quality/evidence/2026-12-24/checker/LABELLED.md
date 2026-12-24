# The checker on 108 labelled steps

Three rounds on 2026-12-24, the newest first; `labelled_result.csv` holds the newest.

## Third round: the checker's own errors

Two changes were tried, one at a time. The rule: keep a change only if neither error grows, good steps (on or gold) called
unrelated, and off steps that hold (supported or neighbour). Nine of the 19 pathways were held back, drawn by seed 1224: 110, 117,
118, 124, 202, 216, 218, 220, 222. They are no fresh test: all results had been read in the rounds before.

| change | part | good called unrelated | off that hold |
|---|---|---|---|
| UniProt's pathway lines always asked, not only without a KEGG title | worked on | 6 to 4 | **11 to 21** |
| KEGG says outside, UniProt files the enzyme under the name: undecided | worked on | **6 to 0** | 11 to 11 |
| the same | held back | **4 to 0** | 1 to 1 |

The first is rejected and was not run on the held-back part. The second is kept (`filed` in `dbcheck.py`; it also reads "sugars" as
"sugar").

| label | supported | neighbour | unrelated | not placed | undecided | all |
|---|---|---|---|---|---|---|
| on | 28 | 1 | 0 | 3 | 13 | 45 |
| gold missed step | 26 | 0 | 0 | 1 | 7 | 34 |
| off | 10 | 2 | 0 | 0 | 17 | 29 |
| **all** | **64** | **3** | **0** | **4** | **37** | **108** |

**The price**: the 12 off steps caught before are now undecided too. On this set the checker catches none.

**Why this set cannot show a catch**: UniProt files 101 of the 108 steps under the very pathway they are labelled for. The off ones
are near misses, not steps from elsewhere. So `control.py` checks each pathway with the steps of the other pathways of its species
added, 761 in all:

| | unrelated | undecided | not placed | supported or neighbour |
|---|---|---|---|---|
| before the change | 520 | 160 | 53 | 28 |
| after | 520 | 160 | 53 | 28 |

The change costs nothing there. Of the 708 steps in pathways that could be placed, 73% are caught and 4% pass. The steps repeat over
the pathways, and some of the 28 do belong to both.

**Labels to look at** (none was changed). All 12 off steps that hold are filed by UniProt under the pathway: six phospholipid steps
(row 207: RHEA:67748, 27449, 32995, 12937, 33191, 78951), N-acetylglutamate synthase in arginine (107: RHEA:24292), lipid A
and L-Ara4N in lipopolysaccharide (120: RHEA:45468, 27722), allantoin's steps in nitrogen (214: RHEA:10152, 22984) and
ureidoglycolate lyase in allantoin (220: RHEA:11304). A label can mean something narrower, such as PathBank's own drawing. The
checker cannot know that.

Stopped here, after two changes.

## Second round, as it was written then: pathway names and compound ids

| label | supported | neighbour | unrelated | not placed | undecided | all |
|---|---|---|---|---|---|---|
| on, before | 8 | 1 | 0 | 24 | 12 | 45 |
| on, **after** | **28** | **1** | **6** | **3** | **7** | 45 |
| gold missed step, before | 3 | 0 | 0 | 22 | 9 | 34 |
| gold missed step, **after** | **26** | **0** | **4** | **1** | **3** | 34 |
| off, before | 3 | 2 | 0 | 7 | 17 | 29 |
| off, **after** | **10** | **2** | **12** | **0** | **5** | 29 |
| all, before | 14 | 3 | 0 | 53 | 38 | 108 |
| all, **after** | **64** | **3** | **22** | **4** | **15** | 108 |

The labels and `labelled_steps.csv` are unchanged. The checker now places 89 steps; it placed 17.

**Can it be trusted? Not alone.** Against the labels, 67 steps count as holding (supported or neighbour) and 55 of them are on or
gold (82%). "Unrelated" is weak: 12 of its 22 are labelled off, 10 are on or gold. Of the 29 off steps 12 are caught, 12 hold,
5 are undecided. These are 19 pathways with the steps of UniProt only, so no rate for a model's run.

### What was changed

1. **Pathway names** (`dbcheck.uniprot_reference`). Where neither a known-steps file nor a KEGG title says what the pathway
   holds, the compounds come from the reactions of the organism's proteins whose UniProt pathway line is about the name.
   49 of the 53 steps are placed by it. O-Antigen Building Blocks (4) still has no line that fits.
2. **Compound ids** (`ids.py`, `labelled_ids.csv`). UniProt gives a reaction's ChEBI ids without saying which name has which; a
   name gets the one id all its reactions share. 174 of 189 names have one, 43 also a KEGG id, by KEGG's own link.
3. **What an unknown compound proves.** An id alone does not mean the source knows the compound: KEGG links few of UniProt's
   ChEBI ids. So a step is undecided, not unrelated, when the source of the reference does not know a compound outside it, by
   id or name. This holds for real runs too.
4. **A wrong reading**, in `backed.title_words`, which BACKED uses as well: a title ended at any comma, so
   "1,6-Anhydro-N-acetylmuramic Acid" was "1" and matched the drug map "1,2-Diphenyl substitution family". It now ends at a
   comma with a space.
5. **A wrong reading of my own**, found by going through the on and gold steps that came out unrelated: UniProt's
   "glycerol degradation via glycerol kinase pathway" was not read as glycerol degradation. The route after "via" or "into" is
   now dropped. The rule is UniProt's way of writing; it moved three steps of row 113, all labelled on, to supported.

### Where it still disagrees with the labels

- **On or gold, but unrelated (10)**: rows 108 (4), 124 (3), 110, 111, 120. A KEGG map or module was found by title, and it does not
  hold the compounds: "NAD metabolism" finds only two NAD biosynthesis modules, "Nucleotide sugars" a map without glucosamine
  6-phosphate. UniProt's lines are asked only when KEGG has no title. Asking both always would mend some of these and would let more
  off steps through ("Sulfur metabolism; glutathione biosynthesis"). That choice was not made on these labels.
- **Off, but holding (12)**: 6 in Phospholipid Biosynthesis, where lipid remodelling shares every compound; rows 214 (2), 120 (2), 107, 220.
  The checker asks whether the compounds belong, so it cannot see these.
- One step went the other way, supported to undecided: RHEA:11724 (row 117). With its id, PAPS counts as a side compound, and what is
  left of that side is a thioredoxin KEGG does not know.

For real runs, a pathway without a KEGG title now leans on UniProt, which the search loop reads too (`uniprot_go.on_pathway`).

Unit tests: 571 pass. 22 fail, and the same 22 fail without these changes; `test_j134.py` needs Windows and was left out.

```
202 Betaine Metabolism {'supported': 2, 'outside': 1}
207 Phospholipid Biosynthesis {'supported': 21, 'outside': 4}
214 Nitrogen Metabolism {'undecided': 2, 'supported': 1, 'unrelated': 3, 'neighbour': 1, 'outside': 2}
216 1,6-Anhydro-N-acetylmuramic Acid Recycling {'supported': 2, 'outside': 0}
218 N-Acetylneuraminate, N-Acetylmannosamine, and N-Acetylglucosamine Degradation {'supported': 5, 'outside': 3}
219 Fucose and Rhamnose Degradation {'supported': 9, 'outside': 9}
220 Allantoin Degradation (Anaerobic) {'supported': 6, 'outside': 5}
222 Ubiquinone Biosynthesis {'undecided': 3, 'outside': 0}
107 Arginine and Proline Metabolism {'supported': 3, 'outside': 3}
108 Nucleotide Sugars Metabolism {'supported': 1, 'unrelated': 5, 'neighbour': 1, 'outside': 2}
110 Thyroid Hormone Synthesis {'unrelated': 1, 'outside': 0}
111 Glycerolipid Metabolism {'unrelated': 2, 'undecided': 2, 'outside': 0}
113 Glycerol Metabolism II {'supported': 4, 'outside': 3}
114 O-Antigen Building Blocks Biosynthesis {'not placed': 4, 'outside': 4}
115 L-Alanine Metabolism {'supported': 2, 'undecided': 1, 'outside': 2}
117 Sulfur Metabolism {'unrelated': 3, 'undecided': 2, 'outside': 0}
118 D-Glucarate and D-Galactarate Degradation {'supported': 4, 'outside': 4}
120 Lipopolysaccharide Biosynthesis III {'undecided': 5, 'supported': 4, 'unrelated': 4, 'neighbour': 1, 'outside': 1}
124 NAD Metabolism {'unrelated': 4, 'outside': 0}

label by result
  gold missed step: 26 supported, 1 not placed, 4 unrelated, 3 undecided
  off: 10 supported, 2 neighbour, 12 unrelated, 5 undecided
  on: 28 supported, 1 neighbour, 3 not placed, 6 unrelated, 7 undecided
found by {'KEGG + UniProt': 63, 'UniProt': 44, 'nothing': 1}
```

Step 2 of `CLOUD_RUN.md` still waits: branch `data/model-runs-1224` does not exist.

## First round, as it was written then

`labelled.py`, run live against rest.kegg.jp and rest.uniprot.org on 2026-12-24 (UTC). No model run. Every step is in
`labelled_result.csv` of commit d80b20c5. The 108 lines hold 101 different Rhea reactions; seven reactions stand under two pathways.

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
