# Labels for sheet m4

The labels are AI-made. No person has checked them. UniProt and Rhea were read for three of the four `real` lines. All other labels rest on general knowledge.

## Counts

| Sheet | Lines | side | real | unsure | Share real |
|---|---|---|---|---|---|
| m4 | 49 | 43 | 4 | 2 | 8.2% (4 of 49) |

If both `unsure` lines turned out real, the share would be 12.2% (6 of 49).

| Row | Pathway | Lines | side | real | unsure |
|---|---|---|---|---|---|
| 15 | Ergosterol biosynthesis | 9 | 9 | 0 | 0 |
| 23 | Aminolevulinic acid biosynthesis | 10 | 9 | 1 | 0 |
| g_21 | Asparagine biosynthesis | 4 | 4 | 0 | 0 |
| g_43 | Glutathione biosynthesis | 3 | 3 | 0 | 0 |
| g_94 | Selenomethionine biosynthesis | 12 | 10 | 2 | 0 |
| g_98 | Homocysteine biosynthesis | 11 | 8 | 1 | 2 |

All four `real` and both `unsure` lines are on steps with status `possible`. None is on a `filled` step.

## Real

- 23 R25, succinyl CoA (input). It is a starting substrate and gives the carbon backbone of 5-aminolevulinic acid. UniProt P09950, RHEA:12921.
- g_94 R5, L-Cysteine (input). It is the sulfur amino acid that is built into cystathionine. This is the sulfur branch, not the selenium branch. UniProt P00935, RHEA:20397.
- g_94 R10, O-Succinyl-L-homoserine (input). It is a pathway intermediate and gives the carbon backbone of selenocystathionine. General knowledge. No Rhea record for this exact step was found. The sulfur form of the step is RHEA:20397.
- g_98 R5, Hydrogen sulfide (input). It is the end of sulfate reduction and its sulfur is built into homocysteine. UniProt P06106, RHEA:27822.

## Unsure

- g_98 R7, Thiosulfate (input). It is the sulfur source in place of sulfide, but this is a minor route. General knowledge.
- g_98 R7, Sulfite (output). It is a by-product at this step, but it is also an intermediate of sulfur assimilation and is drawn in R9. General knowledge.
