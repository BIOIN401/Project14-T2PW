# Labels for the molecules made small

The labels are AI-made. No person has checked them.
The label is about the role at that step in that pathway. It does not say whether the step is right.
Sources: Wikipedia and Rhea for the `real` and `unsure` lines. The `side` lines rest on general knowledge.

| Sheet | Lines | side | real | unsure | share of real |
|---|---|---|---|---|---|
| sheet_read.tsv | 112 | 105 | 4 | 3 | 4/112 = 3.6% |
| sheet_read1.tsv | 29 | 29 | 0 | 0 | 0/29 = 0.0% |

## Lines labelled real

| Sheet | Row | Pathway | Step | Side | Molecule | Reason | Source |
|---|---|---|---|---|---|---|---|
| sheet_read.tsv | 12 | Thyroid Hormone Synthesis | R16 | input | Iodine | active iodine made from iodide, on the main route to the hormone | https://en.wikipedia.org/wiki/Thyroid_hormones |
| sheet_read.tsv | 12 | Thyroid Hormone Synthesis | R17 | input | Iodine | active iodine made from iodide, on the main route to the hormone | https://en.wikipedia.org/wiki/Thyroid_hormones |
| sheet_read.tsv | 12 | Thyroid Hormone Synthesis | R20 | input | monoiodotyrosine | main intermediate, one of the two halves of T3 | https://en.wikipedia.org/wiki/Thyroid_hormones |
| sheet_read.tsv | g_76 | Urea biosynthesis | R22 | output | N-Acetyl-L-glutamate | intermediate of the ornithine route, reused in it, and activator of the first urea cycle enzyme | https://en.wikipedia.org/wiki/N-Acetylglutamic_acid ; RHEA:15349 |

## Lines labelled unsure

| Sheet | Row | Pathway | Step | Side | Molecule | Reason | Source |
|---|---|---|---|---|---|---|---|
| sheet_read.tsv | 12 | Thyroid Hormone Synthesis | R16 | output | iodide | leaving group at this step, but also the start material of the pathway | https://en.wikipedia.org/wiki/Thyroid_hormones |
| sheet_read.tsv | 12 | Thyroid Hormone Synthesis | R17 | output | iodide | leaving group at this step, but also the start material of the pathway | https://en.wikipedia.org/wiki/Thyroid_hormones |
| sheet_read.tsv | g_76 | Urea biosynthesis | R1 | output | nitric oxide (NO) | main product of the NO synthase side branch, but a by-product for the urea cycle | https://en.wikipedia.org/wiki/Nitric_oxide_synthase |

## Judgement calls

- Free E2 protein (05 R3) and free H protein (05 R5) are `side`, by the rule in TASK.md for a free carrier.
- Amino acids that give atoms or nitrogen (glycine, aspartate, glutamine, alanine in biotin) are `side`. They are co-substrates and not the growing molecule.
- Three lines are in both sheets for g_81 and two for 27. They got the same label in each.
