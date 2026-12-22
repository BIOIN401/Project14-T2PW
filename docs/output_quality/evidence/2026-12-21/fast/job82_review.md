# Job 82, places: APPROVE WITH CONDITIONS (head ca7b09f6)
C1 and C2 before the merge (a few lines, places.py). C3 is one line, same commit. No second review: the main session checks the four literal cases below.

## Conditions
C1 HIGH, places.py:85-93 key_for. Peeling "cell", "bacterial", "tissue" leaves a generic word that the table reads as a plant place.
  "cell envelope" and "bacterial envelope" become Chloroplast envelope; "tissue stroma" becomes Chloroplast stroma. The base kept the own name.
  "Cell envelope" is also a real UniProt value of bacterial enzymes (P46544, P96809), so db_place now sets a chloroplast in a bacterium.
  Only "matrix" is guarded. Fix: guard "envelope", "inner envelope", "outer envelope" and "stroma" the same way.
C2 HIGH, same lines. Two cells or two organisms in one paper become one compartment.
  Transport "astrocyte cytosol" to "neuronal cytosol", or "host cytosol" to "bacterial cytoplasm": now cytosol to cytosol (base: two places).
  The same reaction in host and bacterium now merges into one step. No saved row has this case, so no replay shows it.
  Fix: do not peel host, bacteria, bacterial or yeast; keep both own names when a transport's two ends peel to one key.
C3 MEDIUM, places.py:108 _COMPARTMENT. Real places a step now loses: sarcolemma, axolemma, cristae, caveolae, lipid rafts, microvilli,
  cisternae, plasmodesmata, pyrenoid, chromatophore, cytoskeleton, and any name with only IMM, OMM or IMS. Base kept them. Add the stems.
Test: "cell envelope", "tissue stroma", a two-cell transport, "sarcolemma".

## Findings, no change asked
- MEDIUM, RESULT.md is wrong that no right compartment was lost. Row 207 r3 and r17 "ROs" are replication organelles, defined in the paper.
- MEDIUM, a hedge can become a statement: with the tissue gone, merge.py joins a possible copy into a solid step. dev24 107: a hedged
  haemoglobin now sits on the solid nitrite to NO step. Old rule in merge.py, wider reach now. Log it in ERRORS.
- LOW, cytosol plus nucleus counts as cytosol. It set a wrong place where none was: 224 r13 STR3 is peroxisomal in SGD. PathBank agrees on the 4 I could check. Keep.
- LOW, a family name takes one member's place: pb36 16 r75 "Phospholipases A2" moves from membrane to extracellular (P04054). Likely wrong, not listed.
- LOW, "whole body", "ketone bodies" and "gastric wall" still pass as compartments.

## Questions asked
1. Agreement table: reproduced exactly, 175/50 to 199/38. UniProt never grades itself. PathBank alone: 127/31 to 150/25. It is lenient: a membrane counts
   as its organelle, and either reference is enough. 84 of 132 UniProt places have no reference.
2. My 30 of 112 (seed 82082): 26 right, 2 wrong (224 r13, 207 r17), 2 not settled (215 r49; s_folate r2, one enzyme for "methyltransferases").
3. Word lists: general biology, not fitted to rows ("thyrocyte" is the one row word). They do lose real places, see C3.
4. Several locations: a place is set for cytosol plus nucleus, or an organelle plus its own membrane. Any other pair, or one unknown value, sets none.
   Yes, a wrong one can appear where none was: 224 r13, and the coder's s_shikimate r8 and dev24 117 r4.
5. Merges: solid ones are true copies (203, 209, 123). In 107 and 209 some dashed copies from other settings joined too.
6. SBML: 0 errors on the 47 new files. INSIDE is not broken; without the outer membrane key a short copy there stays apart, as before.

## Numbers
Saved rows, my rerun: 112 changed (39 removed, 56 added, 17 replaced), found unchanged on every row.
Full replay, read from the coder's files, not rerun: fresh24 solid 83/197 to 83/196, dev24 117/257 to 117/257 with the base replies.
Unit 374 passed, 0 surviving. t2pw_slim +66 -25, tests +33 -2. Files under 400 lines, no t2pw import, no new mocks, inside the brief.
Not in the brief's hands: 80% of solid steps still have no place. For the product owner: nothing.
