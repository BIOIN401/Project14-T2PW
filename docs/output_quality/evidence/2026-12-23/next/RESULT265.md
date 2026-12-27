# Job 265 (coder, AI-made). Stopped at the step 1 gate. No code written, no commit, no drawing, no model call

## Gate
Rule on paper: a molecule the map leaves out stays big when any other drawn step, confirmed or dashed, has it as input or output.
Rows: the 161 lines of `j253/sheet_read.tsv` (112) and `j259/sheet_m4.tsv` (49), labels of LABELS253.md and LABELS259.md. All 8 real and 5 unsure lines matched.

| Part of the gate | Needed | Got |
|---|---|---|
| real ones still small, of 8 | at most 4 | 1 (g_94 R5 L-cysteine; no other drawn step has it) |
| others still small, of 153 | at least 77 (half) | **49** |

**The gate fails on the second part, so it is a no.** The rule was not changed.

- Real ones that go big again: 7 (iodine R16 and R17, monoiodotyrosine, N-acetylglutamate, succinyl CoA, O-succinylhomoserine, hydrogen sulfide).
- Side or unsure ones that go big again: 104 (101 side, 3 unsure). Still small: 49 (47 side, 2 unsure).
- Mostly carriers and co-substrates that several steps share: both NADPH hemoprotein reductase forms (7 each), adrenal ferredoxin forms (5 each),
  H2O (5, kept big in the loop's rule only where nothing with carbon stands beside it), L-glutamate (4), methionine, 5'-deoxyadenosine, PAPS,
  PAP, pyruvate, acetate, acetyl-CoA (3 each). The full list is in `step1.txt`.

## Not done
The count of rows nobody labelled or read on which the rule acts (the gate had already failed). Step 2: the rule, the ring fault and the 300 px.
The read and label folders were not made.

## Left as it was
`wt253` is on `slim/fetch-j265` at 4a47c192 with no commit. `j265/loop/` is a `git archive` of 4a47c192.
Script: `j265/step1.py`. Output: `j265/step1.txt`.
