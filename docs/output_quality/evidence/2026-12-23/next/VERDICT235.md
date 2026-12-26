# Verdict, job 235: APPROVE

Code read: commit 43c4f4b3 on cac15fe0, `t2pw_slim/build/scope.py:257-259`. All four marks are met.

## Marks
1. Only rows with no solid step change: met. 877 saved runs replayed with the old and the new scope.py (replay.py, cmp.py), two ways:
   A, the saved file with the unconfirmed steps put back; B, the same with mark() run again from the start. Both ways the same 2 rows change
   and 875 keep every status, scoped flag, unconfirmed flag, summary list and Scope note. 0 steps lost.
2. At least 7 of 9 right, none wrong: met. 8 right, 1 repeat, 0 wrong (table below).
3. No step without a record becomes solid: met. 0 in 877 runs both ways, 0 in 40,000 generated pathways (fuzz.py).
4. It always ends: met. A round goes on only when dash_unconfirmed dashed something. That step has an empty `scoped`, because `scoped` is only
   set on a step that was solid when mark() dashed it. restore() raises only steps with `scoped`, so the step stays dashed.
   Each round removes at least one step from a finite list. The fuzz reached two rounds in 311 cases and never more. No step dashed
   for want of a record came back.

## Steps that left the solid set
None.

## Steps that came back
| Row | Step | Record read | Label |
|---|---|---|---|
| dev24_101, human, medium chain beta-oxidation | r12 acyl-CoA to (2E)-enoyl-CoA | RHEA:14477, UniProt P11310 (EC 1.3.8.7, mitochondrial beta-oxidation) | right |
| dev24_101 | r13 (2E)-enoyl-CoA to (3S)-3-hydroxyacyl-CoA | RHEA:16105, P30084, P40939 (EC 4.2.1.17, this direction) | right |
| dev24_101 | r14 the same, input written as medium-chain | RHEA:16105 again | repeat of r13 |
| dev24_101 | r15 hydroxyacyl-CoA to 3-oxoacyl-CoA | RHEA:22432, Q16836 (EC 1.1.1.35) | right |
| dev24_101 | r16 3-oxoacyl-CoA to acyl-CoA + acetyl-CoA | RHEA:78903, P55084 (this direction, beta-oxidation) | right; its input is named wider than the record (any chain, not medium) |
| b_fresh24_216, E. coli, peptidoglycan recycling | r21 murein tetrapeptide to tripeptide | RHEA:48688, P76008 (EC 3.4.17.13, peptidoglycan recycling) | right |
| b_fresh24_216 | r22 anhydroMurNAc to MurNAc 6-phosphate | RHEA:24952, P77570 (EC 2.7.1.170, peptidoglycan recycling) | right |
| b_fresh24_216 | r23 MurNAc 6-phosphate to GlcNAc 6-phosphate | RHEA:26410, P76535 (EC 4.2.1.126, peptidoglycan recycling) | right |
| b_fresh24_216 | r24 GlcNAc to GlcNAc 6-phosphate | RHEA:17417, P75959 (EC 2.7.1.59, peptidoglycan recycling) | right |

r14 is the copy that links r12 to r15 and r13 is the loose one, so if one is joined later, keep the medium-chain input. join_repeats does not join them.

## What else the second mark() touches
- why texts: rewritten. The returned steps now read "not judged: no compound of the pathway is its subject", which is true. Dashed steps that
  were said to share a compound with a dashed paper step now read the same. Text only.
- notes: only the "Scope:" notes of the returned steps go. The confirmation notes on the paper steps stay.
- neighbour scope and summary steps: mark() does not write them. A summary step is never dashed by the link rule, so none can come back hidden.
- transports: only `why` is rewritten.
- second call in run.py:376: does nothing (0 steps in 877 runs, 0 in the fuzz).
- later stages: neither row has a neighbour-map candidate. b_fresh24_216 has one KEGG join (r25), and it stays dashed because one of its
  compounds is on no solid step. join_repeats changes neither row. Written offline (wr.py), all files are produced without an error and the
  SBML goes from 0 to 5 and from 0 to 4 reactions.

## Is fix.py sound
Yes. No rule here reads "stated" apart from "filled": I put the steps back as "filled" and got the same 9. A zero row cannot be hidden by the
later stages, because they need a solid step to raise anything.

## Notes, none blocks
- scope.py:236 still says "Run once, after the last mark()" and the file header (line 25) does not name the new round. One line each.
- Both rows have no compound that is the subject, so the link rule there ends as "not judged" and lets every go-list step with a record back,
  also one the model called a neighbour. That is the older job 88 behaviour for a file with only such steps. None of the 9 is marked neighbour.

## Not proven
- That a neighbour step will come back wrongly in a live row. The fuzz shows it can happen; no saved run does.

## Size and rules
t2pw_slim +3 -0, tests +29 -0, ERRORS.md +1. scope.py 373 lines. No name or id added, no t2pw import, no mock. 696 unit tests pass, 0 surviving processes.
RESULT.md says tests +35; git says +29. It read 268 runs, my replay 877. Nothing to delete.

## Not checked
No live run, no model call, no KEGG. The main route stage (needs the model) and the place stages were not run on the two rows.
