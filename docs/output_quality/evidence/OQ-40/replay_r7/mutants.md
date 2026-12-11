# OQ-40 round 5: the three ChEBI-gap recount lines, one test and one mutant each

Production code `src/t2pw/service/final_payload_reactions.py` is unchanged (`git diff af6c32b0 c68b5a0d -- src` is empty).
Tests added in `c68b5a0d` (`tests/test_oq_40_rhea_anchoring.py`, 3 tests).

Mutants: `git archive c68b5a0d` extracted three times under `C:/t/vis-runs/scratch/oq/OQ-40-r5/mut_<name>/` (never in the worktree), one line removed
from the module in each; `diff --strip-trailing-cr` against the head showed exactly that one line each. Each copy was run through the queue
(`run.sh`, same directory: bounded wrapper, pinned pytest with `--expect-tree` on the copy) on the whole test file.

| mutant (line removed) | log | result | failing test |
|---|---|---|---|
| none, head, working tree before the commit (file + `test_clean_model_fill_sources.py`) | oq40-g1.log | 61 passed | - |
| `_Run.mol`: `self.chebi.gaps += self._mols[key].gap` | oq40-g2.log | 1 failed, 54 passed | `test_a_name_lookup_that_goes_unanswered_is_a_gap_for_every_reaction_that_reuses_the_molecule` |
| `_Run._memo`: `self.chebi.gaps += store[key][1]` | oq40-g3.log | 1 failed, 54 passed | `test_a_gap_met_inside_a_remembered_match_is_a_gap_for_the_reaction_that_reuses_it` |
| `_Chebi.family`: `self.gaps += lost` | oq40-g4.log | 1 failed, 54 passed | `test_a_gap_met_inside_a_remembered_family_is_a_gap_for_the_reaction_that_reuses_it` |

What the failure is on the memo and family mutants: reaction 1 is `candidates_incomplete` as on the head; reaction 2 is **anchored to RHEA:14781**
(`ATP`, `CoA`, `AMP`, `diphosphate` added) although the full answers give two fitting records (control inside each test: `several_fitting_records`
for both reactions). On the mol mutant reaction 2 reads `no_fitting_record` instead of `candidates_incomplete`.
Every log shows 0 surviving processes.

Final focused run on the clean committed tree (`git status --porcelain` empty, HEAD `cf1747eb`, code `c68b5a0d`): `oq40-g5.log`, file + `tests/test_clean_model_fill_sources.py`, **61 passed**, 0 survivors.
