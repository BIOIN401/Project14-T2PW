# F20 review (oq/f20-locked-id @ 6d4b4910, base 5c34630d)

VERDICT: APPROVE

1. Fix correct and complete. final_payload_expand.py:154 is the only place that removes a step (the except path at :150-153 rolls back and writes no record). The record at :159-161 now carries top-level `locked_reaction_id`, the same key strict_quarantine._lock_id (:2787-2797) reads and the same key the sibling writers use (final_payload_merge.py:622, final_payload_reactions.py:1534, pipeline.py:1062). No double count: _reconcile_locked_reactions takes the union of id sets (:2861-2875). The Rhea child rows get no lock (:145), so nothing is wrongly counted as exported.
2. The new test fails without the fix. F20-rv1 (base src plus the new test): 1 failed, 8 passed, KeyError 'locked_reaction_id' at tests/test_f19_expand_steps.py:150. Branch F20-rv2 (test_f19 + test_oq_40): 64 passed, 0 survivors, BW_EXIT=0. Logs: C:/t/vis-runs/logs/oq/F20-rv1.log, F20-rv2.log.
3. Replay on flavonoid item-54 (C:/t/vis-runs/scratch/diag/f20_replay.py). Strict quarantine discards the enriched payload when it refuses, so I rebuilt it: final_mapped.json plus the expansion from the fill report. Base record shape gives found 5 / exported 4 / quarantined 0 / unaccounted 1, which matches the real quarantine_report.json exactly. Fixed shape gives 5 / 4 / 1 / 0. That was the run's only refusal reason, so the refusal clears.
Notes (not blocking):
- N1 :160 writes `locked_reaction_id: None` on an unlocked step. The siblings leave the key out instead. Every reader I checked accepts None (_lock_id, reaction_evidence._text, process_normalizer, stage_one_ensemble).
- N2 The test only checks the first assertion's key. The reconcile assert at :152 is what proves the gate clears.
