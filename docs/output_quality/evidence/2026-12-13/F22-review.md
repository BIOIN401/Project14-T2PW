# F22 review round 1 (Opus), 8c704f1b vs 3b3788d1: CHANGES (recorded by the orchestrator; the reviewer has no write tool)

Blocker F1: tests/test_equivalence_run_pathway.py:101 and :124 fail on F22 (F22-rv2: 2 failed, 6 passed) and pass 8/8 on base (F22-rv3). Cause: service/pathway.py:253 runs run_pathway with strict_db False while the app checkbox stays True. The strict case: same payload and PWML bytes, only same_post_settings differs. The research case (farnesol): gate_errors 3 in the app vs 0 in run_pathway (serum albumin missing-UniProt flags gone). Fix: change the equivalence test to show the intended split, label it as an F22 edit, record it.

Verified: routes (worker.py:70, batch run_one_pathway -> run_paper fresh state, pathway.py:518; _drive has no other caller); final_payload_merge.py:556 is not a refusal hole; item 52 quarantine and gate ok, proteins 23->28, interactions 17->24, GID1 drawn with the no-database-id mark and SBML t2pw:noDatabaseId; every strict_db branch is a PWML-importer identity rule; overlap and broken-reference refusals hold; 23 check9 payloads re-frozen with strict_db on/off are identical (post-quarantine inputs only); goldens pass unchanged; 5 of 7 new tests fail on base.

Notes: N1 gate callers without the flag: process_normalizer.py:5846, postpipeline.py:1204, rag_orchestration.py:794 (audit LLM loop and RAG scoring keep chasing missing-id errors). N2 AppTest engine (driver_bridge) keeps checkbox default True. PO: transport_withheld_from_pwml (ir.py:2425) is PWML-only, but strict_quarantine.py:3528 turns it into an omission and recover_for_output does not restore it, so item 56's two transports vanish from drawing and SBML.
Logs: C:/t/vis-runs/logs/oq/F22-rv1..rv8.log; scripts C:/t/vis-runs/scratch/diag/f22rv/.

# Round 2 (Opus), e77c49e2 delta on 8c704f1b: APPROVE with notes
F1 fixed: equivalence file alone 8 passed (F22-rv9). Harness skips only strict_db; canonical_payload, status, failure_kind, stage, message, release_status exact; the issue_codes/warnings filter matches only "_is_missing_a_uniprot_or_drugbank".
Note: test_equivalence_run_pathway.py:72-75 stops comparing gate_errors_not_blocking/gate_review_flags and checks gate_errors only as <=; tighter: app count minus run_pathway count equals the app's missing-UniProt codes.
N1 safe (postpipeline.py:1207 only when strict_db off). Round 1 of the audit still sees missing-id errors from process_normalizer.py:5846.
PO question on item 56 transports still open.
