# OQ handoff, 2026-12-13 late (orchestrator)

Read this first, then `C:/t/oq/int/docs/output_quality/LEDGER.md` (rows F20-F25 and the last log lines). The earlier handoff (OQ-HANDOFF-2026-12-13.md) still holds for the rules.

## PO rules (still binding)
- Weekly usage hard stop 86% (`bash C:/t/vis-runs/test-build/usage.sh`). It was 84% at this stop; resets Dec 17 noon (Edmonton).
- One Sonnet writer and one Opus review per fix. At most two coders at once, counting resumed repair rounds (three ran 19:43-19:45 today; PO flagged it).
- No new fixes started past about 85%. Fix 7 (F19 multi-output, carotenoid) waits for after the Dec 17 reset.
- Every subagent prompt opens with the two encouraging paragraphs.

## Done today (all merged and pushed on oq/integration, head 2e422e24, code b82f6f68)
- F20 locked_reaction_id in the F19 quarantine record (flavonoid refusal gone).
- F21 PathBank one-protein complexes named like their protein renamed "X complex" so strict quarantine keeps enzymes.
- F22 missing UniProt/DrugBank id or species is a no-database-id note, not a refusal (web and batch; Streamlit PWML path unchanged); gate message names the real quarantine reason.
- F23 SAME_AS union skipped across one reaction or a substituent difference.
- F24 numbered names (GA 1 vs GA 4) never merge on a shared id; the id-selector reject-all is honoured only with T2PW_ID_REJECT=1 (off in code: on, it breaks the recorded replays).
- F25 transports withheld for a PWML-only reason stay in drawing and SBML; unknown place marked and reported.
- Gate at b82f6f68 green: focused 2246, SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84.
- Review verdicts: C:/t/vis-runs/status/F20-review.md, F21-review.md, F22-review.md (others in the ledger rows).

## Test build
- Running on 8811 at b82f6f68 (worktree C:/t/oq/F4, detached), rate limit 500, flags CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT, RHEA_EXPANSION, RHEA_ANCHORING, ID_REJECT (new line in start.sh).
- Reruns: items 60 GA, 61 carotenoid, 62 flavonoid (C:/t/vis-runs/fix3), 63 spermidine/spermine (C:/t/vis-runs/fix1).

## Rerun result (C:/t/vis-runs/status/FIX4-PATHBANK.md; synonyms and lumps counted as in CHECK9-ROOTCAUSE.md Q6)
| pathway | check9 m/miss/x | rerun m/miss/x | steps with enzyme |
|---|---|---|---|
| GA PW123683 | 17/13/0 | 16/14/0 (+ duplicate KO row) | 9/9 -> 9/9 |
| carotenoid PW123846 | 13/28/1 | 13/28/1 | 2/3 -> 5/5 |
| flavonoid PW012881 | 7/35/5 | 7/35/3 | 4/15 -> 8/8 |
| spermidine PW000037 | 4/1/5 | 4/1/4 data; 3/2 in SBML and drawing | 10/10 -> 12/12 |
- GA status "fail" is only the PWML export required-field gate (not a deliverable); the server drew it.
- Fix checks: F21 holds, F22 holds (GID1 drawn with no-id note), F24 holds (GA 4 separate), F23 half (N1-acetylspermidine kept and APAO substrate right, but no acetylation step: SSAT dropped as an enzyme for having no external id), F25 untestable on spermidine (this extraction made no transports), F19 expanded nothing.

## Next, in order (for the PO to pick; none started)
1. dcAdoMet merged into SAM in the spermidine rerun (SAM species lists dcAdoMet as a synonym, SAMDC step drawn SAM -> SAM). New since check9; source of the synonym not traced. Check F23/F24 do not cause it (F23 only skips unions; probably the mapping synonym list).
2. SSAT dropped for no external id: some id gate before F22's switch still drops id-less enzymes (likely the audit gate at process_normalizer.py:5846 or rag_orchestration.py:794, both still on full identity rules per the F22 review).
3. Fix 7: F19 multi-output and unmatched-enzyme lumps (carotenoid), after the Dec 17 reset.
4. Follow-ups logged in ledger rows: location selector reject bug (gap_resolver.py:862), F23 thymidine/phospho-protein splits, F22 equivalence test tighter count, F14-F18.
5. PO flag decisions still open: CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT, RHEA_EXPANSION, ID_REJECT all off in code.

## Housekeeping
- Leftover worktree C:/t/oq/F25base (removal was denied for me and the coder): `git worktree remove --force C:/t/oq/F25base`.
- Fix worktrees C:/t/oq/F20..F25 are merged and can go when convenient.
- `git merge` in C:/t/oq/int fails with "stash failed"; merges were built with merge-tree + commit-tree + ff-only (memory note saved).
