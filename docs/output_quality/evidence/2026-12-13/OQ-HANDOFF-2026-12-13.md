# OQ handoff, 2026-12-13 (orchestrator)

Read this first, then `C:/t/oq/int/docs/output_quality/LEDGER.md` (rows F10-F19 and the log) and the end of `C:/t/vis-runs/status/OQ.md`.

## PO rules for this stretch
Everything in OQ-HANDOFF-2026-12-12.md still applies. In addition:
- **Weekly usage hard stop at 86%.** Check before every step with `bash C:/t/vis-runs/test-build/usage.sh` (one tiny local CLI call). It was 80% all day.
- **Team shape:** one Sonnet writer per fix and one Opus review, then merge. No loops, swarms, idle or polling agents.
- **Waiting:** use one background wait script per job or test, never repeated checks.
- **Full suite:** at most once per merge (`C:/t/vis-runs/scratch/oq/train/gate1213*.sh`; copy one and change the label and test list).
- **Context:** near 85%, stop at a clean point and write a handoff.

## Merged and pushed (oq/integration)
- F10 ("(+)" stays one molecule; split fixes) and F11 (possible steps; prompt line behind `T2PW_POSSIBLE_STEPS=1`): db1ff250.
- F12 (duplicate merge finished; `T2PW_CONSOLIDATION=1` is off in code): f18a1e0d.
- Ledger: 2f250448. That is the last pushed head.

## In flight
1. **F13, NCBI PMC full-text fallback** (map_ids.py `_europepmc_full_text`).
   - cbbb00ed got an Opus APPROVE. It is merged locally into int as 20a2118c, NOT pushed.
   - The gate failed: equivalence 2/3/1/2 and test_oq_F6_every_input 6. The recorded-HTTP replays meet 57 unrecorded NCBI calls.
   - The fix was sent to the F13 coder: gate the fallback on `T2PW_NCBI_FULLTEXT=1` (read at call time, off in code) in a new worktree C:/t/oq/F13 (branch oq/f13-flag from cbbb00ed).
   - The coder had already edited map_ids.py and test_f13 in C:/t/oq/train (uncommitted) before the redirect. Check what it did; don't lose F19.
   - Then: a short Opus delta review, merge that commit into int on top of 20a2118c, one gate run, push.
2. **F19, expand lumped steps from Rhea** (`T2PW_RHEA_EXPANSION`, off in code; needs `T2PW_RHEA_ANCHORING`).
   - Commit 034ec15e on oq/train-1 (325 lines).
   - Opus review is running.
   - Real offline result: carotenoid 4 -> 8 (PDS/ZDS/Z-ISO/CRTISO lump into 5 Rhea steps); flavonoid refused (C4H/4CL have no UniProt/EC); jasmonic acid refused (no_chain, not diagnosed).
   - No second database: sources.py has a no-KEGG policy (P-17), and no MetaCyc/BioCyc/Reactome client exists.
   - Drawing mark is hover text only; the SBML gets t2pw:provenance label="db".
   - Consolidation already skips steps with source_route, and a test covers an expanded chain.
   - After APPROVE: merge, one gate run, push.
3. **Test build:**
   - It is on C:/t/oq/F4 at 6f421d22 with CONSOLIDATION=1 and POSSIBLE_STEPS=1.
   - After F13 and F19 merge: move F4 to the new head, add `export T2PW_NCBI_FULLTEXT=1` and `export T2PW_RHEA_EXPANSION=1` to start.sh, then stop.sh and start.sh. The restart also resets the 50-submission rate limit.
   - Then run one background script: `runjobs.sh <list> <outdir>`, with the list holding JA, carotenoid, flavonoid, gibberellin, caffeine, spermidine/spermine, glutathione, BH4, shikimate. The lines are in test-build/check3.txt, more10.txt and rerun2.txt.
   - Compare with `table.sh dir=stem=PWID ...`, then read the step lists for the by-step counts. The compare script misses synonyms.

## PO decisions still open
- Production flags: CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT and RHEA_EXPANSION are all off in code.
- F19: should the drawing show added steps visibly, not only on hover? Expand flavonoid by enzyme name (needs a name-to-Rhea lookup)? The JA beta-oxidation is still lumped.
- KEGG is barred by P-17. MetaCyc/BioCyc needs a licence.
- Earlier questions in OQ-HANDOFF-2026-12-12.md (temp folders, old worktrees, irinotecan and artemisinin places).

## Bugs logged, not fixed
F14 (JA name mangled), F15 (GA abbreviations, lumping), F16 (merge keeps typo name), F17 (2-OG/BH4 co-substrate duplicates), F18 (brassinosteroid timeout).

## Slips today (logged)
`python -` with empty stdin, twice (me once, a coder once). `sed -i`, three times (on scratch scripts and in F12 round 1). All of it was reviewed after.

## UPDATE (supersedes "In flight" above)
- F13 (d669d90f, flag T2PW_NCBI_FULLTEXT) and F19 (5bcea686, flag T2PW_RHEA_EXPANSION) are both Opus APPROVE, merged and pushed. oq/integration is at 62d4cce6. The gate is green: SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84, focused 2080. The train worktree is clean and fast-forwarded.
- The test build was restarted at 62d4cce6 with CONSOLIDATION, POSSIBLE_STEPS, NCBI_FULLTEXT, RHEA_EXPANSION and anchoring all on.
- Running: the nine-job check (JA, gibberellin, carotenoid, flavonoid, caffeine, spermidine/spermine, glutathione, BH4, shikimate) goes into C:/t/vis-runs/check9, log C:/t/vis-runs/check9.log, one background script, no agents.
- When it finishes: run `bash table.sh check9=<stem>=<PWID> ...` (PW ids: JA PW122500, GA PW123683, carotenoid PW123846, flavonoid PW012881, caffeine PW000015, polyamines PW000037, glutathione PW000004, BH4 PW000140, shikimate PW012867). Read the step lists for by-step counts, post them, add a ledger log row, and update the F13 and F19 rows to merged.
- Usage 80%.

- check9 done, ledger pushed (F13/F19 merged, F20 logged). Test build up on 8811 at 62d4cce6, rate limit 500. No agents or jobs running.

## F20 diagnosis (Sonnet, read-only)
- **What "final_gate_report_missing" means:** it hides a strict-quarantine refusal (gate_reports.py:380; the report is only written under quarantine_ok in postpipeline.py:433). The web server gave these two jobs no drawing; the files in check9 came from the watcher's own fallback renderer.
- **Flavonoid (item 54):** a bug in F19. final_payload_expand.py:159 quarantines the expanded lumped step without a top-level `locked_reaction_id`, so strict_quarantine (_lock_id :2787, invariant :4341) counts an unaccounted lock and refuses the run. Fix: about 1 line, adding "locked_reaction_id": rx.get("locked_reaction_id") to that record. Next: one Sonnet writer, then one Opus review.
- **Gibberellin (item 52):** a real strict refusal. The protein GID1 has no UniProt/DrugBank id (unexportable_entity). PO call: should one unidentified protein refuse the whole run?
- **Optional, about 3 lines:** make the gate message show the quarantine reason instead of "report missing".
