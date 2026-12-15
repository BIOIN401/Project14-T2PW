# Output Quality track: ledger

Live state of every task. The orchestrator is the only writer. One row per task in the table, updated in place;
one appended line per event in the log below. Plan: `PLAN.md`. Briefs: `briefs/`.

States: `planned` → `dispatched` → `in review` → `changes` (back to the implementer) → `approved` → `merged`.
Also `blocked` (say on what) and `held` (finished but not merged, say why). No task is cut: the product owner wants all of them done.

Integration branch: `oq/integration`, cut from `webserver/refactor` @ `49329beb`.

## Tasks

| ID | Task | Wave | Model | Depends on | State | Branch | Head | Review | Notes |
|---|---|---|---|---|---|---|---|---|---|
| OQ-01 | Land VIS-46 (empty compartment glyphs) | 0 | Haiku | | merged | oq/OQ-01-vis46 | 3ee4a6a1 | VIS-46 Opus round 2 approve with notes (its own track) | suite green on 3ee4a6a1; merged into oq/integration as 915a42f9 |
| OQ-00a | Check kit: payload vs drawing vs SBML | 0 | Sonnet | | merged | oq/OQ-00a-check-kit | a7676026 | 1: CHANGES (3 blocking); 2: CHANGES; 3: CHANGES; 4: CHANGES; 5: APPROVE under ruling (c) (`evidence/OQ-00a/review-1..5.md`) | merged as 88b4e1d6; code 5d3f1801; focused `OQ-00a-r4` 89 passed; kit `oq-base15`/`16` byte-identical; every known defect caught on unchanged code. Score provisional (scored vs reference `a53b33d9`; merged reference differs and crashes `score()` at output_checks.py:1236, `target_step` a list) -> OQ-00c. Nits handed to OQ-00c: OQ-00c list item 7 marked not fixed but fixed; RESULT :210 "4 of 4" is 3 of 4; a molecule from another lumped-group member never counted wrongly added (even ATP/water). PLAN 8.8 second SBML reader -> OQ-70 if wanted. Kit at `C:/t/vis-runs/oqkit/` |
| OQ-00b | Reference answers for the four papers | 0 | Sonnet (PO 12-09) | | merged | oq/OQ-00b-reference | 1630d227 | Opus review stopped by `[bio]` safeguard; PO 12-10: Sonnet line. 1: CHANGES; 2: APPROVE; 3: APPROVE; 4: APPROVE (`evidence/OQ-00b/review-1..4.md`) | merged as 194fc7d1. Check PASS, negative 26/26. Open nits: RESULT item 12's reason for 10 tier-less urea regulation entries is not a real rule; 3 new aliases occur only in reference titles. RESULT §9: 4 PO questions (U4, S7, A9, T2). Writer slips: read PLAN §4; `python -c`; heredoc into python; `git checkout --` on reference files |
| OQ-02 | Stage seam (live and replay share one path) | 0 | Sonnet | | merged | oq/OQ-02-stage-seam | f4f399ae | 1: CHANGES (38e6a899); 2: APPROVE with 3 should-fix (f5718db0), closed at 8df82552; 3: APPROVE (8df82552), docs finding and nits open, owned by OQ-02b | merged as 84e889c9; boundary extended to `postpipeline.py` and `batch/driver.py::_add_common_artifacts` |
| OQ-10 | Transporter role survives mapping | A | Sonnet | | merged | oq/OQ-10-transporter-role | 16968fb5 | 1: APPROVE, nits 1-2 closed | merged as 7fc669f1; one stale test fails the same on the base (see log) |
| OQ-11 | Name index: no id match to an empty record | A | Sonnet | | merged | oq/OQ-11-name-index | 3e06bb07 | 1: APPROVE with 1 should-fix + nits (47805d53); closed at 718beb81; 2: APPROVE (96e90925), one older nit left open | biotin drawn as glycogen. Runner `OQ-11-f1`: new 8 passed; 6 existing tests fail the same with and without the change; merged as 1ad2cecc |
| OQ-12 | No "cell" default for places and states | A | Sonnet | | merged | oq/OQ-12b-fixtures | 7d1a00b6 | 2: APPROVE; 3 and its delta: APPROVE (`evidence/OQ-12/review-3.md`) | merged in batch 3 as `dda10e61`. Both replay fixtures re-recorded, second fixture added (default path now 21 tests), complexes lose the database placeholder species, replay 15 times faster. Follow-ups in OQ-79 |
| OQ-13 | Drawing: modifiers and transporters drawn | A | Sonnet | | merged | oq/OQ-13-drawing-modifiers | 3f4a6ff7 | 1: CHANGES (2 blocking, 09e52d5d); 2: CHANGES (1 blocking, 11dc6c73); 3: APPROVE (`evidence/OQ-13/review-3.md`) | `vision/diagram/__init__.py` ruled necessary and harmless by review 1; boundary extended to `sbml_layout._one` and `render.geometry` in round 3 |; boundary extension accepted in review 3: `diagram/__init__.py`, `generate.py`, `sbml_layout.py`; merged as 5b419e34 (docstring conflict with VIS-46 resolved, both texts kept) |
| OQ-14 | Abbreviations resolved to full names | A | Sonnet | | merged | oq/OQ-14-abbreviations | 76df40d3 | 1: CHANGES (2 blocking, 361a5c70); 2: CHANGES (`evidence/OQ-14/review-2.md`); 3: APPROVE (`evidence/OQ-14/review-3.md`) | cut from 7fc669f1, on top of OQ-10; `full_name_related` to be deleted |; merged as b8b80b41. Open: Stage 3 alias merge (`process_normalizer._merge_dicts_keep_existing`) drops the refused-id record when the full-name row comes first (follow-up); RESULT open question 2 for the PO |
| OQ-30 | Extraction: whole paper, new fields | A | Sonnet | OQ-12 | approved | oq/OQ-30-extraction | 071cc8b6 | 6: APPROVE and delta | 747 passed; records its own fixtures now that OQ-12 is in |
| OQ-75 | Words read by substring (`apply_audit_patch.py:1928`, `enzyme_cues.py:54`) | A | Sonnet | OQ-00c | review | oq/OQ-75-word-match | d8a79271 | 1: APPROVE | choice 31 being built in, then delta review |
| OQ-40 | Reaction anchoring and completion (Rhea) | B | Sonnet | OQ-02 | merged | oq/OQ-40-rhea-anchoring | 7706b86c | 1: CHANGES; 2: CHANGES; 3: APPROVE; 4: APPROVE; 5: APPROVE (`evidence/OQ-40/review-1..5.md`) | merged as 75913c78; code 484020c1; stage OFF by default, ON with `T2PW_RHEA_ANCHORING=1`. Replay: 54 reactions, 17 specific, 1 generic, 36 not anchored, 45 added participants, 0 wrong. Focused `oq40-h1` 61 passed; suite `oq40-s5` green. Handed on: test-strength nit (mol/memo tests need a third identical reaction; family first-reuse mutant untraced) -> OQ-41; PLAN 8.5/8.6 kit checks and "oqkit never sets the switch" -> OQ-00c; PAPER_ONLY view keeps db rows -> OQ-60; three wrong upstream ChEBI ids -> OQ-70. PO questions in RESULT (14, 16-19) |
| OQ-02b | Seam follow-up: review-3 docs finding and nits | 0 | Sonnet | OQ-02 | merged | oq/OQ-02b-seam-followup | 95c7c034 | 1: APPROVE (`evidence/OQ-02/review-oq02b-1.md`, 4 nits open) | cut from 84e889c9; must merge before OQ-40 merges |; rerun `oq02b-r2` on the clean tree: 505, golden 2/8/4/24, eq 8/14/6, pins 283; merged as 5dffc2ff |
| OQ-41 | Consolidate duplicate and lumped steps | B | Sonnet | OQ-40 | merged | oq/OQ-41b-enzyme-words | 74fec76d | enzyme-less rows 7 with deltas: APPROVE; enzyme words: APPROVE (`evidence/OQ-41/review-7.md`) | first part merged in batch 2 as e5a0d87a, enzyme-less rows and enzyme words in batch 4 as `541f951d`. Stage off by default until the wave gate. 1185 saved payloads: 16 folds in 8 payloads, none lost |
| OQ-20 | Output path gets its own keep rules | B | Sonnet | OQ-02 | merged | oq/OQ-20-output-rules | 213a06c1 | 1-4: CHANGES; 5: APPROVE (`evidence/OQ-20/review-1..5.md`, 4 nits open) | merged as e26813da; `test_vision_checks.py` fixture species id only (s_7 -> s_6), assertions unchanged |
| OQ-15 | Refused ids honoured on every fill path | A | Sonnet | OQ-14 | merged | oq/OQ-15-refused-ids | e6ed397d | 1: APPROVE | merged as bd23e239; post-merge `oq-int-m15`: 3 base failures only |
| OQ-16 | Stage-3 alias merge keeps refusals | A | Sonnet | OQ-15 | merged | oq/OQ-16-alias-merge | e62fc9bf | 1: CHANGES (1 blocking); 2: APPROVE (`evidence/OQ-16/review-2.md`) | merged as 93b0f967; outside-boundary should-fix -> OQ-19 |
| OQ-17 | `_paper_full_name` word-count rule | A | Sonnet | OQ-14 | held | oq/OQ-17-long-form | d63f795c | 1: APPROVE (`evidence/OQ-17/review-1.md`) | built as PO option (b) default; merge waits on the PO's answer to OQ-14 question 2 |
| OQ-18 | ChEBI cross-check (wrong PathBank ids) | A | Sonnet | | merged | oq/OQ-18-chebi-crosscheck | a5960bda | 3: APPROVE (`evidence/OQ-18/review-3.md`), 4 nits open | merged as c5db8d64; suite on the merge `INT-oq18-s1` as expected except SMOKE (481 passed, 1 failed, 29 errors, cause not known, output was cut); SMOKE rerun on the same commit `INT-oq18-smk2` 511 passed |
| OQ-18b | Right ChEBI id from the row's own KEGG reference; drop ids that are proven wrong | A | Sonnet | OQ-18 | changes | oq/OQ-18b-chebi-from-xref | 9cb0c2de | 1: CHANGES (install only when the judge says keep) | fixes queued; OQ-18c follows on the same branch |
| OQ-18c | Ids that could not be confirmed are shown as "id not confirmed" in drawing and SBML, without `bqbiol:is` | A | Sonnet | OQ-18b | planned | | | | stop and ask if more than 5 % of ids would be flagged |
| OQ-19 | Stage 6 keeps OQ-16's carried refusal notes | A | Sonnet | OQ-16 | merged | oq/OQ-19-stage6-refusal-notes | aaed0e48 | 1: APPROVE, 2 docs should-fix closed (`evidence/OQ-19/review-1.md`) | merged as 65eaf576; PO open question: same-key clash (default (a) accept). From OQ-16 review 2 finding 1: `map_ids.py:13017-13021` pops `mapping_meta.full_name`; name gate overwrites `rejected_mapped_ids` |
| OQ-50 | One model: identity, name, place | B | Sonnet | OQ-02, OQ-12, OQ-20 | merged | oq/OQ-50-merged2 | 1e162080 | 1 to 4: CHANGES; 5: APPROVE; 6 (merge): APPROVE (`evidence/OQ-50/review-6-merge.md`) | merged in batch 3 as `dda10e61`. Errors on the study kit: artemisinin 65 to 0, irinotecan 35 to 2, biotin 9 to 4, urea 23 to 18; on nine further pathways 113 to 32; drawing against SBML 0 differences on the study kit |
| OQ-76 | Follow-ups of OQ-50: cut tag, tissue places in the place check, place note on transporters, place captions over arrowheads | B | Sonnet | OQ-50 | merged | oq/OQ-76b-spine-captions | 93d17bc1 | all rounds: APPROVE (`evidence/OQ-76/`) | merged in batch 4 as `541f951d`, OQ-76b in batch 5 as `e0b7c16c`. OQ-76c (self-check false alarm on an unstated place, 2c5fd225) is written, not reviewed |
| OQ-77 | Every molecule and step that is not from the user's paper says so in drawing, legend, hover and SBML, with its source (A10) | B | Sonnet | OQ-50, F3 | dispatched | oq/OQ-77-added-labels | | | found by F3 review: the SBML called a molecule added from Rhea "paper" |
| OQ-78 | Every molecule the drawing shows is a species in the SBML (A6); one regulator entry per step | B | Sonnet | OQ-50 | dispatched | oq/OQ-78-link-ends | | | found by F6: Kir2.1 and 5-HT3A in sour taste. Choice 35 |
| OQ-79 | The database placeholder species never decides a pathway's species or places | A | Sonnet | OQ-12 | dispatched | oq/OQ-79-placeholder-species | | | found by the OQ-12 review; it reached the SBML |
| OQ-42 | Close compartment gaps (inferred transport) | C | Sonnet | OQ-41 | changes | oq/OQ-42-compartment-gaps | | 4: APPROVE with the stage off | round 7: conditions before the stage goes on, and the second SBML annotation on alternative enzymes (libSBML error 10404 with consolidation on) |
| OQ-43 | `Reaction.KEYS` carries direction and reversible | B | Sonnet | OQ-70 | merged | oq/OQ-43-reaction-keys | b39ccb24 | 1: APPROVE; 2: CHANGES; 3: APPROVE (`evidence/OQ-43/review-3.md`) | merged in batch 1 as ada7f5f7; 289 passed, 1 skipped. With OQ-72: an unquoted two-way arrow is written reversible, marked not stated |
| OQ-60 | Drawing shows everything the model holds | C | Sonnet | | merged | oq/OQ-60-drawing | 7f51caea | 2: APPROVE (`evidence/OQ-60/review-2.md`) | merged with OQ-61 as 93ea21e2 |
| OQ-70 | SBML says everything the drawing shows | C | Sonnet | | merged | oq/OQ-70b-agree | a0ab5d35 | OQ-70 3: APPROVE; OQ-70b 1: CHANGES (1 blocking); 2: APPROVE; delta: APPROVE (`evidence/OQ-70/`) | merged as 552cd269; suite `B70-fast` all expected (511; 2/8/4/24; 8/14/6; 461 + 1; 85) on the same tree; focused `B70-f4` 586 passed; kit `oq-70b2`: irinotecan errors 39 to 35, others equal |
| OQ-61 | Cycle drawn as a ring | C | Sonnet | OQ-60 | merged | oq/OQ-61-ring | 5909c5f7 | 1, 2, 3: APPROVE (`evidence/OQ-61/review-3.md`) | merged as 93ea21e2; suite on the merge `INT-oq61-s1` |
| OQ-62 | Spine layout: enzyme beside its own step, no line through a box | C | Sonnet | OQ-61 | held | oq/OQ-62-spine-neighbours | 939f56b6 | 1: APPROVE with 4 should-fix | done and tested (f1 786 passed, suite green); urea spine errors 3 to 0. Optional: first on the cut list |
| OQ-00c | Kit follow-ups: scorer and reference readers | B | Sonnet | | merged | oq/OQ-00c-kit-followups | f78be4fa | 1 to 6: CHANGES; 7: APPROVE | merged in batch 1 as ada7f5f7; suite `TR1` all expected, kit `TR1-kit` byte-identical to `oq00c-h` |
| OQ-71 | Transporter regulator and allosteric activation in the SBML | C | Sonnet | OQ-70, OQ-43 | merged | oq/OQ-71-regulator-annotation | 3e3c66a9 | 1: APPROVE with should-fix; 2, 3: rounds; 4: APPROVE on 61c67fa6 | merged in batch 1 as ada7f5f7 |
| F1 | Shown-quote gate (A4) | C | Sonnet | OQ-50 | changes | oq/F1-quote-gate | 12c93a40 | 4: APPROVE on 21fe82a1; two deltas on places: CHANGES (`evidence/F1/review-4.md`) | gate off is byte-identical. With the gate on, a place whose quote was removed was still called stated, then truly stated places were denied. Ruling: one answer per place for every reader (choice 36). Batch 5 |
| F2 | Source and id counter (A2, A3) | C | Sonnet | | merged | oq/F2-source-count | af556823 | 6 and 7: APPROVE (`evidence/F2/review-7.md`) | merged in batch 3 as `dda10e61`. Study kit: 44 of 205 elements without a source (37 of 189 with consolidation); a step's quote must name a main participant. About 12 true quotes are still counted as missing (safe direction), F7 takes them |
| F3 | Source router (A2, A8, A10) | C | Sonnet | F1, F2, OQ-70 | changes | oq/F3-core-a | 53147f51 | core-A 4: APPROVE with the switch off (`evidence/F3/core-a-review-4.md`) | core-A merged in batch 4 as `541f951d` with `T2PW_SOURCE_ROUTER` off; five blockers before it goes on are on oq/F3-core-a2. Core-B (lookups) and outer (other papers) are coded, not merged |
| F4 | Every input type through the web form (A1) | C | Sonnet | | merged | oq/F4-input-types | 12822b1a | 1 to 3: rounds; delta review: APPROVE (`evidence/F4/`) | merged in batch 2 as e5a0d87a. The web file set now has 84 tests, one case removed on purpose. Browser test and name-only run still to do |
| F7 | Own-paper sources: an exact sentence of the user's paper for every place, molecule and step that has none (A2) | C | Sonnet | F1, F2, OQ-50 | dispatched | oq/F7-own-paper-sources | 0cce8dbd | | coded, tests queued; also closes S1 to S3 of F2 review 7 |
| F8 | PWML output stays as on main (A13) | C | Sonnet | | dispatched | oq/F8-pwml-copy | | | measuring first |
| F9 | BUG, name-only jobs: paper choice. A job with only a pathway name takes a single paper, sometimes on the wrong organism, and does not try the next one when it fails | C | Sonnet | | planned | | | | PO 2026-12-12: log it, do not fix it yet. Seen on five jobs on the test build at faaa34ab: Anthocyanin (Arabidopsis) got a potato paper and Jasmonic acid (Arabidopsis) got a cotton paper, both ended scope_conflict; Heme got PMC13264790 (1 reaction) and Kynurenine PMC13495365 (4 reactions, 1 on the pathway); Leloir found no open full text. Entry point: resolve_name, src/t2pw/service/inputs.py |
| F10 | BUG: a molecule name with a plus sign, such as cis-(+)-12-oxophytodienoic acid, is read as two molecules and the final check then rejects the whole run | C | Sonnet | Opus | merged | 907fbdac | db1ff250 | SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84, focused 2000 | _CHARGE_PLUS_RE treats "(+)" as a sign; _split_composite splits only at separator pluses with a full fallback (4 Opus rounds: e5a53e1b, 18983323, 2cc4eb72, aa3bd5b7). Changed on purpose: "NAD+ + H+" now keeps the charges. Jasmonic acid rerun pending |
| F11 | Possible-but-unclear steps: stage 1 may mark certainty "possible"; drawn dashed with a legend entry; left out of the SBML with a t2pw:omission row | C | Sonnet | Opus | merged, flag OFF | 907fbdac | db1ff250 | as F10 | The prompt line is behind T2PW_POSSIBLE_STEPS=1 so the recorded-LLM equivalence replays still match (the first merge f88cae8b failed eq 6/7/5/5 and F6 6 on the prompt change). PO to decide when it goes on; the test build has it on. The ABA neoxanthin -> 9-cis-neoxanthin step was never emitted by the model (not dropped by any gate) |
| F12 | Duplicate steps (catecholamines 9 for 4, heme 15 for 10) | C | Sonnet | Opus | merged, switch OFF in code | 32fb5f6d | f18a1e0d | SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84, focused 2017 | Consolidation finished: side participants (PLP, Fe2+, ascorbate, fumarate, O2) compared by one key per molecule and never on opposite sides; levulunic spelling; only the known intermembrane-space phrases share a place key; router steps skipped (B5); OQ-42 3eb123f9 annotation hunk. B1-B4 belong to the source router, not taken. 3 Opus rounds. Offline: heme 16 -> 12, catecholamines 10 -> 6. On in the test build via T2PW_CONSOLIDATION=1; PO sets the production flag. Note: a bare "IMS" is read as mitochondrial |
| F13 | PMID jobs read full text only from Europe PMC; NCBI PMC fallback added | C | Sonnet | Opus | merged, flag OFF | d669d90f | 62d4cce6 | SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84, focused 2080 | NCBI efetch db=pmc fallback when Europe PMC errors, times out or gives no text; only a reply with <body> counts. Behind T2PW_NCBI_FULLTEXT=1 (the recorded-HTTP replays met 57 unrecorded calls). check9: the 5 papers that had no text before (caffeine, polyamines, glutathione, BH4, shikimate) all pass |
| F14 | BUG: jasmonic acid name still mangled as "cis-( + 12-oxo-phytodienoic acid" in one step (the run now passes the gate) | C | | | logged | | | | check3 item 12 (PMID 30150593). LOX/AOS/AOC still lumped into one step; 0/19 PathBank steps matched by name. Not fixed tonight |
| F15 | BUG: gibberellin abbreviations stay as "GA 9", "GA 12" and two steps end in a bare "GA"; multi-step oxidations lumped (kaurene -> kaurenoic acid is 3 PathBank steps) | C | | | logged | | | | more10 item 22 (PMID 32652020): 9 reactions vs PathBank 30, 2 matched by name (the compare script misses GA n = gibberellin An). Not fixed tonight |
| F16 | BUG: F12 merge keeps the paper's typo as the molecule name (heme "5-aminolevulunic acid" replaces the correctly spelled copy) | C | | | logged | | | | f12check heme (item 34): steps are the same as yesterday (10/21 by identity), but the shown name is the typo and the compare script matches 8. Fix: prefer the spelling not mapped by the variant table. Not fixed tonight |
| F17 | BUG: duplicates left with consolidation on: copies that differ by 2-oxoglutarate/CO2/succinate (carnitine TMLH x2, BBOX x3) or by BH4/O2 (catecholamines tyrosine hydroxylase x2) | C | | | logged | | | | more10 carnitine and rerun2 catecholamines. These co-substrates are not on the F12 side list. Not fixed tonight |
| F18 | BUG: brassinosteroid job (PMID 38816993, Arabidopsis) times out twice, wrapper exit 124, no result | C | | | logged | | | | more10 items 21 and 45. Not investigated |
| F19 | BUG: lumped steps and a protein as a molecule: carotenoid PDS/ZDS/Z-ISO/CRTISO in one step and PHYA "transported"; flavonoid C4H+4CL in one step and "dihydroflavonols" as a class | C | | | logged | | | | rerun2 items 43, 44 (PMIDs 33530294, 43092238): 4/41 and 5/42 reactions. Not fixed tonight |
| F19b | Expand lumped steps into Rhea's own steps | C | Sonnet | Opus | merged, flag OFF | 5bcea686 | 62d4cce6 | as F13 | T2PW_RHEA_EXPANSION=1 (needs anchoring). Offline: carotenoid desaturation lump expands into 5 Rhea steps. Live check9: no expansion on JA, GA, carotenoid or flavonoid (C4H/4CL lack UniProt/EC; JA no_chain; carotenoid extracted differently this time). Added from Rhea marks show on polyamines 26, glutathione 18, BH4 14, shikimate 7. No second database: sources.py P-17 bars KEGG; no MetaCyc/BioCyc/Reactome client. Drawing mark is hover text only |
| F20 | F19 quarantine record lacked locked_reaction_id, so strict quarantine refused flavonoid as unaccounted_locked_reactions:1 | C | Sonnet | Opus | merged | 6d4b4910 | 3b3788d1 | 1: APPROVE (C:/t/vis-runs/status/F20-review.md) | 1 line in service/final_payload_expand.py:160. Replay of item 54: unaccounted 1 -> 0, the only refusal reason. Diagnosis C:/t/vis-runs/status/CHECK9-ROOTCAUSE.md |
| F21 | Enzymes dropped by the protein/complex name clash (ambiguous_entity_type) in 6 of 9 check9 runs | C | Sonnet | Opus | merged | 8592adeb | 0da21744 | 1: CHANGES (next strict gate still refused the shared name; tests too narrow; crash on malformed rows); 2: APPROVE | Cause: PathBank one-component complexes named like their protein (map_ids.py:8921). Fix: strict_quarantine renames them to X complex before the registry. Item 54: enzyme slots 4 -> 16 of 16, final gate passes |
| F22 | Missing UniProt/DrugBank id or species refused runs (PWML-only rule); gate said final_gate_report_missing | C | Sonnet | Opus | merged | e77c49e2 | a9d8506b | 1: CHANGES (equivalence test); 2: APPROVE (C:/t/vis-runs/status/F22-review.md) | service/pathway.py _drive sets pwml_strict_db False for web and batch (Streamlit keeps True); final gate takes require_db_identity; F5 no_database_id note shown. Gate message now names the quarantine reason. Item 52: GID1 kept, proteins 23 -> 28, interactions 17 -> 24. Equivalence test edited to assert the intended split. Open: audit round 1 still sees missing-id errors (process_normalizer.py:5846, rag_orchestration.py:794); AppTest engine keeps strict |
| F23 | SAME_AS merged different molecules (spermidine vs N1-acetylspermidine: wrong APAO substrate, acetylation step lost) | C | Sonnet | Opus | merged | 4f7ad799 | 0a6252e4 | 1: CHANGES (containment split real synonyms; isomers still collapsed); 2: APPROVE | process_normalizer _same_as_verdict: skip a union when the names sit on opposite sides of one reaction or differ by a listed substituent, unless same name or shared id. 175 real pairs: 3 skipped, 172 kept. Follow-ups: thymidine/deoxythymidine and AMPK/phospho-AMPK would split; a third SAME_AS row can re-chain |
| F24 | GA 1, GA 4 and GA shared KEGG C11484, so the SBML drew GA9 -> GA4 as GA9 -> GA1 | C | Sonnet | Opus | merged, (a) flag OFF | 818a5a80 | ca6d410b | 1: APPROVE; gate failed (unrecorded replays); 2: APPROVE | (a) gap_resolver honours the selector explicit reject (-1) only with T2PW_ID_REJECT=1 (off in code; on, it broke recorded replays: 5-HT3 receptor lookup). Base had given wrong ids this way: CO 2 -> carbon monoxide, Fe 2 -> ferricytochrome c. (b) drawing_model never merges numbered names (GA 1 vs GA 4) on a shared id, always on. Follow-ups: location selector has the same reject bug (gap_resolver.py:862); Mg vs Mg2+ would stay apart |
| F25 | Transports withheld for a PWML-only reason vanished from drawing and SBML (spermidine: putrescine efflux, arginine uptake) | C | Sonnet | Opus | merged | 68e0342d | b82f6f68 | 1: CHANGES (unknown-state transporter drawn as inferred with a false reason; unknown side unreported; faked test entry); 2: CHANGES (not-stated box drawn without its label); 3: APPROVE | PO approved 2026-12-13. strict_quarantine keeps them when strict_db is False; drawing_model marks an unknown place not_stated and lists it in report transport_states_unknown; model_vs_drawing warns; render.py draws the labelled not-stated box; SBML t2pw:placeBasis not_stated. Web runs still write pathway.pwml without them (PWML not a deliverable) |
| F26 | validate_post_remap still refused an id-less generated-wrapper component protein (F22 gap; abscisic acid, UGT71B7) | C | Sonnet | Opus | merged | 0b0f47e5 | e799acf5 | 1: APPROVE | stage_contracts.validate_post_remap gets strict_db (default True), passed at postpipeline.py:1435; when False skips only the wrapper-component missing-species and missing-identity checks. Stub in test_streamlit_stage2_orchestration.py widened to **_kw |
| F27 | Two spellings of one compound refused the run (AMBIGUOUS_RENAME_TARGET; catecholamines, 2-ketoglutarate vs alpha-ketoglutarate) | C | Sonnet | Opus | merged | 34600e65 | cb7e97ea | 1: APPROVE | prefreeze_resolution._reject_ambiguous_renames skips the raise when _proven_same_entity proves one PathBank compound; existing consolidation merges rows. Note: an unreferenced proven pair can reach the IR as two rows, second spelling dropped. 5 prefreeze test failures (runs_verify fixtures, frame-trace pins) predate this, same on 8fb3cd6f |
| F28 | Name-only runs picked papers that only mention the pathway (full-text search) | C | Sonnet | Opus | merged | b6b11585 | 4b8bfd2e | 1: APPROVE | rag/acquire: pathway-name term TITLE_ABS (Europe PMC) and [tiab] (NCBI); Crossref and Semantic Scholar unchanged. No review preference, no zero-hit fallback (a long exact name may now find no paper). Paper-mode name term narrows too |
| OQ-72 | Arrowheads for two-way and backward steps, self-check sees them, SBML direction agrees | C | Sonnet | OQ-70, OQ-71 | merged | oq/OQ-72-arrowheads | bf54b739 | 4 with addendum: APPROVE (`evidence/OQ-72/`) | merged in batch 3 as `dda10e61` |
| OQ-74 | Passive links ("inhibited by") are drawn from the wrong end; one fail-closed sign function for drawing, SBML and SBO | C | Sonnet | OQ-72 | dispatched | oq/OQ-74-passive-links | | | found while reviewing OQ-71 |
| OQ-73 | Biotin shown as "glycogen" with biotin ids | C | Sonnet | | closed | | | | not reproducible since OQ-11 (9bcc7571); only in saved files from before it; a fresh run clears it |
| F5 | Visible flag for items without an id (A3) | C | Sonnet | OQ-70 | merged | oq/F5-no-id-flag | b79ba764 | 3: APPROVE (`evidence/F5/review-3.md`) | merged as 00e93b99; suite `INT-f5` all expected on the same tree; focused `OQ-F5-t4` 161 passed; 25 of 25 items without an id flagged in drawing and SBML, 0 false flags |
| F6 | Every input ends in our drawing and the SBML of the same data | C | Sonnet | F4 | merged | oq/F6-sbml-for-every-input | 8b502c2b | 1: CHANGES; 2: one blocker, closed, APPROVE (`evidence/F6/review-2.md`) | merged in batch 5 as `e0b7c16c`. The result page shows our drawing; a pathway without any supported step gets no file and a plain reason. Hold-outs for OQ-78 and OQ-76c stay until those land; notes N3 to N5 open |
| OQ-80 | Four live runs and the final output set | D | Haiku | all merged | planned | | | | |
| OQ-81 | Independent assessment | D | Opus | OQ-80 | planned | | | | |
| OQ-82 | Morning report | D | orchestrator | OQ-81 | planned | | | | |

## Acceptance numbers

Filled by the orchestrator from the kit's `summary.md`, one row per label (`oq-base` first).

| Label | Tree | Pathway | Payload vs drawing | Drawing vs SBML | Wrong additions | Reference steps found | Known defects still caught |
|---|---|---|---|---|---|---|---|

## Log

Appended, newest last: `<time> <ID> <event> <sha or path>`.

- 2026-12-08 track opened by the product owner in chat (decisions D-OQ1 to D-OQ4 in `PLAN.md`). Plan, rules,
  orchestrator prompt and briefs written. Nothing dispatched.
- 2026-12-08 night, Step 0: track documents committed on `webserver/refactor` as `2ab0f09a`; `oq/integration` cut
  from that commit (not from `49329beb` as the header above says: `2ab0f09a` is `49329beb` plus the docs).
  Machine after the PO's reboot: 19.4 GB free, no heavy lock, no stray python. Server on :8800 down, left alone.
- 2026-12-08 night, OQ-01: `vis/vis46-empty-comp-glyphs-1205` @ `fbc4f785` merged `--no-ff` into `oq/OQ-01-vis46`
  as `3ee4a6a1`, clean. Suite dispatched to a Haiku runner.
- 2026-12-08 night, dispatched from `2ab0f09a`: OQ-00a, OQ-02, OQ-10, OQ-13, OQ-30 (Sonnet), OQ-00b (Opus).
  OQ-11, OQ-12, OQ-14 wait for a worker slot (cap: five code workers).
- 2026-12-08 22:24 OQ-00b blocked. The Opus agent was terminated by the model's safeguards ("flagged ...
  biology-research-adjacent work", details `[bio]`, request `req_011ChqWpY3E7vbawoNPHAbzD`) while reading the
  Rhea helpers. Worktree clean, nothing written. The orchestrator did not retry on another model and did not
  write the reference itself: a guardrail is not routed around. PO decision needed (retry on Opus in a new
  session, allow another model, or supply the reference). Consequence until then: no reference score.
- 2026-12-08 22:29 OQ-01 suite green on `3ee4a6a1`: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 456
  passed 1 skipped, web 85, every `EXIT_*=0`, `BW_EXIT=0`, 0 survivors. Checked in the log by the orchestrator.
  Merged into `oq/integration` as `915a42f9`. These counts are the track's baseline for every wave gate.
- 2026-12-08 about 22:40 OQ-02 `38e6a899`: runner `OQ-02-f1` 491 focused passed, golden 2/8/4/24 passed. Opus review 1:
  CHANGES. Blocking: the idempotence helper checked each stage twice, not the list twice (reproduced on real
  biotin and urea_cycle payloads). Should-fix: the live ctx differs from the kit's; stage reports are never
  persisted; a resolver error wipes the whole final-payload layer. Sent back to the same worker; boundary
  extended to `service/postpipeline.py` (one call site) for the report.
- 2026-12-08 about 22:38 OQ-12 dispatched from `ab1d9130`; OQ-11 dispatched from `ab1d9130`.
- 2026-12-08 about 22:45 OQ-10 `e56294b5`: Opus review 1 APPROVE with three nits. Runner `OQ-10-f1`: 315 passed, 1 failed;
  the failure (`test_stage2_mapping_boundary.py::test_compatibility_default_keeps_stage6_structural_cleanup`)
  fails identically on the base `ab1d9130`. Scout (read only): stale since `74d6ecb7` (ORCH-792), which made the
  pruner keep a protein a process names; not in any standing suite; open item, not this track's change.
- 2026-12-08 about 22:50 OQ-10 nits 1 and 2 closed (`a012fba4`, `16968fb5`; new test file 4 passed); nit 3 is outside the
  boundary and recorded in `results/OQ-10.md` as an open question. Merged into `oq/integration` as `7fc669f1`.
  OQ-14 cut from `7fc669f1` and dispatched.
- 2026-12-08 about 22:51 OQ-02 round 2 at `f5718db0`: runner `OQ-02-f2` and a fresh Opus reviewer dispatched.
- 2026-12-08 about 22:53 OQ-13 reported at `09e52d5d`: runner `OQ-13-f1` and Opus review 1 dispatched. Worker reports
  showcase crossings 29 to 40 (regulation links now drawn) and one edited existing assertion; reviewer decides.
- 2026-12-08 about 23:00 OQ-13 `09e52d5d`: runner `OQ-13-f1` green (new 13, vision 456 passed 1 skipped, SBML 10, vis 149,
  web 85; 0 survivors). Opus review 1: CHANGES. Blocking: (1) the named list of modifiers not drawn never reaches the SVG
  metadata; (2) a modifier that resolves to an element collection is neither drawn nor listed. Reviewer measured like
  for like (views with the links): lipid-a 14 to 14, ent-item6 4 to 4, irinotecan 7 to 7, urea_cycle 6 to 8 (2 new
  modifier links), enterobactin 9 to 11 (style chooser now scores the shown view), biotin 2 to 0, artemisinin 0 to 0;
  no blocking regression. Open PO question: the code counts every toggle link against 12, D-OQ3 names activation and
  inhibition only (no checked pathway hits the difference); the stricter rule is kept and recorded. Sent back to the
  same worker with the boundary extended to `vision/diagram/__init__.py` and one line in `vision/generate.py`.
- 2026-12-08 about 23:02 OQ-02 `f5718db0`: runner `OQ-02-f2` green (focused 500, persist 3, c052 13, golden 2/8/4/24,
  equivalence 8/14/6; 0 survivors). Opus review 2: APPROVE, no blocking finding, three should-fix that must close before
  any stage is registered: (a) stage reports reach `state` but never a run file; (b) the stage rollback decides after
  the resolver has already changed the payload (one extra resolver call and a false record; output still right);
  (c) `offline` in the stage context disagrees with the LLM gate. Not merged with findings open: round 3 with the same
  worker, boundary extended to `batch/driver.py::_add_common_artifacts`. OQ-40 waits for it.
- 2026-12-08 about 23:01 OQ-11 reported at `47805d53` (code `9bcc7571`), diff inside the boundary. Worker: the
  biotin to glycogen rename is gone, the six urea_cycle renames are unchanged. Runner `OQ-11-f1`: new file 8 passed,
  c052 13 passed, 15 existing files 293 passed 6 failed on the change AND 293 passed 6 failed on `3dd2a394` without it
  (same six ids: four in `test_compound_resolution_extraction.py`, one in `test_prefreeze_third_export_seam.py`, one in
  `test_eval_v2_metrics.py`); 0 survivors. Those six are failing on the base before this track touched them: open item.
  Opus review 1 running.
- 2026-12-08 about 23:05 six code workers are active for a short time (OQ-00a, OQ-12, OQ-14, OQ-30 and the two fix
  rounds OQ-02, OQ-13), one over the cap of five; three of them are only waiting on the test queue. No new worker
  starts until the count is four or lower.
- 2026-12-08 about 23:10 OQ-11 `47805d53`: Opus review 1 APPROVE, no blocking finding. One should-fix (each refused
  lookup is recorded once per resolution pass, so two or three times per run; names stay right) and nits (refusals kept
  on a shared cached object; two wrong lines in the RESULT doc). Reviewer confirmed the six already-failing tests hide
  no change of this diff (87 drifted golden digests byte-identical with and without it) and that all 156 index entries
  of the committed file resolve to their own record. Not merged with findings open: fix round sent to the same worker
  at about 23:18, when a worker slot was free.
- 2026-12-08 about 23:10 scout (read only) on the six tests that fail on the unchanged base: (1) the `_first_nonempty`
  copy in `pwml/compound_resolution.py:135-141` lacks the VIS-18 guard `pwml/ir.py:388-391` got in `80106dce`: a real
  drift between two copies of one helper; (2) golden digests pinned 2026-10-19 moved after VIS-18/19/22, breaker not
  isolated; (3, 4) 23 committed legs under `runs_verify/` are in neither GOLDEN nor EXCLUDED; (5) the prefreeze-order
  test sees `build_pwml_ir` first, probably from the quarantine gate (ORCH-773), chain not fully confirmed;
  (6) `vision/bench.py` and `vision/extend/pathbank.py` import `eval_v2`. None is in SMOKE or suite2. Open items.
- 2026-12-08 about 23:10 OQ-00a reported at `49deec4d` (code `1ae564eb`): new files only, inside the boundary. Kit at
  `C:/t/vis-runs/oqkit/`. `oq-base` on unchanged code: the worker's table shows every known defect of the brief
  caught; two runs byte-identical. Not expected by the plan: 57 drawing-vs-SBML place errors on artemisinin. Runner
  `OQ-00a-f1` and Opus review 1 dispatched; the reviewer verifies findings by hand against the files.
- 2026-12-08 about 23:17 OQ-12 reported at `0fae29f4` (code `044a46fa`), PARTLY done by its own account: the marker is
  not written on `__auto_state__` rows because doing so moves the payload hash on 17 legs of the golden-seam test
  `test_c011_freeze_seam_golden_equivalence.py` (7 allowed); reverted, test untouched. It also changed `pwml/ir.py`,
  outside the boundary, and edited one assertion in `tests/test_gap_resolver_lineage.py`. Runner `OQ-12-r1` and Opus
  review 1 dispatched; the reviewer rules on all three.
- 2026-12-08 about 23:25 PAUSE: every subagent call failed with the account's 5-hour usage limit ("resets 11:30pm
  America/Edmonton" = 06:30 UTC = 00:30 machine clock). Cut off mid-work, work saved, to be resumed with SendMessage
  after the reset: workers OQ-02 (round 3), OQ-11 (fix round), OQ-14, OQ-30; the OQ-12 reviewer; the OQ-12 and
  OQ-00a runners (their logs are complete, so they are not resumed). Heavy lock free, no job running, nothing merged
  in a half state. OQ-30's tree is in an experiment state (`keep_transporter_role` flipped) until its worker restores it.
- 2026-12-08 about 23:28 OQ-13 fix round done at `11dc6c73` (code `7e9a1ede`): undrawn-modifier list now in the SVG
  metadata; a modifier of a type the renderer cannot draw goes to that list with a reason; `drawing_model` takes the
  drawable types from `render.KIND`. Worker's run `oq13-r2`: new 16, vision 456 passed 1 skipped, SBML 10, vis 149,
  web 85, 0 survivors; study and showcase numbers unchanged against round 1. Review 2 waits for the reset.
- 2026-12-08 about 23:26 OQ-00a `49deec4d`: runner `OQ-00a-f1` green (new 32, vision 456 passed 1 skipped, fatal ruff
  clean, 0 survivors). Opus review 1: CHANGES. Reviewer checked base-run errors by hand against the files:
  drawing_vs_sbml 12 checked 0 wrong (artemisinin's 57 are real, one cause, PLAN F10), duplicate_step 10/0,
  place_gap 9 checked 2 wrong, names 8 checked 3 wrong, place_label 4 checked 2 wrong. Blocking: (1) the
  payload-vs-drawing check trusts the renderer's report and misses undrawn activators and inhibitors (urea SIRT5
  complex, galectin-12 complex); (2) the reference score counts a step that was never completed as OK and cannot see
  wrong additions when the reference list is empty; (3) a re-run into an existing label can show the previous run's
  numbers for a pathway that now raises. Fix list goes to the worker after the reset.
- 2026-12-08 about 23:23 OQ-12 `0fae29f4`: runner `OQ-12-r1`: new 9, lineage 14, focused 399, golden 2/8/4/24 and
  c052 13 passed; the 15-file `ir.py` set 293 passed 6 failed (the same six ids as the base); EQUIVALENCE FAILS:
  `test_equivalence_run_pathway.py` 7 passed 1 failed, `test_equivalence_app_vs_service.py` 9 passed 5 failed,
  `test_equivalence_default_path.py` 4 passed 2 failed (baseline 8/14/6). The replayed run asks 11 LLM/HTTP calls the
  recorded run never made and the PWML bytes differ. The worker had not run these files. Not mergeable as it is.
- 2026-12-08 about 23:17 OQ-14 (interim, uncommitted): its own runs: new 9 passed; 8 existing files 235 passed
  1 failed (the known stale `test_stage2_mapping_boundary` test). It created a detached worktree `C:/t/bt/oq14-base`
  for a base run (rule slip; to be removed).
- 2026-12-09 00:32 usage limit reset; resumed with SendMessage: workers OQ-02, OQ-11, OQ-14, OQ-30 and the OQ-12
  reviewer (told about the equivalence failures). OQ-13 review 2 (fresh Opus) dispatched on `09e52d5d..11dc6c73`.
  OQ-00a review-1 fix list (3 blocking, 6 should-fix, nits) sent to its worker.
- 2026-12-09 00:34 OQ-02 round 3 reported at `8df82552` (code `342673fd`): stage reports written to
  `final_payload_fill_report.json` only when a stage ran or a rollback key is present (no new file with `STAGES`
  empty); stale key cleared at the start of the post-pipeline step; rollback decided before the first resolver call;
  `offline` follows the LLM gate. Worker's run `oq02-r3` + `oq02-r3b`: golden 2/8/4/24, equivalence 8/14/6, nine
  artifact-set pin files passed unedited, seam file 29 passed after it removed one assertion of its own new test
  (reviewer asked to rule on that). Runner `OQ-02-f3` and fresh Opus review 3 dispatched.
- 2026-12-09 00:34 OQ-11 fix round reported at `96e90925` (code `718beb81`): one refusal entry per refused identifier;
  refusals returned to the caller, nothing kept on the cached index; RESULT doc corrected (6 of 162 index entries).
  Worker's run `oq11-r1` on `718beb81`: new 9, c052 13, 15-file set 293 passed with the same six base failures;
  replay unchanged (biotin 1 to 0, urea_cycle 6 to 6). Fresh Opus review 2 dispatched; no separate runner for this
  small delta: the reviewer checks the log against the committed code.
- 2026-12-09 00:41 OQ-11 `96e90925`: fresh Opus review 2 APPROVE; fix round verified (one entry per refused identifier,
  nothing kept on the cached index, guard comparisons unchanged on 20 probes, golden digests byte-identical to the
  base). One nit older than the task and outside the delta (`_hmdb_variants` assumes an "HMDB" prefix; not reachable
  on today's data) left open and carried to OQ-50. Verdict and merge record committed on the branch (`3e06bb07`).
  Merged `--no-ff` into `oq/integration` as `1ad2cecc`.
- 2026-12-09 00:39 OQ-14 reported at `361a5c70` (code `09bf5cbf`), diff inside the boundary. Its queue run: new 9
  passed (5 fail on the base), golden 2/8/4/24, equivalence 8/14/6, eight existing mapping files 235 passed and the
  one known stale failure. Deliberate deviation from the brief (`full_name_related`, keeps Pi to Phosphate) with a
  leak the worker names itself. Rule slip: a temporary detached worktree, removed. Opus review 1 dispatched; no
  separate runner (the worker's log covers every gate file).
- 2026-12-09 00:46 OQ-02 `8df82552`: runner `OQ-02-f3` all green (focused 504, persist 11, c052 13, golden 2/8/4/24,
  equivalence 8/14/6, seven artifact-set pin files 283, fatal ruff clean, 0 survivors). Fresh Opus review 3: APPROVE,
  "safe to register the first real stage on: YES". Open after it: one should-fix that is documentation only (the
  module docstring must tell a stage author about the resolver rollback, live-versus-replay input and how tests
  register a stage), one nit in code (the report is lost when the last resolver call refuses), one weak test, two doc
  lines; and the OQ-40 brief contradicts the seam's ctx contract (corrected in the OQ-40 dispatch). The reviewer ruled
  the assertion the worker removed from its own new test was wrong, not a defect.
- 2026-12-09 00:47 OQ-02 merged `--no-ff` into `oq/integration` as `84e889c9` (verdict and merge record on the branch,
  `f4f399ae`). Decision recorded: merged on the APPROVE with the documentation finding and three nits still open, so
  that OQ-40 can be cut from the integration branch as its brief requires; they are owned by follow-up OQ-02b
  (`oq/OQ-02b-seam-followup`, cut from `84e889c9`, same worker, own review) and OQ-40 does not merge before OQ-02b.
- 2026-12-09 00:48 OQ-40 dispatched (Sonnet, high effort) from `84e889c9` in `C:/t/oq/OQ-40`. Corrections to its
  brief given in the dispatch: the seam's ctx contract wins over brief lines 73-75 and 97; no LLM call in this task;
  the resolver must accept the stage's output on the four study runs; with no reference answers (OQ-00b blocked)
  every added participant is listed line by line in `evidence/OQ-40/additions.md` for the reviewer.
- 2026-12-09 00:57 OQ-12 review 1 (Opus): CHANGES, verdict `evidence/OQ-12/review-1.md` on the branch. Blocking 1:
  `gap_resolver._collect_stage3_issues` now flags a state that has a tissue or a cell type but no location, which
  starts the enrichment agent where the base never called it (8 of the 11 replay misses). Blocking 2: after that fix
  3 replay misses remain (round-2 audit requests on the sour-taste fixture) and they follow from the brief's required
  behaviour itself, so no code change can keep the recorded requests; the fixture has to be recorded again.
  Rulings: `pwml/ir.py` change accepted (boundary extended); no marker on `__auto_state__` (option b); the edited
  assertion in `test_gap_resolver_lineage.py` accepted. Fix list sent to the worker; it must not re-record and must
  not edit an equivalence test, fixture or the harness, and reports the exact remaining red per file, including
  `test_equivalence_second_fixture.py`, which no one had run.
- 2026-12-09 00:57 OQ-30 worker reported: head `edf70c9a` (code `79535e63`), 14 files, tree clean. Focused 422,
  SMOKE 511, golden 2/8/4/24, vision 456 + 1 skipped, web 85. NOT reviewable yet: (1) 0 of its LLM budget used, because
  its worktree has no settings file, so no before/after on a real model exists; (2) equivalence 6/7/5 FAILED of
  8/14/6, by three causes that are each the task's deliverable (new Stage 1 prompt; kept transporter role changes the
  Stage 2 request; farnesol is one chunk now, was two). An offline re-key is not sound for it: every later request
  embeds the new Stage 1 answer. Both fixtures need a live recording (about 19 + 26 LLM calls plus HTTP and DB).
  Two existing tests edited outside the boundary (prompt pin, `SNAPSHOT["CHUNK_SIZE"]`), both listed with old and
  new assertion. Fields no later stage reads yet, to carry into later dispatches: `reversible` is in the duplicate
  signature of `final_payload_merge._merge_reactions` (line 545; sequence with OQ-41) and missing from
  `clean_model/model.py::Reaction.KEYS` (so `sbml.py::_direction` never sees it); `stated_stoichiometry` has no
  reader (`Ref.from_raw` labels numbers "default"/"inferred", `sbml.py:669` wants "paper");
  `pathway_context.default_biological_state` and `mentioned_not_placed` have no reader;
  `stage_one_ensemble._REFERENCE_FIELDS` does not list the new keys.
- 2026-12-09 00:57 DECISION NEEDED FROM THE PO, recorded in the status file: a live re-record of the two equivalence
  fixtures (`sour_taste_v2_strict.json.gz`, `farnesol_research.json.gz`; two full pipeline runs, about 45 LLM calls
  on the configured model). The rules allow LLM calls only where a brief says so (OQ-30 Stage 1 only, OQ-80 live
  runs), so the orchestrator does not start it. Until the answer: OQ-12 and OQ-30 are fixed, reviewed and held
  unmerged; no task is merged with red equivalence tests.
- 2026-12-09 00:57 OQ-13 review 2 (Opus): CHANGES, verdict `evidence/OQ-13/review-2.md`. Both review-1 findings
  resolved. New blocking finding: the regulation lines now drawn onto a step never reach the SBML layout
  (`sbml_layout._one` builds reference glyphs only from sub/prod/cat/xin/xout edges), so on urea r_12 and r_16 the
  drawing shows a line the SBML layout does not. Should-fix: `icls` reads "inactivator" as an activator. Also: the
  worker's round-2 log ran on a dirty tree before the commit. Fix round 3 sent to the worker with the boundary
  extended to `sbml_layout._one` and `render.geometry`; its last run must be on the last code commit.
- 2026-12-09 00:57 OQ-14 review 1 (Opus): CHANGES, verdict `evidence/OQ-14/review-1.md`. Blocking 1: the worker's
  own addition `full_name_related` keeps 29 of 51 probed wrong-molecule pairs (carbamoyl phosphate -> Phosphate,
  acetyl coenzyme A -> Coenzyme A) and buys nothing on the four study runs: delete it. Blocking 2: a refusal never
  writes `rejected_mapped_ids`, so pre-freeze resolution restores the refused id for an abbreviation longer than
  four characters. Should-fix: the strength-2 gap stated and pinned; the refusal note lost on rename
  (`map_ids.py:13006`); the RESULT doc is wrong about artemisinin id 40648 (it comes from the top-candidate fallback
  at `compound_resolution.py:123-141`, stamped `legacy_pathwhiz_id_unverified`, not from a kept fuzzy match). Fix
  list waits for a free worker slot (five code workers are running).
- 2026-12-09 01:05 OQ-12 fix round reported: head `cbe59f12` (code `300387bd`), tree clean, diff inside the extended
  boundary (`apply_audit_patch.py` +4 is in the brief's boundary). Log `OQ-12-r2`: new 10, lineage 14, focused 399,
  golden 2/8/4/24, c052 13, second fixture 8 passed; equivalence still 1/5/2 failed, every remaining miss an LLM audit
  request (the fixture question). The log ran on the dirty tree before the commit: review 2 has to establish that
  the tested files are the committed ones. Fresh Opus review 2 dispatched. Merge stays held on the PO decision.
- 2026-12-09 01:05 OQ-14 fix list sent to the worker: delete `full_name_related`; keep Pi through the existing
  `confirm_candidate` machinery (PathBank synonyms), and only if that cannot reach it one reviewed row
  ("inorganic phosphate", 1104) in `data/compound_confirmations.json` (boundary extended for that row); write
  refused ids to `rejected_mapped_ids`; boundary extended to `map_ids.py:13006` if carrying the note is a few lines.
- 2026-12-09 01:09 OQ-02b reported: head `c8345be5` (code `d5127483`), tree clean, +343/-10 in 9 files, source
  `final_payload.py` +7 and `final_payload_stages.py` +19. Log `oq02b-r1` (run on the dirty tree before the commit):
  focused 505, persist 13, c052 13, golden 2/8/4/24, equivalence 8/14/6, artifact-set pins 283. Fresh Opus review
  dispatched; it re-runs the two test files, the golden-seam files and the default-path equivalence file on the
  committed tree. Worker's side note: the four study payloads through the fill no longer hash as on `2ab0f09a`,
  not from the seam (flag on = flag off; A/B against `84e889c9` identical), so from merged OQ-10 / OQ-11; the
  reviewer is asked to say which rows and fields differ.
- 2026-12-09 01:09 OQ-30 worker sent back for the missing live check: settings file into its worktree by the
  script the earlier live runs used (`C:/t/vis-runs/new1203/setup.sh`, named in the OQ-80 brief), then Stage 1 only,
  at most 12 runs on the configured model, saved Stage 1 outputs of the study runs as "before" where provable.
  Told to stop and report if the script, a hook or a permission refuses.
- 2026-12-09 21:18 PO decisions in session: (1) the two equivalence fixtures may be re-recorded live, once, after the last request-changing task is approved; (2) OQ-00b reference answers are written by a Sonnet agent and reviewed by Opus; (3) D-OQ3 counts every link the Show/Hide toggle covers. Briefs OQ-50, OQ-20, OQ-60 carry additions of the same day (`44bdf93f`). Handoff for the next orchestrator session: `C:/t/vis-runs/status/OQ-HANDOFF-2026-12-09.md`.
- 2026-12-10 12:05 New orchestrator session. Old agent ids dead; work re-dispatched through three sub-orchestrators (A: reviews of OQ-02b, OQ-13, OQ-12 and OQ-00b; B: OQ-40 then OQ-41; C: OQ-14, OQ-00a, OQ-30). Rules: `C:/t/vis-runs/status/SUBORCH.md`; dispatch and live state per group in `C:/t/vis-runs/status/sub/`.
- 2026-12-10 13:20 OQ-02b review 1 APPROVE (rerun `oq02b-r2` on the clean tree; the earlier `oq02b-r1` had run before the commit). Merged as `5dffc2ff`. Its nit on the OQ-40 brief (lines 73-75, 97 contradict the seam ctx contract) sent to sub-orchestrator B for the worker and every OQ-40 reviewer.
- 2026-12-10 13:22 OQ-13 review 3 APPROVE. Merged as `5b419e34`; conflict in the `sbml_layout.py` module docstring against VIS-46 resolved by keeping VIS-46's compartment sentence and adding OQ-13's regulator sentence. Post-merge focused run `oq-int-m13` queued.
- 2026-12-10 13:22 OQ-12 review 2 APPROVE: every equivalence miss is the intended change to sour-taste audit requests, PWML bytes identical to base. HELD for the fixture re-record (PO decision 1).
- 2026-12-10 13:22 OQ-00b written by Sonnet (`a53b33d9`); the Opus reviewer was stopped by the `[bio]` safeguard. Per PO decision 2 the line stops; back to the PO.
- 2026-12-10 13:05 OQ-14 review 2 CHANGES and OQ-00a review 2 CHANGES (sub-orchestrator C); fix rounds next. OQ-30 live Stage 1 check under way (configured model).
- 2026-12-10 12:25 Urea Stage 0 `scope_conflict`: the long topic line failed 3 of 3, the short line `Urea cycle` (`v34kit/topics/urea_cycle-r2.txt`) passed 1 of 1; scope code unchanged. OQ-80 uses the short line.
- 2026-12-10 ~16:50 The 5-hour usage limit stopped every agent; resumed at the PO's word after the reset.
- 2026-12-10 17:20 OQ-40 review 3 APPROVE on `1208932b` (45 added participants checked: zero wrong); two should-fix and a nit closed before merge (`484020c1`), short review 4 next.
- 2026-12-10 17:40 OQ-20 review 2 CHANGES (collagen labelled "receptor"). Rulings: inferred-actor label owned by OQ-60/OQ-70 (briefs amended `docs only` commit); `builder._removed` filter allowed; BioY put back under the actor-drop rule. Fix round done (`58e8d191`), review 3 next.
- 2026-12-10 18:00 OQ-00a fix round 3 (`5acd18e1`), review 4 CHANGES. Ruling (c): close the blocking item and the check findings; the score is labelled provisional (unreviewed reference); reference-format findings go to follow-up OQ-00c after the PO rules on OQ-00b.
- 2026-12-10 18:30 OQ-14 review 3 APPROVE; merged as `b8b80b41`. Wave A gate (suite2 + redraw kit) `oq-wA` queued; the OQ kit part runs once OQ-00a merges. OQ-12 still held.
- 2026-12-10 18:30 OQ-30 review 1 CHANGES: the live check lacked Stage 0 context; stated steps lost (urea NOS, ODC1; irinotecan M4, NPC; artemisinin IPP+DMAPP->FPP; biotin import source and destination); "liver state" with no quote. Prompt and cleaner fixed offline (`a67f7aa4`); the re-check needs 8 Stage 1 live runs: asked the PO. Budget used so far: 15 of 12 configured (3 over, rule slip), 4 of 8 A/B.
- 2026-12-10 18:40 PO decisions: (1) OQ-00b reference answers reviewed and fixed by Sonnet (fresh reviewer each round), for this task only; (2) OQ-30 may run 8 more Stage 1 runs on deepseek-v4-flash with Stage 0 context.
- 2026-12-10 19:45 Wave A gate on `b8b80b41` PASSED: suite green (`oq-wA`); redraw ACCEPTED by a fresh Opus against `oq13-base` (track base `2ab0f09a`): only OQ-13 changes the drawing; crossings up only where D-OQ3 now shows regulation links (enterobactin 4->11, lipid-a 12->14, ent-item6 2->4), equal to the base's regulation-shown view; backward, overlaps, selfcheck unchanged. Second-view overlaps (enterobactin) added to the OQ-60 brief. The OQ kit part of the gate runs once OQ-00a merges.
- 2026-12-10 20:40 OQ-15 (new task: one guarded `_first_nonempty`; legacy-id branch and D-W12 fill honour `rejected_mapped_ids`) review 1 APPROVE on `e6ed397d`; suite `OQ-15-s2` green; focused `OQ-15-f1` 325 passed, 21 fail as on base (one base failure now passes). Open question 1 answered (b) by sub-orchestrator D, confirmed. Merged as `bd23e239`. Post-merge focused run still to do (after the reboot).
- 2026-12-10 20:40 OQ-40 review 4 APPROVE on `af6c32b0`; one should-fix (one test per ChEBI-gap recount line) to close before merge. OQ-20 review 4 CHANGES (`builder._removed` hides a drop from an unrelated step). OQ-00b review 3 APPROVE (Sonnet), one should-fix (biotin ATP) open. OQ-00a round 4 code `5d3f1801`, kit runs pending. OQ-30: 0 of 8 approved live runs used.
- 2026-12-10 20:40 Free RAM 2.7 of 31 GB (kernel leak) stalled every heavy job; PO chose handoff and reboot. All groups paused cleanly, no job running, lock free. RULES.md section 3: no `-I` on the python that runs pinned_pytest. Handoff: `C:/t/vis-runs/status/OQ-HANDOFF-2026-12-11.md`.
- 2026-12-10 19:24 Merged OQ-00b (`1630d227` as `194fc7d1`): Sonnet review 4 APPROVE after the biotin ATP should-fix; two RESULT-wording nits open (row). Unblocks OQ-00c once OQ-00a merges.
- 2026-12-10 20:08 Merged OQ-40 (`7706b86c` as `75913c78`): review 5 APPROVE after the per-line ChEBI-gap tests; OQ-41 cut next (group B). Nit handed to OQ-41; kit checks 8.5/8.6 to OQ-00c.
- 2026-12-10 21:20 Merged OQ-00a (`a7676026` as `88b4e1d6`): review 5 APPROVE under ruling (c). Brief OQ-00c committed (from C's scratch, with review-5 nits added); OQ-00c cut next (group C). OQ-30 review 2 CHANGES: ruling below.
- 2026-12-10 21:21 PO decision (in session): OQ-30 option (c): remove the contradicting control lines 15-16 (the only prompt edit allowed), fix `stage_one_ensemble._union` (boundary widened), one live round of 8 Stage-1 flash runs with Stage 0 context; if a stated step is still lost, back to the PO. OQ-30 review 2 CHANGES (`evidence/OQ-30/review-2.md`): RESULT 6c errors blocking.
- 2026-12-10 22:59 OQ-30 option (c) round: control lines fixed, `_fold` keeps stoichiometry/reversible (6 tests), 8 flash runs (25 calls): NOS, ODC1, IPP+DMAPP->FPP, BioY import source still lost in every run; irinotecan gains kept. PO decision (in session): option (b), 4 attribution runs (urea, biotin; chunked vs whole paper), no fix, back to the PO.
- 2026-12-11 00:55 Merged OQ-20 (`213a06c1` as `e26813da`): review 5 APPROVE, 4 nits open; suite `OQ-20-s7` all expected, focused `OQ-20-f5` 241 passed 1 skipped. Merged OQ-16 (`e62fc9bf` as `93b0f967`): review 2 APPROVE; outside-boundary should-fix becomes OQ-19 (new row). OQ-18 review 1 APPROVE but 3 code should-fix open: back to D for a fix round, not merged. OQ-17 approved, held for the PO. OQ-50 cut next (group D).
- 2026-12-11 11:20 OQ-30 option (b) attribution done (4 of 4 runs, flash): 10000-word chunking recovers NOS and ODC1 that whole-paper 30000 loses, but adds duplicates and a wrong ASS1/ASL pair; BioY import source lost in both; FPP not run chunked. PO decision (in session): chunk at 10000 and fix the chunk-merge dedup in `stage_one_ensemble`, then one verify round of 8 flash runs (new budget); BioY and FPP recorded as known losses. Wave A kit gate (`oq-base15` vs `oq-wA` on `ddfcc8f8`) FAILED "no passing check now fails": urea spine 3 new self-check errors, urea added-wrong 3 to 7, duplicate_step 3 to 5, artemisinin drawing_vs_sbml 57 to 65. Attribution per merge dispatched to group C; fixes go forward before the final merge.
- 2026-12-11 16:20 Merged OQ-19 (`aaed0e48` as `65eaf576`): Opus review 1 APPROVE, both should-fix were RESULT corrections (closed); suite `OQ-19-s1` all expected; focused `OQ-19-f1` 6 failures, the same 6 on base (`OQ-19-b1`). PO open question: carried refusal and gate rejection on the same key, default (a) accept. OQ-18 review 2 APPROVE with 3 should-fix: fix round and Opus delta review before merge. OQ-70 approved, held for OQ-41 and OQ-50 (trial merge with OQ-50 clean, `OQ70-t2` 581 passed). OQ-50 second fix round (overlaps, crossing rises, equivalence causes, artemisinin figure).
- 2026-12-11 17:50 Resumed after the third restart (13.8 GB free, no stranded lock). Wave A attribution (group C, `scratch/oq/waveA-attrib.md`): every new error exists only with the OQ-40 Rhea stage ON (the kit sets `T2PW_RHEA_ANCHORING=1`; the stage is OFF by default). Owners: spine self-check rows to E (OQ-62), the 4 "added wrong" rows are a scorer cross-match and go to OQ-00c, duplicate steps to OQ-41, artemisinin places to OQ-50. Gate stays open until those merge and it is re-run. OQ-30: the 8 verify runs are all used (43 calls, flash). OQ-00c review 2 CHANGES (1 blocking). New rows OQ-43, OQ-62; OQ-60 and OQ-70 approved and held.
- 2026-12-11 18:20 PO plan received in three parts (`PO-PLAN-2026-12-11.md`, verbatim): deadline Monday 2026-12-14 morning, acceptance criteria A1 to A13, source router tiers, group F. Merged OQ-17 (`d63f795c` as `119e7c83`) on the PO's "take the defaults". First push of `oq/integration` to origin at `119e7c83` (PO authorised: push often, never main, never force); checked for secrets, caches and forbidden paths, none. AI call limit lifted for the weekend. Group F dispatched: F1 quote gate, F2 source and id counter, F3 source router (brief first, Opus-reviewed before code), F4 input types and name-only requests with one early smoke run. Choices made for the PO are listed in `PO-CHOICES.md`.
- 2026-12-11 19:44 Orchestrator switch: all groups paused, no job running, worktrees clean. Merged OQ-61 (`5909c5f7` as `93ea21e2`, with OQ-60 `7f51caea`): reviews APPROVE, suite `INT-oq61-s1` on the merge all expected (511; 2/8/4/24; 8/14/6; 456 + 1; 85). At 18:50, on the PO's "reorder freely", the rows were decoupled from OQ-50: `oq/train-1` carries OQ-60 and OQ-70, OQ-12 gets its own fixture recording on `oq/OQ-12b-fixtures`. `TRAIN1-s1` green; OQ-70 still needs its focused run and kit. OQ-50 review 1 CHANGES (5 blocking). OQ-43 approved but held: it conflicts with OQ-70. New rows OQ-71, F1 to F6. PO choices 8 to 14 added. Rows marked dispatched are paused and resume with the next orchestrator (`C:/t/vis-runs/status/OQ-HANDOFF-2026-12-11c.md`).
- 2026-12-11 20:05 New orchestrator session. Checks at start: all worktrees at the listed heads and clean, no lock, 11.2 GB RAM free. `oq/integration` merged into `oq/train-1` (`7333dfc6`, OQ-61 in); run `TRAIN1-f2`, `TRAIN1-s2`, kit `oq-train1` started. Groups B, C, D, E, F and the OQ-12 recording re-dispatched from their state files. New rows: OQ-72 arrowheads (E), OQ-73 "glycogen" name on biotin (D), F5 and F6 now owned (F). Wave A row 5 goes to OQ-00c. PO choices 15 to 21 added.
- 2026-12-12 01:50 Merged and pushed OQ-18 (`a5960bda` as `c5db8d64`). OQ-70 held on the kit comparison, fixed on `oq/OQ-70b-agree`, delta review running. OQ-43 approved, waits for OQ-70. OQ-41 and OQ-42 review 2: CHANGES, fixes running. OQ-50 round 3 at `774a0c4b`, independent kit and suite queued. OQ-73 closed. Reversible steps drawn with one arrowhead (found in OQ-41 review 2) go to OQ-72. PO-CHOICES 22 and 23 added.
- 2026-12-12 03:30 Merged and pushed OQ-70 (`a0ab5d35` as `552cd269`). Merge order next: OQ-43, OQ-71, OQ-72. OQ-50: review 2 (774a0c4b) and review 3 (30684993) CHANGES, round 5 running; blocking now: a transporter's own place is overridden, and the kit did not see it. The kit on 774a0c4b had drawing vs SBML 0 on all 14 pathways. PO-CHOICES 24 added.
- 2026-12-12 04:25 Merged and pushed F5 (`b79ba764` as `00e93b99`). New row OQ-18b. F4 review 3 APPROVE with open items being closed; F2 one blocking fix left; F1 and F3 core-A in fix rounds. Disk space is critical (about 6 GB free of 1.9 TB); agents copy only src and tests for comparisons.
- 2026-12-12 07:30 Batch 1 merged and pushed as `ada7f5f7`: OQ-00c, OQ-71, OQ-43, tested together at `e7be47e9` (suite `TR1` all expected; kit errors artemisinin 65, biotin 9, irinotecan 35, urea 23, none higher than before). From now on approved rows are tested in batches on `oq/train-1`. OQ-50 round 7 running after review 4 (3 bounded findings). OQ-73 closed, not reproducible since OQ-11.
- 2026-12-12 08:30 Batch 2 merged as `e5a0d87a`: OQ-41 and F4, tested together at `90b8c694` (suite `TR2` all expected, web 84 by design; kit identical to batch 1). The entry above dated 07:30 was made at about 07:03. New rows OQ-75, OQ-76, F7.
- 2026-12-12 14:05 Batch 3 merged as `dda10e61`: OQ-72, F2, OQ-12, OQ-50. Tested together at 9ff9039a: suite TR3 all green (511; 2/8/4/24; 8/14/21; second fixture 8; vision 461; web 84), 1323 track tests, kits better or equal on 13 of 13 pathways. New rows OQ-77, OQ-78, OQ-79, F8. F1 approved, leads batch 4.
- 2026-12-12 15:25 Batch 4 merged as `541f951d`: OQ-41 (enzyme-less rows, enzyme words), OQ-76, F3 core-A with the switch off. Suite green (511; golden 2/8/4/24; equivalence 8/14/21 and 8; vision 461 + 1 skipped; web 84), track tests 812 + 866. Study kit and nine further pathways: errors unchanged, no drawing lost anything.
- 2026-12-12 16:28 Batch 5 merged as `e0b7c16c`: F6, OQ-76b. Suite green, track tests 1761 + 1 skipped. Product owner: AI usage nearly used up, rows one after another, testable build first; parked: OQ-62, OQ-74, OQ-75, OQ-79, OQ-18b/c, OQ-42, OQ-30, F8, rest of F3.
- 2026-12-12: F9 logged on the PO's request (name-only jobs pick one paper, sometimes the wrong organism). Not to be fixed yet. Next test uses five chosen reviews by PubMed ID, so paper choice is not a variable.
- 2026-12-12 20:40 known5 done: five reviews by PubMed ID on the test build. Abscisic acid, ketone bodies, catecholamines pass; heme gives drawing + SBML (PathWhiz file failed); jasmonic acid no output (F10). PathBank reactions covered: ABA 4/5, heme 10/21 (core 8/8), ketone 5/6, catecholamines 4/4, JA 0/19.
- 2026-12-13 night (orchestrator, PO asleep): F10 + F11 merged into oq/integration (db1ff250) and pushed after 4 Opus rounds and a flag fix; gate all green. F12 duplicates held for usage. Weekly usage 80% at merge. Slips: one `python -` with empty stdin and one `sed -i` on a scratch script (find10b.py), no harm, logged.
- 2026-12-13 night: F12 merged (f18a1e0d) and pushed after 3 Opus rounds, gate green. 13-job chain ended 02:30: jasmonic acid and gibberellin pass, brassinosteroid timed out (124), the other 10 failed on the Europe PMC outage (F13). Rerun waits on Europe PMC with the test build on the F12 head and T2PW_CONSOLIDATION=1. Coder slips: sed -i twice and one empty python - (F12 round 1).
- 2026-12-13 07:50: more10 + three-pathway check done, C:/t/vis-runs/more10/RESULTS.md. Jasmonic acid now passes (F10). Catecholamines 6 reactions (was 9), heme 12 (was 15) with transports 6 (was 13); steps covered unchanged by identity. F11 never fired in 8 runs. more10: 4 pass (carnitine, gibberellin, carotenoid, flavonoid), 5 no full text (F13), brassinosteroid timeout (F18). New bugs F16-F19 logged, none fixed. Usage 80%.
- 2026-12-13 afternoon: F13 (flag) and F19 merged and pushed (62d4cce6), gate green. check9 on the test build (rate limit raised to 500, test build only): all 9 give drawing + SBML, drawing matches SBML in all 9. Name-matched PathBank steps: JA 0/19, GA 1/30, carotenoid 0/41, flavonoid 0/42, caffeine 6/12, polyamines 4/5, glutathione 2/12, BH4 1/17, shikimate 7/7. Usage 80%.

- 2026-12-13 evening: F20, F21, F22, F23 and F24 (round 2, id-reject behind T2PW_ID_REJECT) merged and pushed (0a6252e4) after Opus reviews; first gate on a9d8506b failed on F24 (unrecorded replay requests), fixed by the flag; gate on 0a6252e4 green: focused 2241, SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84. F25 in round 2. Usage 83%. Slips: three coders ran at once 19:43-19:45 (PO rule is two); coders ran sed -i once and python - once on scratch scripts. git merge fails here with stash failed; merges built with merge-tree + commit-tree.
- 2026-12-13 late: F25 merged (b82f6f68) after 3 Opus rounds; gate green: focused 2246, SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84; pushed. Test build at b82f6f68 with T2PW_ID_REJECT=1 added. Reruns: gibberellin (item 60) fails only at PWML export (required-field gate), server drew it; carotenoid (61) and flavonoid (62) pass; spermidine/spermine running. Usage 84%: no new writers started past 84%.
- 2026-12-13 22:40: reruns on b82f6f68 (C:/t/vis-runs/status/FIX4-PATHBANK.md, synonyms counted). Matched/missing/extra vs check9: GA 16/14/0 (was 17/13/0), carotenoid 13/28/1 (same), flavonoid 7/35/3 (was 7/35/5), spermidine 4/1/4 (was 4/1/5; 3/2 in SBML). Steps with an enzyme: carotenoid 2/3 -> 5/5, flavonoid 4/15 -> 8/8. F21, F22, F24 hold; F23 half (no acetylation step: SSAT dropped for no external id); F25 untestable (no transports extracted); F19 expanded nothing. New: dcAdoMet merged into SAM in spermidine (not traced). Handoff C:/t/vis-runs/status/OQ-HANDOFF-2026-12-13b.md. Usage 84%.
- 2026-12-14 02:22: overnight demo batch of 12 on the test build at b82f6f68 (no code changes; C:/t/vis-runs/demo12/RESULTS.md). Pass 6, all drawn by the server: shikimate 7/0/3 with an enzyme on every step, caffeine 6/6/0, spermidine 4/1/6, histamine 1/16/0, taurine 3/4/0, carnitine 4/1/1. Fail 6: catecholamines (two spellings of 2-oxoglutarate refused, prefreeze_resolution.py:~864), abscisic acid (validate_post_remap stage_contracts.py:320 still refuses an id-less protein; ID_REJECT withheld its id; F22 gap), and four name-only runs on weak or no papers (serotonin, creatine, GABA shunt, urea cycle). F19 added no steps. New bugs listed in RESULTS.md for after the Dec 17 reset. Usage 85%.

- 2026-12-14: F26, F27, F28 merged after one Opus APPROVE each; gate on cb7e97ea green: focused 2252, SMOKE 511, golden 2/8/4/24, eq 8/14/21/8, vision 461+1s, web 84; pushed. Test build restarted at cb7e97ea (flags unchanged); demo12 failures rerunning as items 76-81 into C:/t/vis-runs/demo12b. Usage 85%.
- 2026-12-14 11:55: demo12 failures rerun on cb7e97ea (C:/t/vis-runs/demo12b/RESULTS.md, also under evidence/2026-12-14/). Abscisic acid now passes (F26): 4/1/5 vs PW012879, enzymes on 8 of 9 steps, but UGT71B7/B8 dropped by protein_missing_external_identity despite strict_db False (bug). Catecholamines now fails earlier: all 18 Stage-1 calls returned {} from provider Amazon Bedrock, so F27 was not exercised. Name-only runs: F28 query active (TITLE_ABS/[tiab]) but creatine, GABA shunt and urea cycle got the same papers; serotonin now finds 0 papers. New bugs listed in RESULTS.md for after the Dec 17 reset. Usage 85%.
- 2026-12-14 21:30: demo14 (10 plant papers by PMID) and the finished demo13 jobs on cb7e97ea, no code or flag changes (C:/t/vis-runs/demo14/RESULTS.md, also under evidence/2026-12-14/). Plants 8 of 10 pass; demo13 3 of 5 pass, 6 withdrawn unstarted when the PO changed the plan. All 11 passes drawn by the server. Best: heme 8/13/1 (all 8 synthesis steps), ascorbate (full plant route, 8 of 8), hexadecanoic acid 7 of 7, serine 3/5/0. Weak passes: sucrose (2 steps, one wrong enzyme), octadecanoic acid (target molecule missing). Fails: threonine (model returned {} on 12 of 12 Stage-1 calls), jasmonic acid (88 min timeout), steroidogenesis (scope check too strict), benzaldehyde (Petunia paper run as Arabidopsis). RAG ran on 14 of 15 jobs and changed none. Templates SMP0000861, SMP0729719, SMP0124833 not in the local mirror. Usage 87%.
