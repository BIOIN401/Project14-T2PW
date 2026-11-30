# VIS-15: a KEGG PubChem Substance id is never written as a PubChem CID

PO ruling (2026-11-30): "we need to fix the wrong mapping ID for sure". Branch `vis/kegg-sid`, worktree `C:/t/vis15`,
cut from webserver/refactor `357f73c5`. Code `d65ba269`, fixtures `ca8225eb`, docs in the commits after them.
Evidence `docs/webserver/evidence/VIS-15/`. Working files `C:/t/vis15-work/`.

**Summary.** All 70 KEGG SIDs written as CIDs in the corpus + showcases are gone (VIS-13 audit cause 3). None could be
turned into a CID from data on disk, so none was replaced. 0 of the 362 audit-right CIDs changed, and the 6 doubtful and
1 unchecked CIDs did not change either. The A/B changes only `compound/pubchem-cid`: 70 removed, 0 added, 0 changed, and
element counts are equal. Two equivalence fixtures were re-recorded, payload sha only; no PWML pin moved.
SBML: new runs are fixed for the enrichment route only; see open questions 1 and 2.

## 1. Change (code commit `d65ba269`)

- `src/t2pw/mapping/enrich_entities.py` (the root, where KEGG's PubChem field is read): `_parse_kegg_entry_text` stores
  DBLINKS `PubChem:` as `pubchem_sid`. This is VIS-13's backed-out patch, re-applied unchanged on the current tree
  (it applied cleanly). `_kegg_pubchem_is_a_sid` renames `pubchem_id` to `pubchem_sid` on KEGG records merged from the
  enrichment cache, which was written before the fix and holds 339 KEGG records with `pubchem_id`. So a SID is never
  promoted to `pubchem_cid`, and it never reaches `mapped_ids.pubchem`, which `pwml/compound_resolution.
  _normalize_compound_external_ids` copies from `pubchem_cid`.
- `src/t2pw/pwml/ir.py`: a compound record carries `kegg_pubchem_sids`, read from its enrichment block's KEGG
  `pubchem_sid` (or `pubchem_id` in payloads enriched before this change). Same pattern as VIS-14's `uniprot_gene_names`.
- `src/t2pw/pwml/writer.py` `_pubchem_cid_not_a_kegg_sid`: `pubchem-cid` is the first of db_row / record /
  `mapped_ids` values (the old order) that is not one of those SIDs. This covers stored payloads, which are not
  re-enriched at export, and the PathBank rows that carry the SID themselves (isochorismate 4141, farnesyl phosphate
  135626581, phytyl pyrophosphate 7791, SEPHCHC 51090848).
- No new network call. **No SID -> CID derivation is possible offline**: the enrichment cache's ChEBI (265) and HMDB
  (235) records carry no PubChem link at all, KEGG gives only the SID, and nothing in `data/` maps SIDs
  (`scripts/cachescan.py`). So no CID is written for these compounds (fixed = 0, absent = 70).
- Tests `tests/test_pwml_vis15_kegg_sid.py` (8): heme parsed as a SID; cached lactate record (4615) not promoted, with
  ChEBI still promoted; freshly fetched heme not promoted; a mapping CID next to a KEGG SID kept (chorismate 12039); an
  HMDB PubChem link not renamed (lactate 107689); the IR carries both key spellings; the writer never writes heme 3334,
  lactate 4615, isochorismate 4141 (PathBank row) or menaquinone 4086 (int); the writer keeps serotonin 5202, chorismate
  12039, L-serine 5951 and ATP 5957 (db_row), and falls through to the next source (lactate 107689) when the db_row value
  is the SID.

## 2. Audit (every PubChem CID of the VIS-13 audit, base `357f73c5` vs head)

`scripts/audit15.py` -> `audit/audit15.json`. The 445 audited PubChem ids were looked up in the base and head replays:

| VIS-13 verdict | ids | head |
|---|---:|---|
| right | 362 | **362 unchanged (0 lost)** |
| doubtful | 6 | 6 unchanged |
| unchecked | 1 | 1 unchanged (S-adenosyl-L-methionine 3321) |
| wrong, KEGG SID written as a CID | 70 | **70 absent**, 0 fixed (no CID derivable), 0 still wrong |
| wrong, id of a wrong PathBank row | 6 | 4 already absent at base (VIS-13: SAM x2, α-KG, UMP); **2 still wrong**: L-phenyllactic acid 439435, DHB 9296 (VIS-13 cause 4, not SIDs) |

PubChem wrong: 72 at base -> 2 at head. No head PubChem change falls outside the audit (`NOT_IN_AUDIT` 0).

## 3. A/B, base `357f73c5` vs head (97 corpus + 9 showcases)

`scripts/ab15.sh` (stored payloads, offline, no LLM; same replay scripts as VIS-13/14) inside queued hold `chain15a`
(BW_EXIT 0, 0 survivors). The head replays ran on the tree before the code commit, with code identical to `d65ba269`
(only the new test file was uncommitted). Diff `scripts/abdiff15.py` -> `ab/ab15.json`, a parallel walk over every element.

| | files | identical | differ | per-tag changes | removed / added / changed | element counts | unexplained |
|---|---:|---:|---:|---|---|---|---:|
| corpus | 97 | 58 | 39 | `compound/pubchem-cid` 53 | 53 / 0 / 0 | equal | 0 |
| showcases | 9 | 3 | 6 | `compound/pubchem-cid` 17 | 17 / 0 / 0 | equal | 0 |

A removed id is written as `<pubchem-cid nil="true"/>`, the writer's normal empty element. All 70 are audit-wrong
(section 2), covering 36 compounds (heme 3334, lactate 4615, isochorismate 4141, menaquinone 4086, MK 13418, ...).
Showcases: chlorophyll 3, coenzyme A 2, ent-item6 2, enterobactin 1, lipid A 4, menaquinone 5; sour taste, furochromone
and ceramide are identical. No other tag, name or id changed, and no derived id changed.

## 4. Equivalence fixtures (fixture-only commit `ca8225eb`)

Before the re-record, at code `d65ba269`, 3 tests failed (`logs/chain15a.log`), as in VIS-13:
`test_equivalence_second_fixture::test_b`, `test_equivalence_app_vs_service::test_b` and
`test_equivalence_default_path::test_the_app_payload_is_the_recorded_live_payload...`. Each failed only on leaves
`.../kegg/cross_references/pubchem_id` (left) vs `pubchem_sid` (right).

Method (`scripts/rerecord15.py`, one process per mode, queued hold `chain15b`, BW_EXIT 0, 0 survivors). The app arm of
each fixture was replayed twice:
- **old**: the three changes switched off by monkeypatch. It reproduces the recorded pins exactly: sour PWML sha matches,
  and 0 payload leaves differ from the live payload except `retrieved_at` stamps, in both fixtures.
- **new**: the head code. Leaves differing from the live payload: sour 6, farnesol 12, every one a KEGG SID key
  (`enrichment/compound/kegg/cross_references/pubchem_id` -> `pubchem_sid`, plus `pubchem_sid` in the merged
  `cross_references`). No `pubchem_cid` and no `mapped_ids` leaf changed: in these runs each compound's CID came from
  the mapping, not from KEGG. The PWML is byte-identical to the pin (sour 101e1eb9...af8a, 53,589 bytes).

New `recorded.canonical_payload` = the new replay payload with the live `retrieved_at` stamps put back (the fixture
round-trips byte for byte before the edit), and its sha recomputed. Text diffs of old vs new fixture JSON:
`rerecord/*.diff`; only `canonical_payload_sha256` and SID keys change. (Lines like `"pubchem_id": "1038"` show up only
because a trailing comma moved after a key was renamed.)

| fixture | used by | canonical_payload_sha256 | gz sha256 (prefix) | reason |
|---|---|---|---|---|
| `tests/fixtures/equivalence/sour_taste_v2_strict.json.gz` | app-vs-service test_b, default-path payload test | 846d8fb0...7550 -> 95f9275f...79bb | 5f55f3cd -> af6affcc | KEGG SIDs 3380, 4041 renamed |
| `tests/fixtures/equivalence/farnesol_research.json.gz` | second-fixture test_b | c4eb0d9f...c5ff -> fb0b066b...a9fa | 7638cc34 -> 7ec65907 | KEGG SIDs 4357, 3736, 135626581, 4835 renamed |

PWML pins (`pwml_sha256`, `pwml_files`, `pwml_bytes`) are unchanged, and orch768 `legs.json` is untouched (the corpus
tests passed without it). No test assertion was edited.

## 5. SBML exporters

- `src/t2pw/clean_model/export/sbml.py` reads the payload's top-level `pubchem_cid`.
  `src/t2pw/sbml/json_to_sbml.py` reads `mapped_ids.pubchem`, which pwml's `_normalize_compound_external_ids` fills
  from `pubchem_cid`. Enrichment promotion fills both, so **for new runs the root fix carries over to both exporters
  on the enrichment route** (heme-type cases).
- Before / after on the stored showcase payloads (`sbml/showcase_sbml.txt`): `ours.sbml` (clean-model) is byte-identical
  base vs head. It still writes 27 KEGG-SID references as `pubchem.compound` across 6 showcases, because stored payloads
  already hold `pubchem_cid` / `mapped_ids.pubchem` = SID and are not re-enriched.
- Not carried over: a **PathBank row that itself carries the SID** (farnesyl phosphate 135626581 in the farnesol
  fixture's new payload: `pubchem_cid` = `mapped_ids.pubchem` = KEGG SID = 135626581). The PWML writer drops it; both
  SBML exporters would still write it. Not changed (scope): open question 1.

## 6. Gates

| run | HEAD | result |
|---|---|---|
| `chain15a` (focused + 3 equivalence files + A/B) | dirty: code of `d65ba269` uncommitted | vis15 7/8 (my test expected `isochorismate`; the writer names the compound from the db_row, `Isochorismate`; test fixed), pwml 419+1, render 54, fpw 22, corpus 56, enrich 123; eq2 1 failed / eqapp 1 failed / eqdef 1 failed (the SID leaves, section 4); A/B section 3; BW_EXIT 0, 0 survivors |
| `chain15b` (re-record + focused) | `d65ba269` + re-recorded fixtures | vis15 **8**, pwml **420**, render **54**, fpw **22**, corpus **56**, enrich **123**, second fixture + canonical **37**, app-vs-service **14**, default path **6**, all passed; BW_EXIT 0, 0 survivors |
| suite2 | `5a497731`, clean | SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 370+1 skip, web 85; BW_EXIT 0, 0 survivors |

## 7. Open questions (product owner)

1. **SIDs that PathBank itself stores as `pubchem_cid` still reach SBML, and new payloads.** Examples: farnesyl
   phosphate 135626581, isochorismate 4141, phytyl pyrophosphate 7791, SEPHCHC 51090848. The PWML writer drops them
   when the compound's KEGG record names the same SID; the payload and both SBML exporters keep them. Options:
   (a) apply the same "not a KEGG SID" check in both exporters (~5 lines each, reading the KEGG block from the payload;
       PWML-output track; no data loss: every such id is audit-wrong);
   (b) drop it once, upstream, in enrichment promotion / `_normalize_compound_external_ids`, so every consumer sees a
       clean payload. This changes the canonical payload of new runs again (more fixture re-records) and touches pwml
       pre-freeze;
   (c) leave as is: the PWML is right, SBML keeps the wrong CID.
   Recommendation: (a).
2. **Stored payloads keep their SID-as-CID in SBML** (27 references in 6 showcases, and the corpus too). Options:
   (a) covered by 1(a) if the exporters do the check;
   (b) re-enrich stored runs: needs the network, and changes them;
   (c) leave.
   Recommendation: 1(a).
3. **Should a real CID replace the SID?** No offline data maps SID -> CID. Options:
   (a) leave the CID empty (current; PathWhiz then has no PubChem link for these 36 compounds);
   (b) a maintainer command that asks PubChem once for each KEGG SID's standardized CID (`pug/substance/sid/<SID>/cids`)
       and stores the map in `data/`, read at export with no export-time network. Cost: ~0.5 day plus a data file
       (hundreds of rows) and its refresh rule. The CID is PubChem's own standardization, which can merge a charged
       form or a mixture into a parent, so it needs the same audit before it is written.
   Recommendation: (b) only if PubChem links matter for PathWhiz import; otherwise (a).
4. **The 2 remaining wrong CIDs** (L-phenyllactic acid 439435, DHB 9296) are VIS-13 cause 4 (a wrong upstream id
   resolved faithfully). They are not SIDs and are untouched here; see VIS-13 open question 5.

## 8. Dead ends and slips

- VIS-13's approach (enrichment rename only) cannot change the corpus or the showcases: the replays export stored
  payloads without re-enriching them. That is why the writer check and the IR field exist (pwml/ was allowed by the
  brief "if needed").
- My first vis15 test expected the PWML name `isochorismate`; the writer names it from the db_row (`Isochorismate`).
  Fixed in the test before the code commit.
- abdiff15's first version counted `nil="true"` on the emptied `pubchem-cid` as an unexplained attribute change. It is
  the writer's normal empty element; it is now allowed for that tag only.
- Rule note: the farnesol re-record runs without `-I`. Its case needs `PYTHONHASHSEED=0` at interpreter start
  (`harness.SECOND_CASE`), and `-I` ignores that variable; the test itself starts its child the same way. Every other
  python call used `-I`; no stdin heredoc into python was used.

## 9. suite2 (clean tree)

suite2 at `5a497731` (code `d65ba269`, fixtures `ca8225eb`), `git status` empty (`logs/suite15.log`): SMOKE **511**;
golden seams **2 / 8 / 4 / 24** (unedited); equivalence run / app-vs-service / default path **8 / 14 / 6**; vision
**370 + 1 skipped**; web **85**; **BW_EXIT=0, FINAL SURVIVING COUNT 0**.

## Review verdict and merge (orchestrator, 2026-11-30)

- Independent ws-reviewer (opus) on `b049afe1`: **APPROVE WITH NOTES**, one round.
  - Confirmed that KEGG's DBLINKS PubChem value is a substance id (it follows KEGG's own SID series; Kdo-lipid A 384585059 is above the CID range).
  - Spot-checked 12 removed values against the compounds' real CIDs. Examples: heme 3334 is fenbendazole's CID, lactate 4615 is oxatomide's, protoporphyrin IX 5261 has real CID 4971.
  - Fixture structural diff: only SID leaves changed. No test edited; golden seams unedited.
- Merged as `1c888bde` = webserver/refactor `357f73c5` + `vis/kegg-sid` `b049afe1`, no conflicts, in the detached worktree `C:/t/merge-vis15`.
  - `git diff 5a497731 1c888bde -- . ':!docs'` is empty, so the merge tree's code equals the tree suite2 passed on: SMOKE 511, golden 2/8/4/24, equivalence 8/14/6, vision 370 + 1 skipped, web 85, BW_EXIT 0, 0 survivors.
  - No separate post-merge run.

### Notes added at merge (reviewer)

- **F1, not measured.** On new live runs the KEGG SID no longer feeds the `pubchem_cid_exact` PathBank match or the corroborating-id count. This removes wrong matches such as SID 3334 -> fenbendazole. It could also drop an accidentally right PathBank match where the row itself holds the SID (e.g. isochorismate 4141), but only when `kegg_id_exact` also misses. The A/B replays stored payloads and cannot show this. The two fixture replays are unchanged.
- **F2, open question.** 23 of the 70 removals override a PathBank row's own `pubchem_cid`: isochorismate 4141 x17, SEPHCHC 51090848 x3, phytyl pyrophosphate 7791 x2, farnesyl phosphate 135626581 x1. The SID-series evidence makes a real-CID coincidence very unlikely, but it has not been checked against PubChem.
  - Option: a one-time PubChem lookup of these 4 values (open question 3(b)), about 10 minutes.
  - These are also PathBank data errors worth reporting upstream.
- **F3, open question.** ChEBI "PubChem" database links are still taken as CIDs (`enrich_entities.py:700-701`, `clean_model/fill/sources.py:102`). It is unchecked whether ChEBI gives SIDs there. The cached ChEBI records carry none today.
- **F4.** The farnesol re-record ran without `-I` (PYTHONHASHSEED); this is disclosed and accepted.
