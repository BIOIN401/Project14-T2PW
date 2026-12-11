VERDICT: APPROVE
Reviewed: oq/OQ-15-refused-ids 6ca7a06f..dcf40112 (code c1ff56a7, 6b9609bb; brief 8b89cb0f; docs dcf40112). Review round 1, independent.

Findings (most severe first):
  [should-fix] docs/output_quality/results/OQ-15.md:110-111 (section 5): two of the four moved golden digests remove a CORRECT id, and the RESULT doc does not say so.
    Failure scenario: a reader takes section 5 as "each move removes a wrong id". It does not.
    - runs_verify/2026-08-22_2147/.../PMC12096016/research, row `Fe3+` (paper name "ferric iron"): the removed kegg C14819 is Fe3+'s own KEGG id. It is the same
      value the row's own db_row 8133 "Fe3+" carries. It was refused by the Stage-6 name gate, `name_gate.reason no_shared_meaningful_token`, with no
      identity_admission detail. The row's own lineage calls that refusal "a lexical refusal, not a refutation". The RESULT says "I did not inspect this
      leg row's detail list". Honouring it is what answer 1(b) and the brief's pre-approved c078 edit require, so it is not a code defect of this diff.
      But the move is "a right id withheld by a lexical rule", not "a wrong id removed".
    - runs_verify/2026-08-25_1216/.../PMC12856317/strict, row `pyridoxal 5-phosphate`: on base the row shipped ONLY PathBank 1148. The other 8 ids were already
      withheld. 1148 leaked through the leftover scalar `mapping_meta.pathbank_compound_id` that identity admission left behind. "Loses all ids" overstates
      what changed.
    Fix: correct section 5 with these facts. If the product owner wants it, add an open question on name-gate `no_shared_meaningful_token` refusals that the row's
    own resolved record contradicts. Neither change touches code.
  [nit] src/t2pw/pwml/compound_resolution.py:485-500 (`honoured_refused_ids`): the "also filed under a wrong-molecule rule" test reads only
    `identity_admission.details[]`. A refusal by the name gate (`name_gate`), OQ-14 (`full_name.refused_candidate`) or the class-term rule has no detail entry.
    Failure scenario: one (namespace, value) refused by OQ-14 and then, on a later map pass after gap resolution put it back, filed by identity admission
    under `identity_not_supported_by_source` only. It would be exempted and shipped. By reading this cannot happen on a single pass: both `_apply_full_name` and the
    name gate strip the id before admission runs, and admission only withholds ids still on the row. Corpus scan (120 final_mapped.json: tracked
    runs*/ plus the 4 study runs): 0 rows have an exempted id together with a name-gate reject, full-name refusal or class term.
  [nit] tests/test_oq_15_refused_ids.py:155 together with final_payload.py:229: when the row refused CHEBI:x and the fill finds x by exact LABEL, the chebi is refused
    (`refused_id_value`), but the KEGG/HMDB cross-references derived from that same refused entry are still written. The test pins this as intended. The brief's
    rule ("no fill writes a value the row refused") is met literally. Under wrong-molecule semantics the derived xrefs come from the same wrong entry.
    No real case was found.
  [nit] compound_resolution.py:539-553: a refused top candidate is rewritten inside `mapping_meta.candidates[0]` (all its ids popped), so the audit record of what
    mapping saw is altered. The report's `withheld` then lists ids that never shipped (PLP: 9 listed, 1 shipped on base).
  [nit] compound_resolution.py:142-143: an unconfirmed top candidate is dropped with no report entry. The behaviour is the same as the old ir.py guard;
    `resolution.status ambiguous` and the candidate list stay on the row, so nothing is lost from the record.

Checked and found sound:
- Diff boundary: only compound_resolution.py, ir.py (import line, its own `_first_nonempty`/`_db_id`/`confirm_candidate` import removed), final_payload.py (`_plan`),
  tests/test_oq_15_refused_ids.py, the two listed assertions, and docs. No golden-seam file. No cache, secret, `*quarantine_report.json`, new dependency, network or LLM call.
  Fatal ruff (E9,F63,F7,F82) is clean. The 4 F401 hits in ir.py are pre-existing (the same 4 on base).
- One guarded `_first_nonempty`: `ir._first_nonempty is cr._first_nonempty` and `ir._db_id is cr._db_id`. The body is identical to the old ir.py copy (guard included).
  `cr._to_int` / `_safe_*` are source-identical to ir's, which is why the leaf-helper test is now green. No test monkeypatches `ir.confirm_candidate`. All three pre-freeze
  callers route through the shared copy: the `_resolve_compound_rows` legacy branch :935, `prefreeze_resolution._project_db_identity` :794 (imports `_db_id`), and
  `_normalize_compound_external_ids` :241. No import cycle: compound_confirm imports only stdlib and t2pw.paths.
- Mutation check (scratch copy of 6ca7a06f with head sources, one mutant at a time, queue, 0 survivors). Head: 11/11 pass. Without the guard, the
  artemisinin and urea-Pi tests fail (40648 / 629 come back). Without the strip step, 2 tests fail. Without `refused_row_synonym_match`, 1 fails. Without
  `refused_id_value`, 1 fails. Each required behaviour has a test that fails without it.
- Artemisinin 40648 / urea Pi 629 give no id, and Pi does not get 1104 (tests plus the worker's replay-diff). Confirmed rows keep their ids (ornithine 140 test; the replay
  shows the seven confirmed urea rows unchanged).
- Strip step against answer 1(b), on real rows: biotin dethiobiotin, urea Water and artemisinic alcohol are filed only under `identity_not_supported_by_source` and
  keep their ids. Scan: the strip acts on 6 of 42 refusal-bearing rows in the corpus (5 PLP rows of PMC12856317 under `cofactor_role_used_by_no_reaction`,
  1 Fe3+ name-gate row). Nothing acts on the four study runs.
- PLP / `cofactor_role_used_by_no_reaction`: a correct refusal, and no output got worse. The rule (identity_admission.py:664-670) withholds a used-by-no-reaction
  cofactor's accessions on purpose. On base, 1148 leaked only through the leftover meta scalar that identity admission did not pop, which is exactly the
  upstream leak item 2 of the brief targets. I replayed the leg myself (legacy rows rebuilt to their pre-freeze state, NO_DB_RESOLVER, base vs head), then
  built the served SVG and SBML the kit's way. Both are byte-identical base vs head: PLP is in `t2pw:unusedEntities` with no ids either way, and the drawing
  does not use PathBank ids. No fix required. Exempting the rule (one constant) remains open to the product owner as a policy choice; it is not needed for correctness.
- Fe3+ leg, same replay and build: SBML and SVG byte-identical base vs head. Ferric iron is not in the served SBML or drawing, so the lost C14819 changes no deliverable.
- Golden digest moves PMC12312563 (`intermediate I/II`: 41270 / 43200 are peptidoglycan lipid intermediates, but in this MenD paper they are MenD intermediates)
  and PMC12444477 (glycerol-3-phosphate -> 41019 a diacyl-glycerol-3-phosphate, PE -> 12946 Phytocassane E, PGP -> 43852 one acyl-chain species): wrong ids removed,
  nothing added. The config C stop changing to `AMBIGUOUS_RENAME_TARGET` is a test-resolver artefact. `_CannedDb._query` (test_compound_resolution_extraction.py:1019-1031)
  answers Glycine 78 to every query, so three rows freed of their wrong ids all "become" Glycine. The other four configs keep their
  `PWML_IR_DUPLICATE_NAMED_ROW` stop.
- Edited tests: test_compound_resolution_extraction.py:182-184 only adds `t2pw.mapping.compound_confirm` to the pinned import set. test_c078:334 is the
  brief's listed old rule (a refused kegg shipped through the legacy branch). The new assertion is an exact dict equality, so it is stronger, and the other legacy-branch
  assertions are unchanged.
- Subset claim: the 22 FAILED ids in the worker's base log (run on the worker's base tree at 6ca7a06f) against the 21 in the test runner's f1 log (dcf40112):
  identical names and identical short-summary lines, minus `test_leaf_helper_copies_are_source_identical_to_the_ir_originals`.
- OQ-14 interplay: OQ-14 is already merged (b8b80b41) and touches only map_ids.py and its own test, so there is no file overlap. I built a merge preview
  (`git merge-tree` of oq/integration + dcf40112, a scratch worktree, not a branch). On it: test_oq_15, test_oq_14, test_vis19 and the brief's 14 files give
  423 passed, 21 failed. The 21 are the same failure set as f1; OQ-14's and VIS-19's tests all pass. OQ-14's `reject()` writes
  `mapping_meta.rejected_mapped_ids` {namespace-as-in-mapped_ids: str}. `_id_namespace` and `_refused_value` read that shape (CHEBI:x == x, HMDB padding,
  1932.0 == 1932). OQ-14 files no `identity_admission.details`, so none of its refusals falls under the (b) exemption (see the nit above for the theoretical multi-pass case).
- `_plan`: the refused-row rule matches `exact_synonym*` (incl. `+charged_form`). The all-capitals rule is unchanged. A row without a refusal fills as before (test).
- Drawing and SBML on the four study runs: I byte-compared the worker's kit outputs myself (C:/t/vis-runs/out/oq/oq15-base vs oq15-head, trees at 6ca7a06f and 6b9609bb).
  All SVGs and the biotin, irinotecan and urea SBML are identical. Artemisinin SBML differs only in `matchType` "legacy_pathwhiz_id_unverified" -> "" on CHEBI:182445 / C09538,
  still `bqbiol:isRelatedTo`, because db_status is now `unmatched`, not `matched` (sbml.py:192). Urea Pi losing 629 changes neither deliverable (Pi had no other id).

Not checked:
- I did not re-run the full 89-leg golden sweep (base vs head). It was queued twice and was blocked for over 30 minutes by the queue's free-RAM gate (2-3 GB free, 4 GB
  required), so I cancelled it by PID. I reproduced the row changes of 2 of the 4 moved legs (PLP, Fe3+) by my own replay. The other two rest on the worker's
  `golden-moved-rows.txt` plus my reading of their candidate names.
- I did not run the full kit on the PLP and Fe3+ legs, for the same RAM gate. I built only the served auto SVG and SBML (generate(), the kit's calls) through bounded_run, one pathway at a time.
- Live ChEBI behaviour for "Pi" (`exact_synonym+charged_form`): stub only, as the RESULT states. I made no live-DB lookup of the two now-unmatched rows (OQ-80's job).
- Saved runs keep 40648 / 629 at tier 1 until they are re-run (the guard acts before the projection writes them). The brief already says this.
