VERDICT: CHANGES
Reviewed: oq/OQ-14-abbreviations 7fc669f1..361a5c70 (code commit 09bf5cbf; 361a5c70 adds docs only)

Findings (most severe first):

  [blocking] src/t2pw/mapping/compound_confirm.py:280-293, used at src/t2pw/mapping/map_ids.py:7797 and :7826:
  `full_name_related` keeps a different molecule, and in the API branch it files the hit as "confirmed".
  The rule exactly: split the paper's full name and each candidate name (`name` plus `synonyms`) into casefolded words
  (`[^\W_]+`, Greek letters spelled out). The hit is "related" when one word set contains the other and the smaller
  set has a purely alphabetic word of 5 or more letters. Real PathBank candidates carry no `synonyms` key
  (map_ids.py:1134-1140, 2817-2823), so in practice only the candidate's own name counts. The rule keeps a hit in two
  places. (a) PathBank results: abbreviation strength 1, and the full name picks no single PathBank row (it names none,
  or there is a tie). (b) API results (ChEBI/KEGG/HMDB): always, because there is no strength or full-name-choice step,
  and the note then says `decision: "confirmed"`, although the function's own docstring says "It is NOT a
  confirmation".
  I ran the real function on 51 pairs where the hit is a different molecule
  (`C:/t/vis-runs/scratch/oq/review-OQ-14/probe_related.py`, run through bounded_run, 0 survivors). It keeps 29 of
  them. Kept: carbamoyl phosphate -> Phosphate; acetyl phosphate -> Phosphate; acetyl coenzyme A and succinyl coenzyme A
  -> Coenzyme A; N-acetyl-L-glutamate -> L-Glutamate; N-acetyl glutamate -> Glutamate; arginino succinate -> Succinate;
  dihydro-artemisinic acid -> Artemisinic acid; glucose 6-phosphate -> Glucose; fructose 1,6-bisphosphate -> Fructose;
  SN-38 glucuronide -> Glucuronide; estradiol (17-)glucuronide -> Estradiol; uridine diphosphate glucuronic acid ->
  Glucuronic acid; methyl jasmonate -> Jasmonate; methyl salicylate -> Salicylate; trimethylamine N-oxide ->
  Trimethylamine; hydrogen peroxide -> Hydrogen; carbon monoxide -> Carbon; oxidized glutathione -> Glutathione; reduced
  flavin adenine dinucleotide -> Flavin adenine dinucleotide; 5-methyl-tetrahydrofolate -> Tetrahydrofolate;
  adenosine 5'-monophosphate -> Adenosine; S-adenosyl-L-homocysteine -> L-Homocysteine; homocysteine thiolactone ->
  Homocysteine; 10-hydroxy camptothecin -> Camptothecin; phosphatidylcholine -> 1-Palmitoyl-2-oleoyl-PC; menaquinone ->
  Menaquinone 7; ubiquinone -> Ubiquinone-10.
  Dropped only by accident of spelling: acetyl-CoA -> CoA ("coa" is 3 letters); N-acetylglutamate -> Glutamate (one
  word); argininosuccinate -> Succinate; pimeloyl-CoA -> Pimelic acid; SN-38 glucuronide -> SN-38; inorganic
  pyrophosphate -> Phosphate; dihydroartemisinic acid -> Artemisinic acid. The same pair is dropped or kept depending on
  a hyphen or a space.
  Failure scenario: a paper writes "carbamoyl phosphate (CP)", and "CP" is a PathBank synonym or curated short name of
  a phosphate row (strength 1). If the full name names no single row, the result is `kept`, and the SBML asserts
  phosphate's ids for carbamoyl phosphate. That is the defect this task exists to remove, now under a rule that approves
  it. It also contradicts brief rule 1 ("a match on the abbreviation alone does not confirm it") and both
  product-owner rulings: matching must be accurate and never a guess, and full names and identifiers decide, not a
  short symbol.
  What it buys: nothing on the four study runs. Of the five full-name decisions in `study_runs_impact.json`, none turns
  on it: DHAA and ART are `related=false`, and DAPA and FPP are confirmed. Urea_cycle's Pi has no full-name pair in its
  paper (its final row has no `full_name` note). The only beneficiary is the unit-test case "inorganic phosphate (Pi)".
  No neutral-qualifier vocabulary exists to reuse. Grep of `src/t2pw/mapping` finds no list of words such as
  "inorganic", "free" or "total". `compound_confirm` normalises only case, punctuation, Greek letters, one stereo
  prefix, -ic acid/-ate, alpha-/2-, keto/oxo, p-/4- and -P/-phosphate. `_WHOLE_NAME_BAD` lists ester, salt, ion and
  similar words, but those change the molecule. `pipeline/cofactor_policy.py:48` and `vision/currency.py:38` are
  per-molecule tables. Identifier agreement needs the network for the full name. So no sound general rule exists.
  Fix:
  - Delete `full_name_related` and both uses. At map_ids.py:7826, remove the `kept` return: a strength-1 hit the full
    name does not confirm falls through to `refused`. At map_ids.py:7797, keep only `confirm_candidate`.
  - Update `tests/test_vis19_full_name_match.py::test_pi_keeps_the_base_result`, exactly as the brief's Check section
    directs, and list the edit in the RESULT doc. Old assertion: Pi keeps 1104, decision in ("", none, kept,
    confirmed). New assertion: "inorganic phosphate (Pi)" ends refused, unmapped, with `refused_candidate` 1104.
  - Rewrite `test_which_full_names_are_related` as negative cases (glucose 6-phosphate / Glucose, carbamoyl phosphate /
    Phosphate refused).
  - Cost: Pi loses its id only when a paper spells it "inorganic phosphate (Pi)". Zero rows change on the four study
    runs.
  - If the orchestrator wants Pi kept, use the codebase's existing mechanism for this residue, not a heuristic: one
    reviewed `same` row ("inorganic phosphate", 1104) in `data/compound_confirmations.json`. `confirm_candidate` then
    returns "reviewed" and `_apply_full_name` returns `confirmed`. That file is outside the brief's boundary and needs
    the orchestrator's sign-off. By reading the COFACTORS parameters, the strict rule changes no other existing test:
    ATP, CoA and NADP+ are confirmed, NADPH is strength 2, and NADH, PPi and GSH have no pair.

  [blocking] src/t2pw/mapping/map_ids.py:7799-7805 and :7845-7870 (both refusal branches): the refusal is not
  recorded where the pre-freeze resolver looks, so for an abbreviation longer than 4 characters the refused record
  comes back.
  `_apply_full_name` clears the ids and writes only `mapping_meta.full_name.refused_candidate`. Pre-freeze
  (`pwml/compound_resolution.py:_resolve_compound_rows`) then sees a row with no legacy id. It runs
  `PathWhizCompoundResolver.resolve` on the bare abbreviation (`pwml/db_resolver.py:362-385`):
  `exact_short_name_or_synonym` finds the same row the abbreviation hit and returns it as matched at 0.70.
  `_db_match_rule_decision` admits it whenever `_abbreviation_length` > 4 (compound_resolution.py:498-504). The C-078
  veto that exists for exactly this case (`_restored_refused_namespaces`, :587-604) reads only
  `mapping_meta.rejected_mapped_ids`, which this change never writes. The admitted match is applied even below the
  0.85 floor (:889-891): `apply_compound_db_resolution` stamps the refused id and renames the row to the refused
  record's name (db_resolver.py:458-471). The D-W12 final id fill runs first (`service/final_payload.py`). It refuses
  exact-synonym hits only for all-capitals names of 2-5 letters (`_short_abbreviation`), so a mixed-case abbreviation
  can also be re-filled by name.
  Failure scenario: the test's own XKT shape, with a 5-character abbreviation. A paper writes "xylokinetic thioester
  (XKTAB)", and a different PathBank row has the short name XKTAB. Mapping refuses it; pre-freeze matches XKTAB ->
  that row (admitted, normalized length 5); final_mapped.json and the SBML carry the refused record's ids and name.
  DHAA itself (length 4) is safe: the D-028 short-abbreviation guard catches it.
  Fix, inside `_apply_full_name`: on every refusal, merge the refused ids into `row["mapping_meta"]["rejected_mapped_ids"]`.
  For PathBank that is `w["mapped_ids"]` plus `pathbank_compound_id`; for the API branch it is `got`. This is the shape
  the name gate already writes (map_ids.py:7463-7467), and the caller (map_ids.py:13000-13019) does not overwrite the
  key. Add a test that `compound_resolution._admit_db_identity(row, match)` for that row returns
  `db_match_would_restore_refused_identifiers`.

  [should-fix] src/t2pw/mapping/map_ids.py:7810-7812 (strength 2), a gap that is stated but not closed. Strength 2 is
  assigned when `confirm_candidate({"name": abbreviation}, w)` is "name" or "reviewed": the abbreviation equals the
  mapped row's own PathBank primary name (candidates carry no synonyms), or a reviewed `same` row exists (only
  phosphoribosylamine has one today). Such a hit is kept before `full_name_choice` runs, so even a full name that
  positively names another row cannot move it. PathBank does name rows by bare symbols: the VIS-19 fixture copies the
  real row 109260 "Pi". So if a row named "DHAA" existed and were the unique hit, DHAA would be kept as in the base.
  On the four runs no strength-2 abbreviation occurs (DHAA -> 977 is strength 1). Closing this needs NADPH's
  Schwartz-Hearst problem solved first (the full name it extracts names NADP), so record it under Open questions in
  the RESULT doc, with a test that pins today's behaviour, rather than leave it implicit.

  [should-fix] src/t2pw/mapping/map_ids.py:13005-13006 (outside the boundary, so this is a report): the refusal record
  is lost when the row is renamed before Stage 6. This happened in the artemisinin run: the saved `dihydroartemisinic
  acid` row's lineage says Stage 2 ended novel, and 977 arrived as a carried `pathbank_compound_id` at Stage 6. Stage 6
  maps the full-name row, `_paper_full_name` returns "", and `mapping_meta.full_name` is popped. With this change the
  folded row reaches final_mapped.json unmapped with no `refused_candidate` and no word of why. Brief rule 2 wants that
  reported. The `rejected_mapped_ids` fix above survives the pop. I could not locate the step that folds the DHAA row
  into the full-name row (see Not checked).

  [should-fix] docs/output_quality/results/OQ-14.md:65-68: the artemisinin -> 40648 origin is described wrongly. It is
  not "an ambiguous fuzzy match on its own name" that mapping kept: Stage 6 left the row ambiguous (candidates 40648 0.43,
  40654 0.43, 9897 0.35, no id stamped). For the follow-up task:
  - The id enters at pre-freeze: `_resolve_compound_rows` (compound_resolution.py:821) calls `_db_id`, whose
    `_first_nonempty` (:123-141) falls back to `mapping_meta.candidates[0].pathbank_compound_id` on any row. The
    function then stamps that id as `legacy_pathwhiz_id_unverified` at 0.85; the saved row shows `db_status:
    legacy_id_unverified`, `db_id 40648`.
  - `short_name` DHAMN comes from enrichment `_promote_compound_fields` (enrich_entities.py:1394-1400), which reads
    candidates' short names on an unmapped row.
  The same fallback stamps candidates[0] on every `none` / ambiguous abbreviation row (the L-OPS shape) whatever its
  full name says.

  [nit] RESULT doc, "Existing tests edited: None". This is true, but only because the deviation was built so the Pi
  test would not need the edit the brief prescribed. The RESULT should say that plainly. Its single leak example
  (glucose 6-phosphate) understates the leak: 29 of 51 probes.

Checked and found sound:
- Boundary: the diff touches only `_apply_full_name` in map_ids.py, compound_confirm.py (one new function plus a word
  helper), a new `tests/test_oq_14_abbreviations.py`, and docs/evidence. No golden-seam file and no existing test is
  edited. No cache, secret or `*quarantine_report.json`, no new dependency, no network or LLM call.
- No molecule, abbreviation or id is hard-coded in the code. The three named branches are closed by rule apart from the
  `full_name_related` exemption: `none` now applies only when no id was mapped, `kept` applies only to strength 2 or
  strength 1 plus related, and the API branch is judged.
- `not_checked` (mapped database id not among the candidates): every PathBank resolver path that returns `mapped`
  includes the chosen row in `candidates` (map_compound :2832-2854, `_compound_result_from_row` :1134-1150,
  map_compound_by_ids :1740-1753, `_map_compound_by_pathbank_id` :1283). It cannot occur from the current resolver; at
  most a stale cache entry could reach it.
- Refused rows: `candidates` are emptied, so the pre-freeze candidates[0] fallback and enrichment (keyed by ids,
  `_compound_candidate_ids` :1700-1722) cannot bring an id back. Row ids of the refused record come off the top-level
  fields as well (`_clear_row_ids`; `test_a_carried_wrong_id_comes_off_too`). A row still named by the abbreviation is
  re-judged at Stage 6, because paper text is passed to both Stage 2 and Stage 6 (postpipeline.py:645, :1413).
- `resolve_mapping_gaps` (map_ids.py:13359) would re-map the bare name with no full-name check, but only the Streamlit
  "Run DB gap resolution" button calls it, and the app passes no paper text. It is not on the batch path.
- Golden-seam and equivalence files are not affected: the whole path is gated by `if full_name:` (map_ids.py:12994),
  which needs `final_payload_paper_text`, and none of the seven files references paper text. The no-full-name test
  asserts `row == base`.
- Tested tree = committed code: map_ids.py was last written 23:00:27, compound_confirm.py 23:00:09, the test file
  00:33:25. The final run started about 00:33:37 (it closed 00:38:41 after 304 s). The worktree is clean, so working
  files equal 09bf5cbf (committed 00:39:06). 361a5c70 only adds the RESULT doc and impact JSON. The f1 run (23:17) also
  ran on the final source. The f1 failure `test_compatibility_default_keeps_stage6_structural_cleanup` appears
  identically on another tree without OQ-14 (`logs/oq/oq10-b1.log`, HEAD 2ab0f09a) and is in protein cleanup this diff
  does not touch.
- Tests: on the base, 5 of 9 fail. Both central tests fail there (DHAA refused; weak short-name hit dropped), as do the
  carried-id, API and related tests. The 4 that pass on the base are `test_a_full_name_that_confirms_the_record_keeps_it`
  (guards against over-refusal) and the 3 parameters of `test_an_abbreviation_with_no_full_name_is_unchanged` (brief
  rule 4).
- The defect is reproduced from the saved run: artemisinin `dihydroartemisinic acid` carries 977 (HMDB0001264, C00425,
  17242), and the delivered `final-1205b/artemisinin.sbml` asserts CHEBI:17242 / C00425 / HMDB0001264 with matchType
  `legacy_pathwhiz_id_unverified`.
- Downstream label: no code outside `mapping/` reads `full_name`. A refused abbreviation row is drawn and exported
  under its short name ("DHAA"), where the base showed the wrong record's canonical name. This matches VIS-19's "label
  may stay short". Brief rule 2's "keeps the paper's full name" is met only as a record in
  `mapping_meta.query.full_name`, not as the label (RESULT open question 2). The real artemisinin row is already named
  "dihydroartemisinic acid".
- The temporary worktree `C:/t/bt/oq14-base` is gone: it is absent from `git worktree list` and from disk. Only the
  basetemp dirs `oq14-base-run`, `oq14-f1` and `oq14-final` remain.

Not checked:
- Live behaviour. There is no DB and no network, and Stage-2 outputs are not saved, so the four-run effect is taken
  from the implementer's replay plus my reading. It is not re-run.
- The exact step that folds the `DHAA` row into `dihydroartemisinic acid` between Stage 2 and Stage 6. It is not in
  `process_normalizer`, `final_payload_merge` or `map_ids` protein folding as far as I read; the audit or curator patch
  is likely. If that step does its own name lookup, the fix may not reach the artemisinin output.
- Whether the D-W12 ChEBI fill finds a wrong-molecule synonym for a real mixed-case abbreviation (it needs the network).
- Whether the drawing applies the VIS-18 writer guard to candidates[0] fallback ids.
- The nine older showcase pathways.
- My scripts (`inspect_runs.py`, `dump_row.py`, `row_ids.py`, `probe_related.py`) are in
  `C:/t/vis-runs/scratch/oq/review-OQ-14/`. Each ran once through bounded_run.py with 0 survivors. No command was
  denied or hung.
