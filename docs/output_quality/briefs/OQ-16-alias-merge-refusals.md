# OQ-16 (Sonnet, high effort): the Stage-3 alias merge keeps the refusal record of the row it folds in

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Source: OQ-14 review 3
(`docs/output_quality/evidence/OQ-14/review-3.md` lines 8-37, the first finding, and its probe
`C:/t/vis-runs/scratch/oq/review3-OQ-14/fold.py` / `fold.out`, read only). Worktree `C:/t/oq/OQ-16`, branch
`oq/OQ-16-alias-merge`, cut from `oq/integration` @ `bc344d66` (OQ-14 and OQ-15 are both merged there).
Scratch `C:/t/vis-runs/scratch/oq/OQ-16/`.

All line numbers below are for `bc344d66`.

## Defect

When Stage 3 folds two rows of one entity into one (an abbreviation row such as "DHAA" and the paper's full-name row
"dihydroartemisinic acid"), and the **full-name row comes first**, the folded row loses the abbreviation row's refusal
record: `mapping_meta.rejected_mapped_ids`, `mapping_meta.full_name` (with `refused_candidate`) and
`mapping_meta.identity_admission`. The refused id itself does not come back (the abbreviation row had it cleared
before the fold), but everything downstream that reads the record sees a row that was never refused:

- OQ-15's honouring of refused ids (`compound_resolution.py:480-508`, `:706`) and the D-W12 fill rule in
  `service/final_payload.py` read only the surviving row's `mapping_meta`. A later step that re-adds the id (gap
  resolution, enrichment, a name lookup on the abbreviation) is no longer stopped on this row.
- OQ-14's rule 2 ("reported with the candidate that was refused and why") is lost before Stage 6, so the shipped
  row is unmapped with no reason.

A refusal that disappears is a wrong id waiting to come back: the drawing merges and grounds nodes on ids, and the SBML
states them.

## Cause (verified)

**Verified by reading and by running the real function offline.**

`src/t2pw/pipeline/process_normalizer.py:685-724` `_merge_dicts_keep_existing(primary, extra)` deep-copies `primary`
and then visits `extra`'s keys:

- `:701` `if key not in out` copies a key only when the primary lacks it;
- `:704`, `:711`, `:716` special-case `evidence`, `mapped_ids` and string lists;
- `:722` otherwise copies a value only when the primary's value is **blank** (`_is_blank`: None, empty string, empty
  list, empty dict).

`mapping_meta` is a dict that every mapped row has and that is never empty, so `mapping_meta` of the extra row is
discarded whole whenever the primary has one. The refusal record lives only inside `mapping_meta`
(`map_ids.py:7422`, `:7467`, and OQ-14's `_apply_full_name` `reject()`), so it goes with it. When the abbreviation row
is the primary the record survives (the primary's `mapping_meta` is kept whole); when it is the extra it is lost. The
result depends on payload order, which is not a rule anyone chose.

Where it runs: `normalize_process_payload` (`process_normalizer.py:5643`, called at `pipeline/postpipeline.py:769`
after Stage 2 `map_payload` at `:636`) calls `_dedupe_named_rows` (`:727-742`, `by_norm[norm] =
_merge_dicts_keep_existing(current, row)`, first row seen is `current`) at `:939`, `:954`, `:1146`, `:1572-1580`,
`:1917-1918`, `:2753-2755`, `:5380-5381`, `:5619` for compounds, proteins, complexes and nucleic acids. The alias
rewrite runs first and gives both rows one name, so "DHAA" and "dihydroartemisinic acid" reach the dedupe as one key
(the saved runs record the folds in `initial_stage3_gate_report.json` `alias_example_mappings`, for example urea
`cGMP`/`cyclic GMP`, `NO`/`nitric oxide`).

Every caller of `_merge_dicts_keep_existing` (grep over `src/` and `tests/`, whole repo, `bc344d66`): only two.

1. `process_normalizer.py:741` `_dedupe_named_rows` (above), many call sites, all Stage 3.
2. `pipeline/strict_quarantine.py:2078` `kept.update(_merge_dicts_keep_existing(kept, row))` in the D-120 name-form
   merge (rows of one kind spelled differently under one key; `kept` = first row), imported at `:89`. Same loss,
   same order dependence. It goes through the same function, so one fix covers it.

No test references `_merge_dicts_keep_existing` by name (grep of `tests/`). `ir._dedupe_named_rows` (post-freeze,
`pwml/ir.py`) is a different function with its own rules (first wins, duplicate refusal); it is **not** this defect and
is not changed.

**Reproduced, cheap:** `C:/t/vis-runs/scratch/oq/OQ-16/repro.py` (run through `bounded_run.py`, 0 survivors, offline,
tree `bc344d66`, not committed) on the real function with two rows of the OQ-14 shape (abbreviation row carrying
`mapping_meta.rejected_mapped_ids = {pathbank_compound_id: "977", kegg: "C00425"}`, `full_name.refused_candidate`,
`identity_admission`; full-name row with `mapping_meta` holding only `resolution` and `candidates`):

| order | surviving `mapping_meta` keys |
|---|---|
| full-name row first | `candidates`, `resolution` only: refusal record gone |
| abbreviation row first | `full_name`, `identity_admission`, `rejected_mapped_ids`: record kept |
| `_dedupe_named_rows` over the two rows, full-name row first | `candidates`, `resolution` only: refusal record gone |

Review 3's own probe (`fold.out`, on the OQ-14 shapes taken from the saved artemisinin lineage) shows the same
(`rejected None`, `refused_candidate False` when the full-name row is first).

**Not verified, and how it limits the check below:** the saved study runs (2026-12-04) predate OQ-14, and Stage 2's
output is not saved (`merged_payload.json` is the pre-Stage-2 payload: 0 rows with `rejected_mapped_ids` in all four;
`final_mapped.json` is post-fold). So the real loss cannot be replayed from the saved files; the proof is the
function run on the real shapes plus the unchanged-output check below, and the live runs (OQ-80) show the rest.

## Required behaviour

1. **One change, in `_merge_dicts_keep_existing`.** When `primary` and `extra` both carry `mapping_meta` as a dict,
   the primary's `mapping_meta` stays as it is, and these three keys are carried over from `extra`'s `mapping_meta`
   when the primary has no value for them (blank counts as none):
   - `rejected_mapped_ids`: **merged**, primary's entries win on a key clash. Entries are `namespace -> str` (the
     shape `map_ids.py` writes); keep each value as written. Skip an entry whose normalized value the **primary row
     itself ships as an id** (top level, `mapping_meta` scalar or `mapped_ids`; compare through
     `compound_resolution._id_namespace` and `_refused_value` (as `honoured_refused_ids` does, `:482-495`):
     `"42280"` equals `"CHEBI:42280"`): the primary was
     mapped by its own name, and a refusal made for the other name must not strip an id its own name earned. This is
     the only case where the carry is narrowed; say so in the docstring. Open question 1 asks whether to narrow it.
   - `full_name` (OQ-14's note, incl. `refused_candidate`): carry whole. If both have one, the primary's stays.
   - `identity_admission` (`withheld`, `details`): carry whole, same rule. OQ-15's answer 1 reads
     `identity_admission.details[]` to decide which refusals are honoured, so a carried `rejected_mapped_ids`
     without it would change which ids OQ-15 honours.
   Nothing else in the extra's `mapping_meta` is copied (its `candidates`, `resolution`, `chosen_rule`, scalar ids
   belong to the abbreviation's own mapping and would mislabel the folded row). Every other key's behaviour is
   byte-for-byte as today.
2. **No order dependence for the record.** Abbreviation row first (primary): unchanged, the record stays. Full-name
   row first: the record is now carried. Same record either way.
3. **Both callers get it with no edit to them.** `_dedupe_named_rows` and `strict_quarantine.py:2078` are not
   touched. Entity kind is not tested: proteins and complexes with a refusal (`eNOS` `uniprot` is one in the study
   data) are carried the same way. OQ-15 honours refusals on compounds only; this task changes nothing about that.
4. **Never invent, never un-refuse.** The change only adds refusal records; it adds no id, no candidate, no name and
   removes nothing. A row with no refusal record on the extra side comes out byte-identical to today.
5. The drawing and the SBML still come from one payload; the study check below covers both.

## Boundary

`src/t2pw/pipeline/process_normalizer.py` (`_merge_dicts_keep_existing` and, only if the normalization helper needs
it, one small private function beside it) and `tests/test_oq_16_*.py`. Nothing else. In particular **do not change**:

- OQ-15's `_first_nonempty` guard and `_db_id` (`pwml/compound_resolution.py`, `pwml/ir.py`), the legacy-id branch
  strip, `honoured_refused_ids` (`:480-508`), the D-W12 fill rule in `service/final_payload.py`, or any other merged
  refusal handling (name gate, identity admission, class-term withholding, the C-078 veto, OQ-14's
  `_apply_full_name` in `mapping/map_ids.py`);
- `_dedupe_named_rows` and `strict_quarantine.py` (callers, covered by the one change);
- `ir._dedupe_named_rows`, `canonical_hash.py`.

If the right fix needs any other file, stop and write it up as an open question. No existing test is expected to
change (none names the function); if one breaks, report it with old and new assertion rather than editing it.
Golden-seam files are never edited. Biology code may change on this track (D-OQ2) but no output may get worse: this
change only adds a record that was lost.

## Check

- `tests/test_oq_16_alias_merge_refusals.py`, no database, no network, no LLM, no pipeline run:
  - the three-row table above as tests: full-name row first and abbreviation row first both end with the same
    `rejected_mapped_ids`, `full_name.refused_candidate` and `identity_admission`; and through `_dedupe_named_rows`;
  - a primary with its own `rejected_mapped_ids` (merged, primary wins on a clash) and its own `full_name` (kept);
  - the narrowing: primary ships `chebi 42280` (or `CHEBI:42280`) and the extra refuses `chebi "CHEBI:42280"`: that
    entry is not carried; a different refused entry on the same row is;
  - a primary with no `mapping_meta` at all, and one with `mapping_meta == {}`: the extra's `mapping_meta` copied as
    today (unchanged behaviour pinned);
  - nothing else from the extra's `mapping_meta` crosses (`candidates`, `resolution`, `chosen_rule`, a scalar
    `pathbank_compound_id`); no refusal on the extra: result equal to today's (build the expected value by hand);
  - a protein row (`uniprot` refusal) carries the same;
  - the strict_quarantine caller: a payload with two same-key rows of one kind, the later one refused, through the
    D-120 name-form merge function (`strict_quarantine._spell_references_canonically`, `:2040-2086`): the kept row holds the record.
    If building that payload needs a pre-freeze run, build the two rows directly and call the function.
- Existing tests, run before and after, each must pass or fail exactly as on the base: `test_process_normalizer.py`,
  `test_process_normalizer_transport_states.py`, `test_research_mode_normalizer.py`, `test_orch797a_reference_key.py`,
  `test_orch797b_alias_and_family.py`, `test_orch797c_identity_key.py`, `test_c076_alias_holo_apo_identity.py`,
  `test_c122_db_first_alias.py`, `test_oq_14_abbreviations.py`, `test_oq_15_refused_ids.py`,
  `test_c078_refusal_durable_through_resolution.py`, `test_prefreeze_compound_resolution.py`,
  `test_compound_resolution_extraction.py` (report its known failures one by one, as on base), then the per-merge
  suite (`C:/t/vis-runs/suite2.sh`; golden-seam 2/8/4/24, equivalence 8/14/6/8 as for OQ-14). Mechanics per
  `TEST-RUN.md`; the golden digest and equivalence tests may not move.
- **No-output-gets-worse check on the study pathways, every changed id listed.** Write one script under the scratch
  dir that, for each of the four runs (RULES section 4): loads `merged_payload.json` and `final_mapped.json`, runs
  `_dedupe_named_rows` over every entity list (`compounds`, `proteins`, `complexes`, `nucleic_acids`), and with
  the base tree and with yours prints a digest per row (name, ids, whole `mapping_meta`). Expected, and to be
  confirmed by running: **no row changes** in any of the four, because no extra row there carries a refusal that
  the primary lacks. That is the point of the check: the fix touches only rows that fold a refused row into an
  earlier one. Also list the six refused rows now in `final_mapped.json`, which must be byte-identical before and
  after: biotin `7-keto-8-aminopelargonic acid` (kegg), biotin `dethiobiotin` (8 namespaces), urea `Water` (7),
  urea `eNOS` (uniprot, protein), artemisinin `dimethylallyl pyrophosphate` (kegg), artemisinin `artemisinic
  alcohol` (kegg). Then replay one payload per run through the check kit (`C:/t/vis-runs/oqkit/`, README there)
  on base and tip, drawing and SBML, and `oq_compare.sh` them: expected zero differences. If any id or status changes
  anywhere, stop: list it with its reason and why it is correct, or it is a defect in the fix. State plainly in the
  RESULT doc that the real fold (artemisinin "DHAA", biotin "DTB") cannot be replayed from the saved runs (Stage 2's
  output is not saved, the runs predate OQ-14) and is left to OQ-80.

## Not yours (report only)

- The abbreviation row's other fields that survive the fold when the full-name row is the primary (`short_name`
  copied when the primary lacks it, `synonyms` lists unioned): by design, unchanged.
- `mapping_meta` keys other than the three above that carry facts about the abbreviation row's own mapping and are
  dropped at the fold (for example its `candidates`): dropping them is right, not part of this defect.
- Refusals recorded outside `mapping_meta` (none found by grep of `map_ids.py` in `bc344d66`); if you find one, report it.

## Open questions (the orchestrator answers before dispatch; default if nothing is written here)

1. **Narrowing the carry.** (a, default) Skip a refused entry whose value the primary row itself ships as an id (cost:
   the record on the folded row is partial in that one case, and the doc says so). (b) Carry every entry and let OQ-15
   strip the primary's id (cost: an id the full name earned by its own name is removed because the abbreviation was
   refused, which makes output worse; reject unless the PO decides a refusal on either name wins). Default (a).
2. **Which mapping_meta keys cross.** The brief carries three. (a, default) exactly those three. (b) also
   `rejected_candidates` (class-term withholding writes it, `compound_resolution.py:431`): cost one more key, no
   known case in the study data. Default (a).

## Mechanics (binding, from RULES section 3)

- Commit code and tests first (one commit, explicit pathspec, message file `C:/t/vis-runs/msgs/oq-16-<n>.txt`,
  `git commit -F`). Then run tests on the committed clean tree only, through the queue (`C:/t/vis-runs/queue.sh`),
  with the command in a script file.
- Never `python -`, `python -c`, a heredoc into python, or `sed -i`. Scripts are files under your scratch dir.
- After starting a queued job, wait in the foreground with the Monitor tool until `BW_EXIT=` appears in its log.
  Never end your turn while a job waits for the lock or runs.
- Golden-seam test files are never edited. No LLM call, no network, no live DB in tests or replays.
- Docs (RESULT, evidence) in a separate commit. `git status --porcelain` clean of your files afterwards.

## Done when

- The code commit and the docs commit are on `oq/OQ-16-alias-merge`, the tree is clean, and the open questions are
  answered or carried in the RESULT doc with options and costs.
- `tests/test_oq_16_alias_merge_refusals.py` passes; each named existing test file passes or fails exactly as on the
  base; the suite shows no new failure and no golden digest or equivalence count moves.
- `docs/output_quality/results/OQ-16.md` holds: the cause as you reproduced it (the table, on your tree); the
  study-pathway before/after (all rows unchanged, or every changed id with its reason); the six refused rows
  byte-identical; the narrowing documented; what you tried that failed; what was not verified (the real fold).
  Evidence under `docs/output_quality/evidence/OQ-16/`, no file named `*quarantine_report.json`.
