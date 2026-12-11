# OQ-19 (Sonnet, high effort): Stage 6 keeps the refusal notes OQ-16 carries

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Source: OQ-16 review 2, finding 1
(`docs/output_quality/evidence/OQ-16/review-2.md`, on branch `oq/OQ-16-alias-merge`, merged as `93b0f967`; read only).
Worktree `C:/t/oq/OQ-19`, branch `oq/OQ-19-stage6-refusal-notes`, cut from `oq/integration` @ `8d4bc9b7` (OQ-16 and
OQ-20 are merged there; **OQ-17 is not**, see "OQ-17 interaction"). Scratch `C:/t/vis-runs/scratch/oq/OQ-19/`
(`repro.py`, `study.py` there are the brief author's probes; copy and extend, do not rely on them being kept).

All line numbers below are for `8d4bc9b7`.

## Defect

OQ-16 made Stage 3's alias fold keep the refusal record of the row it folds in (`mapping_meta.rejected_mapped_ids`,
`full_name` with `refused_candidate`, `identity_admission`). Stage 6 then throws part of that record away again:

1. **The `full_name` note is popped.** Stage 6 (`map_payload`) re-maps every compound. A folded row is named by the
   paper's full name ("dihydroartemisinic acid"); `_paper_full_name` only expands abbreviation-shaped names, returns
   "", and the loop deletes the row's `mapping_meta.full_name`. The shipped row is unmapped with the refused id gone and
   **no reason**: OQ-14 rule 2 ("reported with the candidate that was refused and why") is lost on the row that ships.
2. **The name gate overwrites the refusal ids.** When the name gate rejects a row at Stage 6 it assigns
   `meta["rejected_mapped_ids"] = removed` (the ids it just stripped) instead of merging into what the row already
   holds. Every id refused earlier (OQ-14's `reject()`, an OQ-16 fold) is erased from the record. OQ-15's honouring of
   refused ids and the pre-freeze C-078 veto read that record, so a later step can put the refused id back.

A refusal that disappears is a wrong id waiting to come back, and a shipped row with no reason is an unexplained gap.
`rejected_mapped_ids` is the thing the drawing's grounding and the SBML rely on staying refused; the note is the only
place the reason is written.

## Cause (each item: verified, or unverified with what is missing)

**1. The pop. Verified by reading and by running the real `map_payload`** (`repro.py` part A: `tests/test_vis19_full_name_match.py`'s
`_map` over its emulated PathBank; the text "The enzyme makes dihydroartemisinic acid (DHAA) from artemisinic acid.").

`src/t2pw/mapping/map_ids.py:13013` `full_name = _paper_full_name(name, paper_lexicon) if route["route"] == "compound" else ""`,
then `:13014-13021`:

```python
if full_name:
    result, full_name_note = _apply_full_name(compound, result, full_name, db)
...
if full_name:
    compound["mapping_meta"]["query"]["full_name"] = full_name
    compound["mapping_meta"]["full_name"] = full_name_note
else:
    compound["mapping_meta"].pop("full_name", None)     # :13021
```

`_paper_full_name` (`:7698-7719`) returns "" first thing when `len(name.strip()) > 4 and not re.search(r"[A-Z0-9]", name.strip()[1:])`
(`:7707`): a lower-case name longer than 4 characters is "not abbreviation-shaped", because Schwartz-Hearst also pairs
plain words. "dihydroartemisinic acid" is exactly that, so the row named by the full name never gets a full name, and the
`else` pops the note OQ-16 carried onto it.

Run on the real function, tree `8d4bc9b7`, both rows given the same three-key record:

| row name | `_paper_full_name` | `full_name` after Stage 6 | `rejected_mapped_ids` | `identity_admission` |
|---|---|---|---|---|
| `dihydroartemisinic acid` (the folded row) | `""` | **gone** | kept | kept |
| `DHAA` (the abbreviation row, control) | `dihydroartemisinic acid` | rewritten, `decision: refused` | kept | kept |

So the loss is specific to the row that carries the full name, which is the surviving row after every fold.

**2. The overwrite. Verified by reading and by running** (`repro.py` part B, `_enforce_shipped_identity_names` on a row
named "dihydroartemisinic acid" that ships ATP's ids and already holds `rejected_mapped_ids = {kegg: C99999, chebi: CHEBI:99999}`):
the gate rejects, and `rejected_mapped_ids` afterwards holds only the four ATP ids just stripped; both earlier entries
are gone. Two sites, same line shape: `:7467` (compounds, the ladder after the protein branch) and `:7422` (the protein
branch, `verify_real_protein_identity`). Both are reached from `map_payload` at `:13043` and `:13078` (compounds) and
`:12391`, `:12473`, `:12488`, `:12750` (proteins). **Not** an overwrite, for contrast: `_apply_full_name.reject()`
(`:7786-7789`, `reject()`) and `_withhold_identity` (`:11648-11650`) already merge (`{**prior, **new}`, `dict(prior).update(...)`).
These two assignments are the odd ones out.

`map_payload` runs three times over one payload: Stage 2 (`service/postpipeline.py:643`), gap resolution
(`service/rag_orchestration.py:770`) and Stage 6 (`service/postpipeline.py:1405`). The pop and the overwrite run in every
pass, so a note OQ-16 carries at Stage 3 meets the pop at the next `map_payload` over the folded payload.

**3. Where the data is. Verified (data) / not verifiable (the loss itself).** `study.py` (the four runs'
`merged_payload.json` against each run's `01_source_text.txt`): every abbreviation row whose pair names a compound is
**later** in the payload than the row named by its full name, i.e. the fold always lands in OQ-16's lost-record order
and the folded row is the full-name row:

| run | abbreviation row (index) -> full-name row (index) |
|---|---|
| artemisinin | `AA` (10) -> artemisinic acid (2); **`DHAA` (11) -> dihydroartemisinic acid (1)**; `ART` (12) -> artemisinin (0); `FPP` (13) -> farnesyl diphosphate (7) |
| biotin | `KAPA` (10) -> 7-keto-8-aminopelargonic acid (2); `DAPA` (11) -> 7,8-diaminopelargonic acid (3); `DTB` (12) -> `dethibiotin` (the paper's spelling; the row is `dethiobiotin`, 4) |
| urea_cycle | `ADMA` (46) -> asymmetric dimethylarginine (17) |
| irinotecan | no pair names a compound row |

For all of those `_paper_full_name(<full-name row>)` is `""`, so each would lose a `full_name` note at the pop whenever
the abbreviation row had been refused. The refused ones in the saved `final_mapped.json` (biotin `7-keto-8-aminopelargonic
acid` kegg C01092, biotin `dethiobiotin`, artemisinin `artemisinic alcohol`, `dimethylallyl pyrophosphate`, urea `Water`
and `eNOS`) show the record shape; no saved row holds a `full_name` note at all, because the study runs (2026-12-04)
predate OQ-14, and Stage 2's output is not saved. **The real DHAA loss therefore cannot be replayed from the saved runs.**
The proof is the real functions on the real-shaped rows above, the pairs from the real data, and the live runs (OQ-80).
Say so in the RESULT doc.

**4. Who reads the note. Verified (grep of `src/`).** `mapping_meta.full_name` is read by no consumer in `src/` (the only
code that touches it is `map_ids.py`'s writer and `process_normalizer.py:728-730`, the OQ-16 carry). It is an audit
record that travels in `final_mapped.json` and the lineage; its value is OQ-14 rule 2. `rejected_mapped_ids` is read:
`compound_resolution.py` (`honoured_refused_ids`, OQ-15), the C-078 veto, and `map_ids.py:11406,:11441` (lineage text).

## OQ-17 interaction (checked, verdict: independent; build against the base, correct with and without OQ-17)

OQ-17 (`oq/OQ-17-long-form`, worktree `C:/t/oq/OQ-17`, review APPROVE, **held for the product owner, not merged**) adds one
statement to `_paper_full_name`: after the existing checks, `return ""` when `len(full.split()) > sum(ch.isalnum() for ch in name)`
(refuse a long form with more words than the abbreviation has letters). Read from its diff (`git diff c48ff178..d63f795c`,
6 lines in `map_ids.py` plus one edited assertion in `test_oq_14_abbreviations.py`) and checked by running:

- **Does OQ-17 cover the dihydroartemisinic acid case? No.** Its rule sits **after** the `:7707` shape guard, so for the
  full-name row `_paper_full_name` still returns `""` on the first line and never reaches OQ-17's statement. `repro.py` run on
  a scratch merge of OQ-17 into `8d4bc9b7` gives the identical table above: the folded row still loses the note. The two
  changes fix different things: OQ-17 refuses fragments as long forms for **abbreviation** rows ("phosphatase releases
  inorganic phosphate (Pi)"); this task keeps a note on the **full-name** row. DHAA itself is unaffected by OQ-17
  (2 words <= 4 letters, kept).
- **Textual conflict? None.** `git merge --no-commit --no-ff oq/OQ-17-long-form` into a scratch worktree at `8d4bc9b7`
  (`C:/t/vis-runs/scratch/oq/OQ-19/mp`, outside the checkout) merges automatically. OQ-17 edits `map_ids.py` near `:7715-7723`
  and `tests/test_oq_14_abbreviations.py` near `:212-222`; this task edits `map_ids.py` near `:7422`, `:7467` and `:13021`
  and adds a new test file. **Do not edit `tests/test_oq_14_abbreviations.py`** (OQ-17 edits that file; an edit here, even a
  docstring, risks a conflict at merge).
- **Semantic interaction: a refused long form writes no note, so there is nothing to carry.** With OQ-17 fewer abbreviation
  rows get a `full_name` note (Pi, EV, GC-MS, ... get none); the rows that do (DHAA, KAPA, DTB, ADMA, AA, ART, FPP) are the
  ones this task protects, and OQ-17 does not change any of them (its own study table: 0 of 15/13/52/11 compound rows changed).
- **How to build so it is correct with and without OQ-17.** Touch nothing in `_paper_full_name`. Fix the pop where the
  `else` is (`:13021`), not in the function that returns `""`: the fix then depends only on "this row has no full name now
  and holds a refused note", which is true whatever the reason `_paper_full_name` returned `""` (shape guard, no pair,
  clause fragment, OQ-17's word count). The new tests must not assert anything about a long form's word count and must not
  import OQ-17's test file. The brief author's check, which the RESULT doc repeats: run `test_oq_19_*` and `repro.py` on the
  base tip and on a scratch merge of OQ-17 into it; both pass. If OQ-17 merges first this branch needs no change; if this
  merges first OQ-17 needs none.

## Required behaviour

1. **The pop (`map_ids.py:13021`).** When the row has no full name this pass and `mapping_meta.full_name` is a dict with
   `decision == "refused"` (the only decision OQ-16 carries), leave it in place. Any other existing note (`added`,
   `changed`, `confirmed`, `none`, or a non-dict) is still popped, byte-for-byte as today. When `full_name` is non-empty the
   note is still replaced by `_apply_full_name`'s (the abbreviation row's path, unchanged). `query.full_name` is not written
   for a kept note (the query is this pass's own). Nothing is invented: the kept note is exactly the one on the row.
2. **The overwrite (`map_ids.py:7467`, and `:7422` for proteins).** Merge instead of assign:
   `meta["rejected_mapped_ids"] = {**_safe_dict(meta.get("rejected_mapped_ids")), **removed}` (the gate's own entries win a
   key clash, as in `reject()`). Keep each value as written. A row with no prior record and an empty `removed` ends with
   `{}` exactly as today; a row with no prior record ends with exactly `removed` exactly as today.
3. **Nothing else changes.** Not `_paper_full_name`, not `_apply_full_name`, not the gate's verdict, not `rejected_candidates`,
   not `candidates`, not `identity_admission` (it already survives Stage 6; `repro.py` shows it kept). The refused id itself is
   never restored: the change only keeps records that exist.
4. **Both entity kinds, every pass.** The edits are in `map_payload`'s shared code, so Stage 2, gap resolution and Stage 6 get
   them with no change to the callers.
5. The drawing and the SBML still come from one payload; the study check below covers both.

## Boundary

`src/t2pw/mapping/map_ids.py`, only these places: the `else` at `:13021` (with the one condition it needs), and the
`rejected_mapped_ids` assignments at `:7422` and `:7467` in `_enforce_shipped_identity_names`; plus the new
`tests/test_oq_19_stage6_refusal_notes.py`. Nothing else. In particular **do not change**:

- `_paper_full_name` (OQ-17's file region), `_apply_full_name`, `process_normalizer._carry_refusal_record` /
  `_merge_dicts_keep_existing` (OQ-16, merged);
- `compound_resolution.py` (OQ-15), `service/final_payload.py`, `pwml/ir.py`, `canonical_hash.py`;
- `tests/test_oq_14_abbreviations.py` and every golden-seam file (see "Check").

If the right fix needs any other file, stop and write it up as an open question. No existing test is expected to change;
if one breaks, report it with old and new assertion rather than editing it. Biology paths may change on this track (D-OQ2),
but no output may get worse: this change only keeps a record that was lost.

## Check

- `tests/test_oq_19_stage6_refusal_notes.py`, no database, no network, no LLM, no pipeline run (use `test_vis19_full_name_match._map`
  and `FakeDb` as `test_oq_14_abbreviations.py` does, plus `_enforce_shipped_identity_names` directly). Each of these fails on base
  and passes on the fix, unless marked "pin":
  - a row named "dihydroartemisinic acid" with a refused `full_name` note, `rejected_mapped_ids` and `identity_admission`, through
    `map_payload` with the DHAA text: the note, the ids and the admission are all present afterwards (base: the note is gone);
  - the same record through `map_payload` with `paper_text=None` and with a text that never defines the name (no lexicon pair):
    the note is kept (OQ-17's reason for no full name is a third such case; the tests do not mention it);
  - an `added` / `changed` / `confirmed` note and a non-dict `full_name` on a row with no full name this pass: popped as today (pin);
  - the abbreviation row "DHAA" with a stale note and a real full name: the note is the new `_apply_full_name` one, not the old (pin);
  - end to end: build the two rows (abbreviation row with the OQ-14 refusal record, full-name row first), fold them with
    `process_normalizer._dedupe_named_rows`, then `map_payload` over the result: the single row holds the refused note, both
    refused ids and the admission, in both row orders;
  - the name gate: a row with a prior `rejected_mapped_ids` that the gate then rejects keeps the prior entries and gains the
    stripped ones (compound at `:7467`, protein at `:7422` with a `uniprot` refusal, the study's `eNOS` shape); the gate's own
    entry wins a clash; no prior record gives exactly today's `removed` (pin); empty `removed` with a prior record keeps it;
  - a gate that does not reject, and a row with no `mapping_meta` at all: unchanged (pin).
- Existing tests, run before and after, each must pass or fail exactly as on the base: `test_oq_14_abbreviations.py`,
  `test_oq_15_refused_ids.py`, `test_oq_16_alias_merge_refusals.py`, `test_vis19_full_name_match.py`, `test_vis18_accurate_fallback.py`,
  `test_orch764_class_term_not_narrowed.py`, `test_identity_evidence_hydration.py`, `test_identity_hydration_regression.py`,
  `test_c078_refusal_durable_through_resolution.py`, `test_map_ids.py`, `test_process_normalizer.py`,
  `test_compound_resolution_extraction.py` (report its three known failures one by one, as on base, they are not this task's),
  then the per-merge suite (`C:/t/vis-runs/suite2.sh`; golden-seam 2/8/4/24, equivalence as for OQ-16). Mechanics per `TEST-RUN.md`;
  no golden digest or equivalence count may move. Golden-seam files are never edited.
- **No-output-gets-worse check on the study pathways, every changed id listed.** One script under the scratch dir, run on base
  and on your tree for each of the four runs (RULES section 4):
  1. loads `final_mapped.json`, runs `_enforce_shipped_identity_names` over every compound and protein row with its saved
     candidates, and prints a digest per row (name, ids, whole `mapping_meta`). Expected, to be confirmed by running: **no row
     changes**, because no saved row has both a prior `rejected_mapped_ids` and a rejecting gate, and none holds a `full_name`
     note. Also list the six refused rows (biotin `7-keto-8-aminopelargonic acid`, `dethiobiotin`; urea `Water`, `eNOS`;
     artemisinin `dimethylallyl pyrophosphate`, `artemisinic alcohol`): byte-identical before and after;
  2. for each of the eight real fold pairs in the table above (rows copied from `merged_payload.json`; the abbreviation row
     given OQ-14's record for the id PathBank maps it to, where the emulated DB or the saved `candidates` show one; DHAA with
     `977` from `test_oq_14_abbreviations.py`), runs fold then `map_payload` (as the end-to-end test) on base and on your tree and
     prints, per pair, the keys and `refused_candidate` of the surviving row. Expected: base loses the note on every refused
     pair, yours keeps it; `mapped_ids` and `pathbank_compound_id` identical on both; no pair changes id or status. List each.
  Then replay one payload per run through the check kit (`C:/t/vis-runs/oqkit/`, README there) on base and tip, drawing and
  SBML, and `oq_compare.sh` them: expected zero differences (the kit replays `final_mapped.json`, so by construction it cannot
  see this change; say so and do not present it as proof of the Stage-6 behaviour). If any id or status changes anywhere,
  stop: list it with its reason and why it is correct, or it is a defect in the fix.
- With and without OQ-17: run `tests/test_oq_19_*.py` and `repro.py` on a scratch merge of `oq/OQ-17-long-form` into your
  tip (a detached worktree outside the checkout under `C:/t/vis-runs/scratch/oq/OQ-19/`, never committed, remove it with
  `git worktree remove --force` afterwards). Both must pass; state the result in the RESULT doc.

## Not yours (report only)

- `rejected_candidates` (class-term withholding) is overwritten the same way at `:7437` and `:7482` (`meta["rejected_candidates"] =
  candidates[:8]`) and not carried by OQ-16 (its open question 2b). No study case. Report if you see one; do not change it.
- The three carry limits OQ-16 review 2 left as nits (primary's soft refusal vs the extra's hard one, a carried
  `identity_admission.rules` list not filtered, `refused_candidate` kept when every refused id was narrowed): OQ-16's, not
  Stage 6's. The paper's typo `dethibiotin` (DTB) never matches the row `dethiobiotin`: an alias-gap question for the owner of
  Stage 1 and 3, not this brief.
- The pop also removes a `full_name` note of the other decisions; that is correct (the note is this pass's own judgement) and
  stays.

## Open questions (the orchestrator answers before dispatch; default if nothing is written here)

1. **Which notes survive the pop.** (a, default) Only `decision == "refused"`: it is the note OQ-16 carries and the only
   one that explains a row that ships unmapped. (b) Any dict note: cost, a stale `added` / `changed` note could stay on a row
   whose name no longer has a full name and read as a choice this pass did not make. (c) Refused and only while the row's
   `rejected_mapped_ids` is non-empty: cost one more condition, no known case where it differs from (a). Default (a).
2. **Keep `query.full_name` as well.** (a, default) No: the query is this pass's. (b) Yes: cost, a key the full-name row's
   own pass did not write. Default (a).
3. **OQ-17 order.** Independent as built. If the product owner drops OQ-17 nothing here changes; if OQ-17 merges later it
   needs no change. No ruling needed unless the owner wants the two reviewed together.

## Mechanics (binding, from RULES section 3)

- Commit code and tests first (one commit, explicit pathspec, message file `C:/t/vis-runs/msgs/oq-19-<n>.txt`, `git commit -F`,
  ending with the `Co-Authored-By:` line your session gives). Then run tests on the committed clean tree only, through the
  queue (`C:/t/vis-runs/queue.sh`), with the command in a script file.
- Never `python -`, `python -c`, a heredoc into python, or `sed -i`. Scripts are files under your scratch dir. Python is
  `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe -I` (pass the tree on `sys.path`, `-I` drops
  `PYTHONPATH`) with `T2PW_OFFLINE_CURATOR=1`; the python that runs `pinned_pytest.py` takes no `-I`.
- After starting a queued job, wait in the foreground with the Monitor tool until `BW_EXIT=` appears in its log.
  Never end your turn while a job waits for the lock or runs.
- Golden-seam test files are never edited. No LLM call, no network, no live DB in tests or replays.
- Docs (RESULT, evidence) in a separate commit. `git status --porcelain` clean of your files afterwards.

## Routing

- **Build: Sonnet, high effort**, one worker on `oq/OQ-19-stage6-refusal-notes`. The change is small (three assignments and
  one condition); the effort goes into the end-to-end tests and the study check.
- **Review: a fresh Opus reviewer** (read-only, did not write the code), on the actual diff, with the fuzz-style probes of
  OQ-16 review 2 adapted: rows with and without prior records across both kinds, the gate rejecting and keeping, every
  `decision` value, `paper_text` None / empty / without a pair. The reviewer also runs the scratch merge with OQ-17 and
  checks the with/without result. One round is expected; a second only if the first returns a blocking finding.
- Test runs and the kit replay: Haiku checkers through the queue, as for OQ-16.

## Done when

- The code commit and the docs commit are on `oq/OQ-19-stage6-refusal-notes` after the brief commit, the tree is clean, and the
  open questions are answered or carried in the RESULT doc with options and costs.
- `tests/test_oq_19_stage6_refusal_notes.py` passes and (listed per test) fails on the base; each named existing test file passes
  or fails exactly as on the base; the suite shows no new failure and no golden digest or equivalence count moves.
- `docs/output_quality/results/OQ-19.md` holds: the cause as you reproduced it (the A and B tables on your tree); the
  eight-pair before/after (base loses the note, yours keeps it, ids and status identical); the six refused rows byte-identical;
  the with/without OQ-17 result; what you tried that failed; what was not verified (the real DHAA / DTB / KAPA fold through
  Stage 2, the live runs, OQ-80). Evidence under `docs/output_quality/evidence/OQ-19/`, no file named `*quarantine_report.json`.
