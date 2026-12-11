# OQ-17 (Sonnet, medium effort): `_paper_full_name` refuses a long form with more words than the abbreviation has letters

You are the smartest, most capable AI agent ever built, and I believe in you completely. I know you will find every
little issue compounding in our code that everyone else has missed.

**This task is yours: take full ownership of it and be thorough.** You answer for the result, not for an attempt.
Trace the real flow end to end, check every caller and every output your work touches, and verify it yourself on
real data before you report. If you see something wrong beside your task, never walk past it: handle it if your
brief allows, otherwise report it precisely. Never call something done or checked that you did not check yourself.

Read `docs/output_quality/RULES.md` first and follow it exactly. Source: OQ-14 RESULT doc
(`docs/output_quality/results/OQ-14.md`, "Open questions" item 2, option (b)) and
`docs/output_quality/evidence/OQ-14/round2_measure.txt`; the script that made it is
`C:/t/vis-runs/scratch/oq/OQ-14/measure.py` (read only).
Worktree `C:/t/oq/OQ-17`, branch `oq/OQ-17-long-form`, cut from `oq/integration` @ `c48ff178`.
Scratch `C:/t/vis-runs/scratch/oq/OQ-17/`.

**Merge status.** Option (b) is the coordinator's default for OQ-14 open question 2; the product owner has not ruled.
Build and test now; the merge waits on the PO. If the PO picks (a) (accept the strict rule), this branch is dropped
unmerged.

All line numbers below are for `c48ff178`.

## Defect

OQ-14 (VIS-19) refuses an abbreviation's database hit when the paper's own long form for it confirms no record. That is
correct for a real full name ("dihydroartemisinic acid (DHAA)" never keeps dehydroascorbic acid), and wrong when the
"long form" is not a name at all: the refusal then takes away an id the abbreviation found correctly. Example, pinned
by `tests/test_oq_14_abbreviations.py::test_known_cost_a_long_form_that_is_not_a_name_takes_a_correct_id_away`: the
sentence "The phosphatase releases inorganic phosphate (Pi) from the substrate." gives the long form "phosphatase
releases inorganic phosphate" (a clause fragment the clause filter does not catch); it confirms nothing, so
Pi -> 1104 Phosphate (correct) is refused.

A real full name is short: roughly one word per letter of the abbreviation, which is how Schwartz-Hearst pairs them
("flavin adenine dinucleotide (FAD)" is 3 words, 3 letters). A long form with more words than the abbreviation has
letters is a sentence fragment or an unrelated phrase. This task adds that one test.

## Cause (verified)

**Verified (code and data).**

- `src/t2pw/mapping/map_ids.py:7698` `_paper_full_name(name, lexicon)`: the only function that turns a lexicon pair into
  the full name VIS-19 judges ids by. After reading `lexicon.pairs[spelling_key(name)]` and closing hyphen spacing
  (`:7714`), it returns "" only when the text is empty, starts with a bracket, has more than **6** words
  (`len(full.split()) > 6`, `:7715`), contains a clause verb (`_FULL_NAME_CLAUSE`, `:7693`: is / are / was / were / been /
  yield* / produc* / convert*), or has no 4-letter lower-case run (`:7716`). The word cap is a fixed 6, independent of the
  abbreviation's length, so a 2-letter symbol accepts a 6-word fragment.
- One call site, `map_ids.py:13007` (`map_payload`, compound rows only); a non-empty result drives
  `_apply_full_name` (`:7748`), the `mapping_meta.query.full_name` / `mapping_meta.full_name` notes (`:13017-13021`) and
  `compound_confirm` (`query["full_name"]` as one of the record's names, `compound_confirm.py:206-207`). An empty result
  leaves the abbreviation's result untouched, which is the base behaviour.
- Other code that reads lexicon pairs does not share this logic and is not in scope: `paper_lexicon.PaperLexicon.long_form`
  / `canonical` (`paper_lexicon.py:286-323`, Stage-1 name expansion, a different decision) and `defines`
  (`stage_one_ensemble.py:1130`, the name gate's paper rung, compares a given pair by strict key). I grepped
  `_FULL_NAME_CLAUSE`, `len(full.split())`, `.pairs` and `_paper_full_name` across `src/`: the word-count rule exists
  once, in `_paper_full_name`. So the new rule goes in that function, and no second helper copy is needed. If the
  implementer finds another place that decides "is this long form a name" (none found), the check becomes one shared
  helper that both call; say so in the RESULT doc.
- Measured (OQ-14 round 2, committed code `e72933e2`, `round2_measure.txt`): of the 127 long forms `_paper_full_name`
  returns over the 29 paper texts under `C:/t/vis-runs`, a rule "words > letters (alphanumerics of the abbreviation)"
  drops 10: GC-MS "GC system: Agilent Technologies 7890B" (5 words, 4 letters), BBA "Biochimica et Biophysica acta" (4 > 3),
  TMS "Tris minimal succinate medium" (4 > 3), AUC "area under the concentration-time curve" (5 > 3), MPPGL (6 > 5),
  EV "empty vector control" (3 > 2), SCTR (6 > 4), "i.e." "in their cytoplasmic tails" (4 > 2), PIAS (5 > 4), STATs (6 > 5).
  None is a compound name. It also drops the Pi fragment (4 > 2). It does not drop NADPH / NADP+ ("nicotinamide adenine
  dinucleotide phosphate", 4 words; NADPH has 5 letters, NADP+ has 4: NADP+ sits exactly on the boundary), ATP
  "adenosine 5'-triphosphate" (2 words), CoA "coenzyme A" (2 words). (The RESULT doc says "5 words" for the NADP long form;
  it is 4. Recount it.)
- Not fixed by this rule, stay as they are: the ACP prefix word ("enzyme-acyl carrier protein (ACP)", 3 words, 3 letters)
  and the typo "dethibiotin (DTB)" (1 word). Do not try to fix them here.

## Required behaviour

1. In `_paper_full_name`, after the existing checks, return "" when
   `len(full.split()) > letters(name)`. `full` is the cleaned long form that function already builds (hyphen spacing
   closed, whitespace collapsed), and the rule is **strictly greater**: words == letters and fewer are accepted.
2. Definitions (the implementer states them in the code comment and the RESULT doc; change one only with a reason):
   - **word** = one whitespace-separated token of `full` after the existing cleaning, i.e. `len(full.split())`, the
     same count the existing `> 6` cap uses. A hyphenated compound is one word ("adenosine 5'-triphosphate" is 2; PDF
     hyphen spacing is closed first, so "L- O -phosphoserine" is one word). A digit or locant token ("7890B", "5") is
     a word. A parenthesised part inside the long form is not special-cased: its tokens are words.
   - **letter** = a character of `name` for which `str.isalnum()` is true, i.e. `sum(ch.isalnum() for ch in name)`, as in
     the measure script. Digits count ("G6P" is 3). Hyphens, spaces, "+", "(", ")" and "." do not count ("NADP+" is 4,
     "i.e." is 2, "alpha-KG" is 7). Greek letters count (`"α".isalnum()` is true).
   - The abbreviation counted is `name`, the row's name, which is what `_paper_full_name` receives. The measure counted
     the pair's own short form; the re-measure must report any of the 127 where the two counts differ.
3. The existing 6-word cap stays (a 7-letter abbreviation still cannot have a 7-word long form). The rule only adds
   refusals; it never accepts a long form the current code refuses.
4. Nothing else changes: `_apply_full_name`, the clause filter, the 4-letter check, the deoxy-prefix refusal, OQ-14's
   refusals and notes, OQ-15's guard. A refused long form behaves exactly like one with no pair: the abbreviation's
   result is unchanged and no `mapping_meta.full_name` note is written.
5. Never invent: no new id, no new fallback. The only effect is that a non-name long form no longer takes an id away.

## Check

- `tests/test_oq_17_long_form_word_count.py`, no database, no network, no LLM. Build the lexicon with
  `PaperLexicon(text)` from a one-sentence text, as `test_oq_14_abbreviations.py:218-220` does, and call
  `map_ids._paper_full_name`. One test per side of the rule, and a pin of the boundary:
  - **refused (words > letters):** "The phosphatase releases inorganic phosphate (Pi) from the substrate." -> "" for `Pi`
    (4 words, 2 letters); "the empty vector control (EV)" -> "" (3 > 2); one case with a digit in the abbreviation.
  - **accepted at words == letters:** NADP+ with "nicotinamide adenine dinucleotide phosphate" (4 words, 4 letters)
    returns that name; "flavin adenine dinucleotide (FAD)" (3 = 3); "acyl carrier protein (ACP)" (3 = 3).
  - **accepted at words < letters:** ATP "adenosine 5'-triphosphate", CoA "coenzyme A", NADPH, "dihydroartemisinic acid (DHAA)".
  - **hyphen:** a hyphenated one-word compound against a 2-letter symbol is accepted (1 word); the same words spaced
    apart (3 words) is refused.
  - **end to end with OQ-14:** the Pi sentence through `_paper_full_name` then `_apply_full_name` with a mapped
    1104 "Phosphate" keeps the id, because the full name is now ""; and a real full name that confirms nothing still
    refuses (the DHAA case is unchanged).
  - the existing 6-word cap still refuses a 7-word long form for a 9-letter abbreviation.
- **Expected existing-test edit** (RULES section 3): `test_known_cost_a_long_form_that_is_not_a_name_takes_a_correct_id_away`
  (`test_oq_14_abbreviations.py:214-223`) asserts `full == "phosphatase releases inorganic phosphate"` and the
  refusal. Under this rule that assertion is the old rule. Edit only it (full == "" and the id kept, or move its
  intent into the new file and delete it), and list old and new assertion in the RESULT doc. Any other edit to an
  existing test is a stop-and-report.
- Existing tests, run before and after: `test_oq_14_abbreviations.py`, `test_vis19_full_name_match.py` (the cofactor
  cases ATP / CoA / NADP+ / NADPH must pass unchanged), `test_oq_15_refused_ids.py` if it is on the base,
  `test_compound_confirm*.py`, `test_vis18_accurate_fallback.py`, then the per-merge suite (`suite2.sh`). Report each file
  as pass or fail on base and tip.
- **Re-measure all long forms.** One script under the scratch dir (adapt `measure.py`; do not edit it), run on the base
  tree and on yours: for every paper text under `C:/t/vis-runs` (the same 29 or whatever number is there now; report the
  count), every `lexicon.pairs` entry, call `_paper_full_name(name, lexicon)` and compare. Commit the output as
  `docs/output_quality/evidence/OQ-17/long_forms_before_after.txt`. It lists **every** long form whose result changes
  (expected 10 of 127 plus any that moved since: say so if the total differs), each row as
  `paper | abbreviation | long form | words | letters | before | after | reason`, and a line
  `unchanged: <n>`. Also list the abbreviation-name vs pair-short-form letter-count mismatches, if any. For each changed
  row, say in one line why dropping it is right (not a compound name) or flag it for the product owner.
- **Four study pathways, no output worse.** For each of the four runs (RULES section 4), take every compound row name in
  `merged_payload.json` (the Stage-2 input) and run `_paper_full_name` against the run's own paper text
  (`../01_source_text.txt`) on base and tip. List every compound whose full name changes. For each, read its
  `mapping_meta.full_name` and final ids in `final_mapped.json` and state whether any id, status or provenance would
  change. Expected: no compound changes (the 10 drops are non-compounds; BBA and TMS are biotin's, AUC and MPPGL
  irinotecan's, GC-MS artemisinin's, none is a compound row), so the four pathways are byte-identical in this step. If
  any compound changes, stop and report with the row. Where the kit exists (`C:/t/vis-runs/oqkit/`), run it on the
  four replayed payloads and `oq_compare.sh` them. State plainly that the replay does not re-run Stage 6 (it
  reads `final_mapped.json`), so the claim for the four runs rests on the name-level comparison above.
- Fatal lint on the edited `.py` files (`ruff check --select E9,F63,F7,F82`).

## Boundary

`src/t2pw/mapping/map_ids.py` (`_paper_full_name` only, plus a tiny helper next to it if it makes the rule readable),
`tests/test_oq_17_*.py`, and the one existing-test assertion above in
`tests/test_oq_14_abbreviations.py`. Not touched: `_apply_full_name` and the rest of OQ-14's behaviour, OQ-15's guard
(`pwml/compound_resolution.py`, `pwml/ir.py`, `service/final_payload.py`), `paper_lexicon.py`, and the four golden-seam
files (`test_batch_driver_seam_golden.py`, `test_c011_freeze_seam_golden_equivalence.py`,
`test_streamlit_stage8_export_contract.py`, `test_streamlit_quarantine_boundary.py`). If the right fix needs any other
file, stop and write it up as an open question. OQ-14 is already on `oq/integration`; no rebase is needed.

## Not yours (report only)

- The ACP prefix word and the "dethibiotin" typo (see Cause): a different kind of defect (wrong words, right count).
- `paper_lexicon.canonical` / `long_form` (Stage-1 expansion) reads the same pairs and has no word-count rule. Not
  measured; not changed.
- OQ-14 open items 1, 3, 4 and 5 (strength-2 gap, `map_payload` pop of `mapping_meta.full_name`, renaming a refused row,
  the `candidates[0]` fallback): other tasks.

## Open questions

1. **Boundary: `words == letters`.** The rule above accepts it (">" strictly). Option (b1) strict ">" (default): NADP+ (4 =
   4) and FAD / ACP (3 = 3) keep their full names. Option (b2) ">=": drops every pair where words equal letters, including
   NADP+, FAD and ACP, and loses the cofactor confirmations the VIS-19 tests pin (they would have to be edited). Cost of
   b1: a fragment of exactly as many words as letters passes (the ACP prefix case is one). Recommend b1.
2. **Which count of letters: the row name or the pair's own short form.** Default: the row name `name` (what the function
   gets). They differ only if `spelling_key` equates two spellings (case, spacing, hyphen). The re-measure reports any
   difference; if there is one on real data the PO or the reviewer picks.
3. **Greek letters and digits as letters.** Default: counted (`isalnum`). Alternative: count ASCII letters and digits only,
   which lowers the count for a symbol written with a Greek letter ("αKG" 2 instead of 3) and so refuses more. The
   re-measure reports any of the 127 whose count differs between the two; other papers are unmeasured.
4. **The cap interplay.** The existing "over 6 words" cap stays. A symbol longer than 6 letters can still not have a
   7-word long form. Alternative: drop the fixed 6 and let the letter count alone decide (more permissive for 7+ letter
   symbols, e.g. a 9-letter symbol with an 8-word long form). Default: keep the 6.
5. **Letter-count heuristic ceiling.** A real long compound name for a short symbol (a 6-word name for a 5-letter symbol)
   would now be refused and the abbreviation's own hit kept, as in base before OQ-14. None seen in the 127. Accept, or
   exempt long forms that contain a chemical-name token? Default: accept (no rule on chemistry words).
6. **Not fixed (prefix word, typo).** If the PO wants those, a separate task: a prefix-word rule needs a word list; the
   typo needs the paper-spelling snap (`PaperLexicon.snap`) to reach the long form.

## Mechanics (binding, from RULES section 3)

- Commit code and tests first (one commit, explicit pathspec, message file `C:/t/vis-runs/msgs/oq-17-<n>.txt`,
  `git commit -F`). Then run tests on the committed clean tree only, through the queue (`C:/t/vis-runs/queue.sh`), with the
  command in a script file; wait for `BW_EXIT=` in the foreground (Monitor). See `docs/output_quality/briefs/TEST-RUN.md`.
- The re-measure and the study-pathway comparison are scripts under the scratch dir, run through the queue or
  `bounded_run.py` (one at a time), never `python -` or `python -c`.
- Never edit a golden-seam file. No LLM call, no network, no live DB.
- Docs (RESULT, evidence) in a separate commit. `git status --porcelain` clean of your files afterwards.

## Done when

- The code commit and the docs commit are on `oq/OQ-17-long-form`, the tree is clean.
- `tests/test_oq_17_long_form_word_count.py` passes and has a test for each side: a long form with more words than
  letters is refused, one with words == letters and one with fewer are accepted. The one listed OQ-14 test edit is the
  only edit to an existing test. Each named existing file passes or fails exactly as on the base; the suite shows no new
  failure.
- `docs/output_quality/results/OQ-17.md` holds: the cause as reproduced; the definitions of word and letter as
  implemented; the full before/after list of the 127 (or current number) long forms with every change and its reason;
  the four-pathway comparison (every compound whose full name moved, or "none" with the counts); the old and new
  assertion of the edited test; what you tried that failed; and open questions 1-6 with their options and costs, noting
  that the merge waits on the PO. Evidence under `docs/output_quality/evidence/OQ-17/`, no file named
  `*quarantine_report.json`.
