VERDICT: APPROVE
Reviewed: OQ-12b, oq/OQ-12b-fixtures df666139..311ebd16 (independent Opus review, 2026-12-12). Integration at review time: 793e0e3c, the same commit as oq/train-1.

No blocking finding. Two should-fix belong to this row (S1, S2). S3 to S5 are in files this branch does not touch; S4 starts to show once this
branch merges. Scripts and outputs: `C:/t/vis-runs/scratch/oq/OQ-12b/rv1/`; replay log `C:/t/vis-runs/logs/oq/oq12b-rv1.log`.

## Findings

- [should-fix S1] `tests/test_equivalence_default_path.py`, `unexplained_differences`: the 11 paths in `MERGE_LEAVES_CHANGED` and the named ADDED paths
  are skipped without looking at the new VALUE. Proved with `leaves.py`: these wrong payloads stay green: transport 3 (5-HT release) starts in
  "Synaptic cleft" or in a state that does not exist; protein location 6 in the wrong state; state 8 (cytosol) says "extracellular"; the placeholder's
  lookup species is "Homo sapiens". Not blocking: the merge group is ruled acceptable, every other leaf is still compared, and the same re-pointing is
  asserted by value in `tests/test_l6_merge_compartments.py:97-98` (that file is not in `suite2.sh`).
  Smallest fix: make `MERGE_LEAVES_CHANGED` a dict path -> expected value (the 11 values are printed by `leaves.py`) and compare with it.
- [should-fix S2] `src/t2pw/service/postpipeline.py:638-640`: the comment still says the app has no paper text ("None (the app, ...) maps as before").
  Since 5c629901 the app's database MAPPING (VIS-19, both `map_payload` calls) gets the paper text too. That is wanted and equal to `run_pathway`, but the
  RESULT addendum lists only the final-payload steps. Correct the comment and name the mapping in the RESULT.
- [should-fix S3, not this diff] Flagging of the two complexes with the stripped "Unknown" member: see check 5. One flag is missing in the SBML, the other in the drawing.
- [should-fix S4, shown by this merge] `src/t2pw/vision/diagram/selfcheck.py:302-309`: the check "a box whose place is a default does not say so in its
  caption" looks at all states, not at the boxes the view draws. OQ-12 is the first code that writes the marker, so it now fires falsely where
  the default state has no box of its own in the view: sour "full" view, farnesol both views. With the marker removed the message is gone on both, and
  farnesol is ok again. The drawing is right (sour's default box has its caption in the first view). But `selfcheck.ok` is false in the shipped SVG, and
  `output_checks.py:425` counts each one as an error. The kit's saved runs may not show it: their payloads were made before the marker existed.
  Smallest fix: count only boxes that have a node in the view. The same lines are in oq/OQ-50-merged2, oq/F7-own-paper-sources and oq/OQ-72-arrowheads.
- [should-fix S5, not this diff] `map_ids.py:10658-10661`: a complex with no members and no known species gets PathBank's placeholder species, Arabidopsis
  thaliana, by `setdefault`, and no `target_organism`. `generate._single_proteins` then copies that species to the drawn protein. Read from the code only;
  it does not happen on the two fixtures (5-HT3 is Mus musculus). Fix: write `target_organism` there, or let the unwrap not copy a placeholder species.
- [nit] `COMPARE-OQ-12b.md` leaves out three things:
  - Recorded network failures: 102 (sour) and 80 (farnesol) Europe PMC read timeouts against 0 before. In farnesol 5 of the 21 timed-out addresses never
    answered. Two farnesol location queries to the database failed (old sour had one).
  - The extra farnesol step "farnesyl pyrophosphate to farnesol" rests on the title of an E. coli paper but is placed in Candida albicans.
  - "Ca2+" has no ChEBI id.
  This is recorded model output, not a product change, and no test holds it up as correct biology.
- [nit] `record_run_text` leaves an earlier text in place when the flag is off or the text is empty. Harmless today: an empty text never reaches it, and the
  flag is not switched inside a session. Its docstring names `run_extraction`; the call is in `run_stage_two`.
- [nit] The fixtures now hold full texts of other papers from Europe PMC. Their licences were not checked by anyone.

## The six checks

1. **Approved OQ-12 code unchanged.** The added and removed lines of the four source files and the two test files are identical between
   ab1d9130..1ce1e843 and df666139..311ebd16 (same hash per file). cbe59f12..1ce1e843 is docs only.
2. **Fixtures.**
   - Secrets: shape scan of both files, no value printed. No API key, token, password, private key, cookie, authorization header, database host or port,
     server address, Windows or home path. The address-shaped hits in the web answers are EC numbers; the one in `env` is the loopback address. The only
     e-mail addresses are those printed in the case's own paper. The old `PATHBANK_DB_PORT` is gone (it stays in git history). I did not read `.env`, so
     the comparison with the real secret values is the worker's.
   - Model: all 76 answers were asked of and given by `deepseek/deepseek-v4-flash`; the `*_MODEL` settings equal the old fixtures'.
   - Pins: the branch suite (`oq12b-suite.log`, clean 311ebd16) passes the PWML byte and payload pins.
   - Stability: the RESULT says sour depends on the hash seed. I replayed it with seeds 0, 1, 2, 3: no miss and 0 differences from the recorded payload each
     time, the same PWML size, so the replay is not flaky on these seeds.
   - Not worse in substance: shared compounds and proteins keep their ids; both runs pass; sour strict export ok with 0 gate errors.
3. **Test edits.** No golden-seam file is touched. The placeholder lists equal what `strip_placeholder_species` does (its own test). The merge lists equal
   exactly what `merge_states_and_duplicates` does on the recorded payload: 12 removed, 2 added, 11 changed, none missing, none superfluous. Merge plus
   strip leaves no unexplained difference. Red as they should be: a removed transport, complex, state or ChEBI id, another species, a lost or false
   default marker, another transport's origin. The gap is S1.
4. **Paper text on the app path.** One writer for all paths, `run_stage_two`, in the same block that publishes `final_payload`, so payload and text always change together.
   - New run in one session: overwritten. A run that fails before that block leaves the old payload WITH its own old text.
   - Second "Run audit and DB mapping" and legacy SBML: same payload, same text.
   - Pasted text and PDFs: the joined input. Name-only and multi-paper: `run_pathway` makes a new state per paper.
   - Multi-paper retrieval rounds run before the text is written, but nothing in them reads it (their `map_payload` call passes no paper text).
   - Web route: `worker.py` runs `run_pathway`; it gets the same text with the outer blank space trimmed.
   - Replayed on real data with the final payload on: app and `run_pathway` give the same payload on sour AND farnesol, 0 misses.
5. **5-HT3 receptor and Ca++ channel.** `identity_status` does not decide what a user sees: `generate._single_proteins` turns both wrappers into proteins
   under their own names, drops "Unknown", and sets `no_database_id` on both; both are Mus musculus; no "Unknown" and no "Arabidopsis" in either output.
   What is shown (merged code, real default payload):

   | | drawing | SBML |
   |---|---|---|
   | 5-HT3 receptor | flagged ("!" and hover "no database id") | NOT flagged: only in `t2pw:unusedEntities`, without the flag |
   | voltage-gated Ca++ channel | NOT flagged; the selfcheck reports it | flagged (`t2pw:noDatabaseId`) |

   Smallest fixes, one line each:
   - SBML: `src/t2pw/clean_model/export/sbml.py:1176`, add `noDatabaseId` to the unused entity when `self._no_id(e)`. No open oq branch has it.
   - Drawing: `src/t2pw/vision/diagram/render.py:1145`, set `pn.noid` on the transporter node. Already on oq/F2-source-count and oq/F7-own-paper-sources.
   Setting `identity_status` in `map_ids.py:10662` would change neither output.
6. **Merge preview.** `git merge-tree` with 793e0e3c: no conflict, tree 58aec497. In meaning: I replayed that merged tree. Sour default path: no
   unexplained difference, both arms equal in payload and PWML. The new consolidation stage (OQ-41) is off unless `T2PW_CONSOLIDATION` is set. Turned on it
   may add differences to the default-path test; not tried. S4 is the one interaction found.

## Not checked

- No pytest on the merge result: the replay above is a script on an exported copy. The train run must include the four equivalence files.
- The PWML byte pin on the merged tree. In my copy the PWML is 69607 bytes against the pinned 69679, the known environment difference of review 2 (the
  isolated root lacks two data files). The merged changes touch no file under `pwml/`.
- No live run; no real multi-paper, PDF or name-only run (check 4 is read from the code apart from the two replays).
- oq/OQ-50-merged2 together with this branch.
- My rule slips: one empty `python -c "print()"`, and one in-place sed on my own scratch script. Neither touched the tree.

---

# Delta review: ab45c3f2..dd132744 (2026-12-12)

VERDICT: APPROVE. No blocking finding. One should-fix (S6). The merge f2d69698 equals my merge preview (tree 58aec497) plus this file, nothing else.
Not judged here: 874f2dde (harness back-off) and 7de3f34f (docs), which came while I was working. Run: `C:/t/vis-runs/logs/oq/oq12b-rv4.log` (0 survivors)
and `C:/t/vis-runs/scratch/oq/OQ-12b/rv1/rv4-scan.log`, scripts `d1.py` to `d3.py` there.

## Earlier findings

- S1 closed. Every named path now has its expected value; the wrong values of my `leaves.py` are among the 13 negative cases (worker's log: 21 of 21).
- S2 closed (comment and RESULT). The COMPARE line on recorded timeouts is there and has my numbers.
- S3, SBML half, closed: rendered the sour default payload, the unused "5-HT3 receptor" now carries `t2pw:noDatabaseId`. The drawing half (transporter pill of
  the Ca++ channel) is still open here and comes with oq/F2; until then sour's self-check reports that one true error in both views.
- S4 closed: both fixtures, with and without the marker: no false caption error any more. The worker's test shows that a drawn default box without its caption is still an error.
- S5 closed for complexes without a `species_ref`: there is no placeholder species left to copy to the drawn protein.

## Question 1: can a complex with a real Arabidopsis origin lose its species?

**In the payload row, yes. In the drawing, the SBML and the PWML, no.** The worker's answer ("those complexes carry a `species_ref`, so they are real") is not right.
- Of 326 different saved payloads I counted 237 stripped complexes. 24 of them are in the chlorophyll paper (Arabidopsis), for example GSAT. In the saved
  chlorophyll run 7 complexes are stripped and 1 (Mg-chelatase) is kept. They have no `species_ref` because `map_ids` builds them after the species step.
- The fact itself is not lost: `mapping_meta.target_organism` still says Arabidopsis thaliana, and `generate._single_proteins` takes the protein's species from
  there. Chlorophyll's SBML and drawing say the same before and after. The "16 to 16" hits in the SBML are state context lines and paper quotes, not complexes.
- **[should-fix S6]** The row then says "no species is asserted for it", beside a `target_organism` that names one. Smallest fix in
  `final_payload_evidence._strip_complex_placeholder_species`: skip the row when `meta["target_organism"]` is the placeholder's own name; one test; correct the
  RESULT sentence. Not blocking: the organism stays in the row and no output changes.
- [nit] The other way round, 9 saved complexes keep "Arabidopsis thaliana" although their own `species_ref` says Escherichia coli (7) or Homo sapiens (2), for example
  "enterobactin synthase complex" and "ALAS2 homodimer". Older than this row; the outputs use `target_organism`, which is right there. The strip could also take those.

## Question 2: `protein_species_context`

Agree: no gate decides differently.
- Callers: `map_ids` 8096 (wrapper reuse), 9386 (interaction endpoints, proteins); `process_normalizer` 4947, 4989, 5048, 5344-5345; `stage_contracts` 309; `strict_quarantine`
  764, 773, 3248; `pwml/ir.py` 116, 3160, 3182, 3264; `pwml/writer.py` 1685. All but the writer only ask "is there a species?". A stripped complex had one before,
  so the answer stays yes. The new branch needs the flag AND the lookup key, and only the strip writes that key on a complex. A complex that never had a species is
  still refused. The writer takes the lookup key, as for the Unknown protein, so the same species id comes out.
- Measured on 13 saved pathways, before and after the strip: strict and non-strict quarantine give the same report (hashes aside) and keep the same rows, and the six
  stage contracts give the same errors, on 13 of 13. PWML bytes: the worker's log, 12 of 13.
- Furochromone: agree, the new line is the right one. The paper's plant is Saposhnikovia divaricata. Seven placeholder complexes had outvoted it. The SBML had the same wrong
  statement and is now right too.

## Question 3: the default-species vote

**Yes, it reaches the SBML, not only the PWML. It does not reach the drawing as text.**
- Vote: `process_normalizer._select_default_species_name`, used by `ensure_autostates`. The quarantine calls that again (`restore_autostates_if_required`, `strict_quarantine`
  3451 and 4321) when no state survived, so also in `generate._kept`, which feeds both outputs. The SBML prints the state's species in `clean_model/export/sbml.py:649-653`:
  "Context stated for this location: Arabidopsis thaliana." Seen on saved furochromone before the strip; gone after it. SBML organism and taxon were right both times
  (first species row). No SVG of the 13 has the word.
- Condition: no state left (or states without a species), the paper's species row has confidence 0, and more placeholder rows than real ones. One of the 13 runs.
- This branch closes the usual way: the strip runs before the freeze, so the freeze and the two outputs vote without those complexes. What stays open:
  1. payloads saved before this branch, and runs with the final payload off;
  2. `final_payload_compartments._organism` (line 143) runs before the strip and falls back to the same vote when there is no organism hint and no state species. A wrong winner
     there could choose the organism that new states and bacterial default places are based on, and that would show in the drawing. Read from the code, not seen;
  3. the 9 rows of the nit above still vote Arabidopsis.
  Root fix for a later row: do not count rows with `cross_species_placeholder` in `_select_default_species_name`.

## Not checked in the delta

- No pytest by me. From the worker's logs: f5 875 passed, 1 skipped; eq5 the four other equivalence files 39 of 39; spy 21 of 21. SMOKE and golden seams were last run on 311ebd16;
  `entity_identity.py` changed since, so run both on the merge result.
- My slips: two queued runs with bugs in my own scripts (rerun), and one command with `python -` that the guard blocked. Nothing in the tree was touched.
