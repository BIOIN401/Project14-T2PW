VERDICT: CHANGES
Reviewed: oq/F2-source-count 119e7c83..c9da38fc

The stated baseline reproduces exactly (elements 217, unsourced 34, no UniProt 6, no ChEBI 17; every element's verdict equals the committed JSON).
The baseline is 2 too low, and on drawings made by today's integration code the counter gives wrong numbers. Three bounded fixes.

Findings (most severe first):

  [blocking] src/t2pw/vision/checks/source_count.py:364 `_node_name`: cannot read the multi-line node titles of OQ-60, which is already merged in
  oq/integration. Titles there are `ADH1\ndatabase name: ...\ngene: ...`, `H+\nadded from Rhea (RHEA:32883), not stated in the paper [compound]`,
  `AaDHAADH\ninferred: ...`. The whole text becomes the name, no payload row matches, and the node turns into a phantom unsourced element.
  Failure scenario: `C:/t/vis-runs/out/oq/oq-F5-after` (OQ-60 + F5) gives elements 273, unsourced 103, no-id items 92, A3 drawing FAIL with 63 unflagged.
  The truth is 217 / 34 / 23, all 23 flagged in both outputs (re-run with only the title's first line used as the name: A3 PASS).
  `oq60-khead4` is broken the same way (273 / 103). It also hides real items: urea_cycle `glutamine synthetase` and `soluble guanylate cyclase` are drawn and
  marked by F5 but are reported "not_drawn", and "not_drawn" does not fail A3.
  Fix: name = first line of the title; take the `[kind]` from wherever it stands, or from the node class. Also strip every fold note the drawing model
  writes on line 1, not only "(N rows in data share this name)": "(same compound as X ...; drawn as one node)" (real case: ceramide-sphingolipid `L-serine`,
  run oq50-head9d), the "different ids" suffix, "(name not in the entity list)". Add a test with multi-line titles; the fixtures only have one-line titles.

  [blocking] source_count.py:238 `db_sources`: ids the pipeline REJECTED count as database sources. It accepts any well-formed id in a `database_grounded` lineage
  entry, also when the row does not carry it and `mapping_meta.rejected_mapped_ids` lists it; and it ignores the repo's compound id guard
  (`vision/payload.py:591 grounded_ids`, VIS-20/21), which F1's gate uses.
  Failure scenarios, all real payloads, all reported "sourced, tier 2":
    - artemisinin `dimethylallyl pyrophosphate`: only KEGG C00235, rejected by the name gate, db_status `identity_refused_review_required`, no id on the row (in the baseline);
    - urea_cycle `Pi`: PathBank compound 629, which is Pentacarboxylporphyrin I; the guard refuses it (in the baseline);
    - sour-taste `Ca++`: KEGG C00011, which is carbon dioxide; menaquinone `OSB`: KEGG C18771, which is 3,5-dimethylphenyl methylcarbamate (run oq50-head9d).
  Corrected baseline on oq-wA2: unsourced 35 without the lineage-only ids, 36 with the guard as well. On oq50-head9d, dropping lineage-only ids moves unsourced
  127 -> 134 and no ChEBI 50 -> 52, so A3 was undercounted too.
  Fix: for a molecule, a lineage id counts only when the row itself carries that id; for a compound, count no id when `grounded_ids(row)` is empty.
  Regenerate the baseline. Add a test with a rejected lineage id.

  [blocking] source_count.py:671 `run_folder`, :707 `summarise`: missing outputs give a PASS. A pathway folder without `final_payload.json` is skipped with no message, and a
  missing `served.sbml` or missing SVGs is not reported.
  Failure scenarios: a folder holding only `error.txt` (what the kit writes when a pathway raises) gives 0 pathways, A2 pass True, A3 pass True; a payload with no SBML and no
  SVG gives 0 elements, both pass True. Real case: `oq-train1`, where biotin, irinotecan and urea_cycle failed, is reported as a normal one-pathway run. OQ-82 reads these pass fields.
  Fix: list every sub folder that has no payload, no SBML or no readable drawing in the JSON and the table, and never set `pass` true when one is missing or when there are 0 elements.

  [should-fix] source_count.py:50 and :93 `_valid`: `CHEBI:0`, `00` and `RHEA:0` pass as well-formed ids. `{"chebi_id": "CHEBI:0"}` is sourced and "has ChEBI"; F5 treats CHEBI:0 as no id, so the two disagree.

  [should-fix] source_count.py:259: tier 5 accepts any text as a rule name ("because the model says so" is sourced, tier 5). The RESULT says the list does not exist yet. No row uses it today.
  Check the name against F3's list when that lands, before any A2 pass is believed.

  [nit] RESULT finding 3 calls the five unverified elements `legacy_id_unverified`; dimethylallyl pyrophosphate is one of them and is `identity_refused_review_required`.
  [nit] `evidence` as a list or a dict is ignored here but read by F1's gate. None of the 13 pathways has one.
  [nit] The committed baseline `.md` and `.json` predate the adapter (no `not verified` / `not_stated` columns).

Checked and found sound:
  - Boundary: 7 new files, no existing source or test changed, no golden-seam file, no secret, cache or quarantine report, no LLM or network call. Writes only outside the input folder.
  - Reproduction: re-run through bounded_run, 0 surviving processes, 0 element differences against the baseline. Without `--runs-file` (token index only) it also gives 34.
  - Hand check of raw payload and paper text with my own letters-and-digits search (not the script's matcher). Right: urea `cytosol`, `CPS1 reaction`, `ODC1 reaction` (quote + RHEA:22964),
    `iNOS reaction` (quote not in the paper, so Rhea 19897 only, tier 3); biotin `ATP` (CHEBI:30616), `BioF` (step quote only, component UniProt "Unknown"), `cytoplasm` (unsourced);
    irinotecan `SN-38`, `CYP3A5` (P20815), `Biliary excretion of SN-38G` (sourced), `biliary excretion of SN-38` (unsourced); artemisinin `ALDH1` (C5I9X1), `nucleus`, `FPP synthase reaction` (unsourced).
    Wrong: `dimethylallyl pyrophosphate` and `Pi` (finding 2). All reactions and transports were compared: one disagreement, `AaDHAADH(P26L)-catalyzed conversion of AA to DHAA`
    (a spacing difference in the quote); it becomes sourced with F1's matcher.
  - Break-it cases that hold: malformed ChEBI / UniProt / KEGG / HMDB ids refused; a label with an empty record is not a source; a short quote and an invented quote are not sources;
    an SBML-only compartment is unsourced; `legacy_id_unverified` counts as sourced but is reported apart.
  - Adapter: I ran F1's real gate (3606cfca) over the four real payloads. No dropped quote is used as a source, also when the text is still on the row; gated and ungated verdicts are equal;
    a gate that ran without paper text changes nothing; no `quote_gate` key gives the old numbers. `not_checked` is separate (synthetic fixture only: no real row has one).
  - `not_stated`: on real OQ-50 output (oq50-head9d) 4 "location not stated" compartments are tier 6, never sourced, listed apart; 17 steps counted with place not stated.
  - F5 mark: the `noid` class and `data-noid` are read, `t2pw:noDatabaseId` is read in the SBML, and none of the 99 species that have their id is falsely flagged.
  - With F1's modules the counter follows F1's matcher without a change: unsourced 34 -> 32 (`gut lumen` and the P26L reaction become sourced).
  - Tests: the dropped-quote test asserts both with and without the gate record, so it fails without the adapter; the tier test fails if a label counts. Neither covers findings 1 to 3.

Not checked:
  - The focused tests were not re-run by me: I queued them, but another session's live run (`oq12b-rec2`) held the heavy lock, so I cancelled the job (no process left).
    The implementer's queue log `C:/t/vis-runs/logs/oq/OQ-F2-ad1.log` says 9 passed, 0 survivors; only docs changed after that commit.
  - Tier 4 quotes and `not_checked` on real data (no such row exists). Whether a quote supports its element: `ASS1 reaction` rests on "CPS1, OTC, ASS1 and ASL", a list of names.
  - F2 merged with F1, F5 and OQ-50 in one tree.

Beside the task (payload defects, not F2's code):
  - artemisinin `dihydroartemisinic acid` carries the ids of dehydroascorbic acid (CHEBI:17242, KEGG C00425, HMDB0001264, PathBank 977, resolved_name "Dehydroascorbic acid"). It passes A3 with a wrong molecule's ChEBI id.
  - biotin: the compound named `glycogen` carries biotin's ids (CHEBI:15956), as the RESULT says.
  - `oq-train1/urea_cycle/error.txt` ends with `TypeError: unhashable type: 'list'`.
