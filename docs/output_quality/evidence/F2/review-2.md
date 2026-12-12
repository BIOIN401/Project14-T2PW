VERDICT: CHANGES
Reviewed: oq/F2-source-count 119e7c83..ac555340 (code b591f6a8), round 2

The claimed numbers reproduce exactly. Rejected ids, zero ids and tier 5 are fixed. Multi-line titles are fixed for today's integration and F5 drawings,
but the same phantom fault is still there on OQ-50 drawings. One blocking fix, a few lines.

Findings (most severe first):

  [blocking] src/t2pw/vision/checks/source_count.py:392 `FOLD_NOTE`: the list of line-1 notes is incomplete. Review 1 asked for every fold note the drawing model writes.
  OQ-50 (`drawing_model.py:348`, commit b3fe32b1, 2026-12-11 20:05, before this fix) writes
  `CPS1 (same protein as the complex Carbamoyl-phosphate synthase [ammonia], mitochondrial (its one component); drawn as one node)`, and
  OQ-50 `render.py:240` writes `ATP (database name: Adenosine triphosphate)`. Neither is stripped, so each such node becomes a phantom unsourced element without an id.
  Failure scenario, real run `C:/t/vis-runs/out/oq/r4-four` (OQ-50 head f8e3864f, made today):
      as is                        elements 274, unsourced 63, no-id items 73 (urea_cycle 101 / 23 / 28, irinotecan 42 / 11 / 8)
      with both notes stripped     elements 237, unsourced 26, no-id items 36 (urea_cycle  86 /  8 / 13, irinotecan 35 /  4 / 1)
  `oq50-head9f`: 480 / 128 / 132 as is, 443 / 91 / 95 stripped. OQ-50 is next to merge and OQ-82 reads these numbers. The merged renderer (int and OQ-50m, `render.py:251-252`)
  puts any `fold_note` on line 1, so "same protein as" stays after the merge unless the merge drops that note; "database name" moves to its own line there.
  Fix: do not depend on the wording. Look up the whole first line in the payload; if no row matches, cut at each " (" from the right until a row matches; only then use the
  stripped text. At the least add `same protein as ` and `database name: ` to the pattern. Add a test with both titles, and re-run on `r4-four` (expected 237 / 26 / 36).

  [should-fix] source_count.py:724 and :768: an output that is there but empty still passes. A 0-byte `served.sbml`, an SBML with no species, or a drawing whose view holds no
  node is not "missing". Failure scenario (synthetic, one sourced molecule and one unflagged no-id molecule): with the real SBML A3 is False; with a 0-byte `served.sbml`
  A2 is True and A3 is True, `incomplete` is empty. No such file exists on disk today (all runs under out/oq checked), so this is not blocking.
  A cut-off `served.sbml` raises ParseError, and one without a model raises AttributeError: the whole run then gives no report, for the good pathways too.
  Fix: treat an SBML that is empty, does not parse or has no species, and a drawing with no node, as missing.

  [should-fix] source_count.py:402 `_node_name`: a trailing `[...]` that belongs to the name is cut off as the kind. `glutamate synthase [NADPH]` with UniProt P12345 on its row
  becomes the phantom `glutamate synthase`, not in payload, unsourced. Names such as "Superoxide dismutase [Cu-Zn]" are normal UniProt names. No entity name in the 486 saved
  payloads I read ends that way; `Carbamoyl-phosphate synthase [ammonia], mitochondrial` escapes only because of its tail. The renderer writes `[kind]` for compounds only
  (`render.py`: `cls if etype == "compound" else ""`). Fix: strip it only when `data-ent` starts with `compound:`. Looking up the whole first line first also solves it.

  [should-fix] source_count.py:462 `species_for`: 12 drawn complexes are counted twice, so 217 should be 205. The drawn node `Cocaine esterase` (data-ent `protein_complex:pc_1`) is
  matched by alias to the protein row CES2, while the SBML species goes to the complex row: one thing, two elements. With the node's own type from `data-ent` as the hint:
  elements 205 (irinotecan 38, urea_cycle 91), unsourced 36, no-id items 23, the same A2 and A3 results. The docstring says "one per molecule name", so 217 is the wrong total.
  The RESULT mentions the 12 but keeps 217 because "the baseline element set must stay", which is not a reason. It can also hide a miss: an unflagged complex with one
  component without UniProt, whose name is an alias of a protein that has one, is counted as that protein, and the A3 drawing test passes (synthetic case).

  [should-fix] source_count.py:274: an id that the mapper rejected but that is still on the row counts as a source. Examples on oq50-head9f: chlorophyll `Chlide b` (PathBank 41098, name gate
  `implausible_name_match`), lipid-a `lauroyl-ACP` (247739). The five rows I opened carry the right molecule or protein, and for compounds the status
  `legacy_id_unverified` puts them in the "unverified" column. For proteins (urea_cycle `eNOS` P29474, ceramide `CERT` Q9Y5P4) the id is reported as verified.
  This follows the rule review 1 set. Minimum fix: report an id listed in `rejected_mapped_ids` as unverified, for proteins as well.

  [nit] tests/test_oq_F2_review1.py: the guard test replaces `_guarded_ids`, so no test shows the real guard refusing an id. The real `Pi` row (`pathbank_compound_id` 629, no `mapped_ids`) would do.
  [nit] The kind is lost when a line follows it (`H+\nadded from Rhea ... [ion]\nfrom a database: ...`). No effect today.
  [nit] The module docstring still says the renderer emits no flag; F5 does.

State of the five review 1 items:
  1. multi-line titles (blocking): fixed for oq/integration, train-1 and F5 drawings; NOT fixed for OQ-50 drawings (blocking finding above).
  2. rejected ids (blocking): fixed. Lineage-only ids no longer count; the repo guard decides for compounds.
  3. missing outputs (blocking): fixed for a missing payload, SBML or drawing, for unreadable SVGs and for 0 elements; an empty or broken SBML is left (should-fix above).
  4. zero ids (should-fix): fixed.  5. tier 5 (should-fix): fixed, the list is empty, so nothing can be tier 5.

Checked and found sound:
  - Re-run through bounded_run, one script at a time, 0 surviving processes:
    oq-wA2 217 / 36 unsourced / 6 no UniProt / 17 no ChEBI, every element equal to the committed JSON; oq-F5-after 217 / 36, A3 23 of 23 flagged in the drawing and in the SBML, PASS;
    oq-train1 3 incomplete pathways with the TypeError line, A2 and A3 fail. The committed `.md` files for oq-F5-after and oq-train1 equal mine.
  - Hand check against the raw rows and the paper text (own letters-and-digits search), all verdicts right:
    `Pi` (only PathBank 629, refused; unsourced), `dimethylallyl pyrophosphate` (KEGG C00235 only in lineage, rejected; unsourced), `Ca++` (oq50-head9f, KEGG C00011 rejected; no id),
    `AMP` and `CoA` (one PathBank id each, sourced, reported as unverified), `SN-38` (CHEBI:161315 and quotes), `Cocaine esterase` (complex 817, CES2 O00748),
    `glutamine synthetase` (component "Unknown"; sourced by a quote that names it, no UniProt), `iNOS reaction` twice (one quote in the paper plus RHEA:19897; the other quote is not, Rhea only),
    `BioD reaction` (quote not in the paper; unsourced), `gut lumen` (no id, no quote; unsourced).
    `AaDHAADH` is unsourced by strict matching; my looser search finds its step quote, the spacing case review 1 recorded, which F1's matcher settles.
  - Not sourced on a label alone: `paper`/`db` label, matched status with an empty record, lineage without an id on the row, a rule name not in the list, "Unknown" UniProt: all give no source.
  - Title parser: names with parentheses (`irinotecan (CPT-11)`, `NAD(P)H`), `[2Fe-2S] cluster`, joined fold notes, notes with nested parentheses, F5 marks: right.
    9172 drawn nodes over 14 runs compared with their `data-ent`: the only compounds and proteins that find no payload row are the OQ-50 notes above.
  - Tests: I called all 18 test functions directly: 18 pass on the new source; on the round 1 source all 9 new tests fail, so they test the change. The log OQ-F2-fx1 says 18 passed, 0 survivors.
  - The edited test (`test_tiers_labels_svg_only_and_flags`) only sets the rule list; its assertions are unchanged. It is F2's own test, not an older one.
  - Boundary: new files only, no golden-seam file, secret, cache or quarantine report; fatal lint clean; worktree clean.

Not checked:
  - The pytest run itself was not repeated through the queue (functions called directly instead).
  - F2 in one tree with F1, F5 and OQ-50 together; a final merged OQ-50 render does not exist yet.
  - Whether PathBank 32 and 1099 really are AMP and CoA: the guard accepts them, I did not query the database.

Beside the task (payload, not F2): biotin's central compound is still named `glycogen`; `dihydroartemisinic acid` still carries dehydroascorbic acid's ids and passes A3.
