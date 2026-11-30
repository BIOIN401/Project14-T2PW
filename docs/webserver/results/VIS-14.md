# VIS-14: PathWhiz draws our short protein labels

Branch `vis/short-labels` (from `webserver/refactor` 864ee73f). Code: `src/t2pw/pwml/writer.py`
(`_short_protein_labels`, `_is_symbol`, `_known_gene_symbol`, `SHORT_LABEL_MAX`), test
`tests/test_pwml_vis14_short_labels.py`. Review round 1 (CHANGES_REQUESTED, F1-F5) is folded in below.

## 1. How each side picks the text

PathWhiz (`C:/t/pwpr/latest`, read only):
- `protein_location.js.coffee:129-143` `text()`: label-type `subunit` -> protein `name`; `protein` -> the complex name;
  `gene` -> protein `gene_name`; `uniprot` -> uniprot id; `none` -> empty. A missing text on any type but `none` prints "Unknown".
- `app/models/data/protein_complexes/protein.rb:64,171-180`: `before_validation :check_uniprot, if: :uniprot_id_changed?`
  overwrites `name`, `gene_name`, description, species and sequence from UniProt for every protein with a `uniprot-id`.
  `lib/uniprot_blast.rb:88` sets `gene_name` to the first `<gene>` name of the UniProt entry, or nil when the entry has none.
  So the PWML name "EntC" was drawn as "Isochorismate synthase EntC": the record name is replaced on import.
- The PWML protein record has no short-name field. PathBank reference PWMLs (`PW000779`) carry `gene-name` and use
  label-type `subunit` (14,897), `protein` (809), `none` (86), `gene` (33), `uniprot` (2).

Ours: `src/t2pw/render/pathbank.py:345` (definitions: `short-name` or `gene-name`) and `:432-440` (protein-location:
`gene` -> gene-name else name; `subunit` -> protein name). Our results page shows the record name, which is short in our
PWML (EntC) but is not what PathWhiz draws.

## 2. What was changed (final rule)

After layout, a protein location with label-type `subunit` becomes `gene`, and the protein gets `<gene-name>` = its own
name, only when all of these hold:
1. the name is a symbol (`_is_symbol`): one word, at most 12 characters, with a digit, a hyphen, an internal capital
   (lower then upper) or all capitals. EntC, TonB, NDM-1, GluTR1, holo-EntB, Kir2.1, CERT pass. Insulin, Catalase,
   Rhodopsin, Thioredoxin, Hemoglobin, Ferredoxin do not (F3);
2. the protein has no `gene-name` already (F4: never overwritten);
3. PathWhiz cannot print "Unknown" (F1): the protein has no uniprot-id, or the payload already holds a non-empty gene symbol
   for it (record `gene_name`, `mapped_ids.gene_name`, or a mapping candidate with the same UniProt accession). No network call.

Name, ids and uniprot-id are untouched. Locations labelled `protein` (complex name) or `none` are untouched.
Explicit decisions (F3): **Fur, Prickle, Inturned keep `subunit`** (plain words by shape; Fur has a one-capital word shape that
cannot be told from Prickle or Inturned). Also kept as `subunit` by shape: SPTssa, BBLa.

Counts (97 corpus + 9 showcases): the first version switched 349 proteins (413 locations). Now 335 proteins stay `gene`
(335 locations); 14 proteins revert to `subunit`: 7 by shape (Fur x2, Prickle, Inturned, SPTssa x2, BBLa) and 7 because the
payload holds no gene symbol for the UniProt protein (DltA, DltD, GmhA, HldE, GmhB, CsrA, MenD). All 335 that stay have a UniProt
id and a known symbol; none was switched for lack of a uniprot-id. (`evidence/VIS-14/ab/counts_v1_vs_v2.txt`, `scripts/counts14.py`.)
Residual risk: the payload's symbol can itself come from the extraction or the PathBank row rather than UniProt, so an
"Unknown" is not impossible; it is much less likely than with the first version.

## 3. What PathWhiz then shows (F2, correction of the first record)

PathWhiz does not show our text for a UniProt protein: it shows **UniProt's first gene name**, which replaces our `gene-name`
on import. Examples: EntC -> entC, EntB and holo-EntB -> entB, EntE -> entE, EntF -> entF (seen in the screenshots);
GluTR1 -> HEMA1; NDM-1 -> bla-ndm (from the cache); and likely Kir2.1 -> KCNJ2, CERT -> CERT1, PSAT -> PSAT1. Our own text is drawn
only for a protein with no uniprot-id (no such case occurs in the 335). So the result is a short symbol, often not our spelling
and not always readable as our label. See the open questions.

## 4. No-regression A/B (base 864ee73f vs head e7af5eed), `evidence/VIS-14/ab/`, `scripts/abdiff14.py`
97 corpus PWMLs + 9 showcases, replayed offline, parallel tree walk comparing every element's text and attributes.
- Corpus: 97 files, 30 identical; `protein/gene-name` 255 (empty -> name), `protein-location/label-type` 255 (subunit -> gene).
- Showcases: 9 files, 1 identical; `protein/gene-name` 80, `protein-location/label-type` 80.
- Unexplained differences 0; element counts and structure equal in every file; no other tag, id or name changed.
(First version, for comparison: 266+83 gene-names, 309+104 label-types.)

## 5. PathWhiz import A/B (queued heavy job, project t2pw-pwdraw, containers stopped, 0 survivors), `evidence/VIS-14/pathwhiz/`
enterobactin, menaquinone, chlorophyll, base vs final head. Success for all; error dicts and `created` record counts identical to
base (`pwcmp14.txt`; chlorophyll 18 errors in both arms, the other two 0). The head PWMLs of enterobactin and chlorophyll changed
with the review fixes, so the head arm was re-run (menaquinone's is unchanged); first-version outputs are in `pathwhiz_v1/`.
Enterobactin ovals go from "Isochorismate synthase EntC", "Enterobactin synthase component B/F/E" to entC, entB, entF, entE.

## 6. Byte pins re-recorded (separate fixture-only commits)
Only protein `gene-name` and `label-type` lines changed (diffs in `evidence/VIS-14/rerecord/`; the old pin was reproduced with the writer
step switched off, `scripts/rerecord14.py`, `rerecord14b.py`). Same two pins VIS-9 moved, same method. No test logic edited.
- `f17cab46` then `5e6ebfe5`: `tests/fixtures/equivalence/sour_taste_v2_strict.json.gz` `recorded.pwml_sha256` and `pwml_files`
  25dea135...495b -> 101e1eb9...af8a -> d9c3b568...6ef2, `pwml_bytes` 53554 -> 53589 -> 53595, `outcome.message` byte count.
- `a4fb9319` then `5e6ebfe5`: `tests/fixtures/orch768/legs.json` and `docs/pwml_recovery_sprint/evidence/orch768_corpus_manifest.json`,
  leg `sour_taste_v2-strict/2026-10-24_0042` PWML sha 0d0d7db0...677f -> 4ac63225...a054 -> 99e53fab...a16c, bytes 46008 -> 46025 -> 46034.

## 7. Gates
Focused (new test file + writer, layout, vis5, vis13): 111 passed, 0 survivors. Final suite2 (counts, clean tree, HEAD stamped,
0 survivors, BW_EXIT) is in `evidence/VIS-14/logs/s2_final2.log`; the first-version run is `s2_final.log`.

## 8. Dead ends and failures
- The first re-record attempt ran the old and new writer in one process: `rr14_queue.log:72` BW_EXIT=1, "t2pw.llm.client is already
  imported: run the equivalence test in its own process". Fixed by one process per mode (`rerecord14.py OUTDIR old|new`).
- First suite2 (tree 307d7a90): `test_equivalence_app_vs_service` 3 failed (the three pins on the recorded sour-taste PWML) and
  `test_orch768_replay_corpus[sour_taste]` 1 failed in the extra run; both were the pins above, nothing else.
- First version (all one-word names up to 12 characters switched) was rejected in review: UniProt entries with no gene name make
  PathWhiz print "Unknown" where it showed UniProt's full name before (a loss), and ordinary words (Insulin, Fur) were switched.
- Considered and not done: label-type `uniprot` (shows the accession, not wanted); writing a UniProt gene lookup at export time
  (network at export, ruled out).

## Open questions for the PO
1. **Case and spelling.** For a UniProt protein PathWhiz can only show UniProt's first gene name, never our spelling: entC, not
   EntC; HEMA1, not GluTR1; bla-ndm, not NDM-1; probably KCNJ2 for Kir2.1. To show our text exactly the importer must skip
   `check_uniprot` (or keep a PWML-supplied name/gene-name) in `protein.rb`. Options: (a) accept UniProt gene symbols (current, no
   importer change, labels are short but sometimes unfamiliar); (b) patch `protein.rb` in `t2pw/latest` and production (cost: production
   PathWhiz, which you said you will fix yourself); (c) revert this task and keep full UniProt names (cost: back to the squeezed ovals).
2. **Which names count.** The shape rule is one word, 12 characters, digit / hyphen / internal capital / all capitals. Fur, Prickle,
   Inturned, SPTssa, BBLa keep the full name. Loosening it gains a few more short labels, costs more risk of a symbol that does not
   read as the protein.
3. **"Unknown" residue.** A protein is switched only when the payload holds a gene symbol for it; if that symbol came from our
   extraction or PathBank rather than UniProt, UniProt may still lack one and PathWhiz prints "Unknown". Not seen in the three
   pathways imported; the corpus was not imported (about 30 min per 3 pathways). A wider import sweep would measure it.
