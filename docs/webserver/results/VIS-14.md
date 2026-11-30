# VIS-14: PathWhiz draws our short protein labels

Branch `vis/short-labels` (from `webserver/refactor` 864ee73f). Code: `src/t2pw/pwml/writer.py`
(`_short_protein_labels`, `SHORT_LABEL_MAX`), test `tests/test_pwml_vis14_short_labels.py`.

## 1. How each side picks the text

PathWhiz (`C:/t/pwpr/latest`, read only):
- `protein_location.js.coffee:129-143` `text()`: label-type `subunit` -> protein `name`; `protein` -> the complex name;
  `gene` -> protein `gene_name`; `uniprot` -> uniprot id; `none` -> empty. A missing text on any other type prints "Unknown".
- `app/models/data/protein_complexes/protein.rb:64,171-180`: `before_validation :check_uniprot, if: :uniprot_id_changed?`
  overwrites `name`, `gene_name`, description, species and sequence from UniProt for every protein with a `uniprot-id`.
  This is why the PWML name "EntC" was drawn as "Isochorismate synthase EntC": the record name is replaced on import.
- The PWML protein record has no short-name field; PathBank reference PWMLs (`PW000779`) carry `gene-name` and use
  label-type `subunit` (14,897), `protein` (809), `none` (86), `gene` (33), `uniprot` (2).

Ours: `src/t2pw/render/pathbank.py:345` (definitions: `short-name` or `gene-name`) and `:432-440` (protein-location:
`gene` -> gene-name else name; `subunit` -> protein name). The results page shows the record name, which is short in
our PWML (EntC) but is not what PathWhiz draws.

## 2. What was changed

After layout, a protein whose name is one word of at most 12 characters (EntC, TonB, holo-EntB) gets
`<gene-name>` = its own name, and its protein locations with label-type `subunit` become `gene`. Name, ids, uniprot-id
are untouched. Locations labelled `protein` (complex name), `none`, and long or multi-word names are untouched.
All 349 gene-names changed were empty before.

Result in PathWhiz: because the importer replaces `gene_name` with UniProt's, the oval shows UniProt's gene symbol in
lower case (entC, entB, entE, entF), not our "EntC". It is short, but case differs from our results page. Proteins with
no UniProt id would show our own text. Our page and PathWhiz therefore differ only in case.

## 3. No-regression A/B (base 864ee73f vs head 28720da3), `evidence/VIS-14/ab/`, `scripts/abdiff14.py`
97 corpus PWMLs + 9 showcases, replayed offline. Parallel tree walk, per element text/attribute compare.
- Corpus: 97 files, 27 identical; changed elements: `protein/gene-name` 266 (empty -> name), `protein-location/label-type` 309 (subunit -> gene).
- Showcases: 9 files, 1 identical; `protein/gene-name` 83, `protein-location/label-type` 104.
- Unexplained differences 0; element counts and structure equal in every file; no other tag, no id, no name changed.

## 4. PathWhiz A/B (queued heavy job, project t2pw-pwdraw, containers stopped, 0 survivors), `evidence/VIS-14/pathwhiz/`
enterobactin, menaquinone, chlorophyll, base vs head. Success all; error dicts identical (chlorophyll 18 errors in both,
the old nucleic-acid / interaction ones; the other two 0); `created` record counts identical (`pwcmp14.txt`).
Screenshots: enterobactin ovals go from "Isochorismate synthase EntC", "Enterobactin synthase component B/F/E" to
"entC", "entB", "entF", "entE" (`enterobactin_*_zoom.png`).

## 5. Byte pins re-recorded (separate fixture-only commits)
The first suite2 (tree 307d7a90) failed 3 tests in `test_equivalence_app_vs_service` (all 3 pin the recorded sour-taste
PWML), and `test_orch768_replay_corpus[sour_taste]` failed in the extra run. Cause: only protein `gene-name` and
`label-type` lines changed (diff in `evidence/VIS-14/rerecord/`, old pin reproduced with the writer step switched off,
`scripts/rerecord14.py`). Same two pins VIS-9 moved, same method.
- `f17cab46`: `tests/fixtures/equivalence/sour_taste_v2_strict.json.gz` `recorded.pwml_sha256` and `pwml_files` 25dea135...495b -> 101e1eb9...af8a, `pwml_bytes` 53554 -> 53589, `outcome.message` byte count.
- next commit: `tests/fixtures/orch768/legs.json` and `docs/pwml_recovery_sprint/evidence/orch768_corpus_manifest.json`, leg `sour_taste_v2-strict/2026-10-24_0042` PWML sha 0d0d7db0...677f -> 4ac63225...a054, bytes 46008 -> 46025.
No test logic edited.

## 6. Gates
Focused (new test + writer, layout, vis5, vis13): 87 passed, 0 survivors. Final suite2 and eq-app/orch768 results are in the report and
`evidence/VIS-14/logs/` (`s2_final.log`).

## Open questions for the PO
1. Case. PathWhiz can only show UniProt's gene symbol (lower case entC) for a UniProt protein, because the importer
   overwrites the name and gene-name. To get "EntC" exactly the importer must skip `check_uniprot` when the PWML carries
   a name/gene-name (a one-line change in `protein.rb`, in the patched `t2pw/latest` and in production). Options:
   (a) accept lower-case symbols (done, no importer change); (b) patch the importer, cost: touches production PathWhiz
   which you said you will fix yourself; (c) write label-type `uniprot` (shows the id, not wanted).
2. Rule limit. One word, 12 characters. Multi-word short names ("Protein TonB" style) and gene symbols over 12 characters
   keep the full UniProt name. Widening it costs more labels that may no longer fit the oval; a symbol-looking test
   instead of a length test is possible.
3. If UniProt has no gene symbol for a protein, PathWhiz would print "Unknown" for its gene-labelled location. Not seen in
   the three tested pathways; the corpus was not imported (cost: about 30 min per 3 pathways). Say if you want a wider import sweep.
