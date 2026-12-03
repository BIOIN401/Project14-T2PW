# VIS-33: were the compound ids dropped by the 2026-12-03 replay wrong or right?

Assessor record (opus, read-only). Written 2026-12-03. No code, no commit.

## Question

The PO's no-regression rule says text->PWML output must never get worse. A replay of the 8 showcases on code `74754359`
(PWML in `C:/t/vis-pw12-work/cc_show/d1203/`) changed compound ids compared with the VIS-12 files
(`C:/t/vis-pw12-work/cc_show/v12base/`). For each changed compound: was the dropped or changed value wrong (**fine**),
was a right value lost (**regression**), or is the evidence missing (**cannot tell**)?

## Method

What I checked myself:

- Re-ran `C:/t/draw1203/ids.py v12base d1203`. It reports 19 changed compound records in 6 of the 8 files
  (ceramide-sphingolipid and sour-taste have none). Isochorismate appears twice: once in enterobactin, once in menaquinone.
- PubChem PUG REST, one batch call per question (User-Agent `t2pw-vision/0.1 (research tool)`):
  - All 13 dropped numbers looked up **as substances (SIDs)**. Every one is a KEGG deposit, and every one's KEGG
    registry id is the KEGG id the same PWML record already carries (for example SID 7689 -> KEGG C05307, which is
    chlorophyll b's KEGG id in the PWML).
  - The same 13 numbers looked up **as compounds (CIDs)**. Each one is an unrelated compound, or a record with no
    name: 7689 is N-(4-hydroxyphenyl)octadecanamide, 4086 is metaproterenol, 8056 is 1,4-dibromobutane, 47205730 is
    C10H17N3O3 (aspartate is C4H7NO4), and 384585059 returns no properties.
  - Standardised CIDs: SID 5261 -> CID 4971 "protoporphyrin IX" (the right compound for that record). SID 7689 ->
    CID 46173742 (the worker lists 3 CIDs for it; with `cids_type=standardized` I get only 46173742).
  - UMP's old ids: CID 440448 is "uridine 5'-(3-{2-acetamido-...pentaazaicosan-19-yl...}dihydrogen diphosphate)",
    C40H65N9O26P2, which is a UDP-MurNAc pentapeptide. UMP is CID 6030 "Uridine Monophosphate", C9H13N2O9P.
  - MK's old CID 13418 is the CID of an unrelated chlorinated triazine (C4Cl4N4). As a SID, 13418 is KEGG's deposit
    for C11239, whose standardised CID 5281888 is MK-571, a leukotriene-receptor drug.
- ChEBI backend API: **CHEBI:17277 is "UDP-N-acetylmuramoyl-L-alanyl-gamma-D-glutamyl-L-lysyl-D-alanyl-D-alanine", not
  UMP.** UMP is CHEBI:16695 "uridine 5'-monophosphate" (the worker's 57865 is the 2- ion form). CHEBI:6619 is "MK 571".
  CHEBI:67375 is noreugenin.
- PathBank names of the old ids, from `data/pathbank_compound_names.json.gz` (VIS-18's read-only name snapshot, built
  2026-12-01; no DB call). 58034 has only the name "MG(16:0/0:0/0:0)" (a monoacylglycerol). 21430 is Isobiflorin
  (8-C-glucosylnoreugenin). 41234 is UDP-MurNAc-pentapeptide. 41675 is demethylmenaquinone-7 (DMK-7). 15980 is
  melleolide K. These match the VIS-13 audit (`VIS-13.md` lines 67-80) and VIS-9 (lines 366-367).
- The new 2000x numbers are **local ids, not PathBank ids**. `pwml/writer.py:1035` creates `IdFactory(20000)`. At
  lines 1535-1550, a refused record (VIS-13 short-name refusal, or VIS-18 unconfirmed fallback) gets the next local id,
  issued after every other compound's. Records with no PathBank id already used local 2000x ids in v12base
  (2,3-diacylglucosamine 20014, Kdo-lipid A 20001).
- The stale `final_payload.json` claim is **true, and expected**. In `show/d1203/`, menaquinone's and lipid-a's
  `final_payload.json` files are byte-identical to the v12base ones. Both the payload and `pathway.pwml` were written by
  the d1203 run (2026-12-03 13:10:13 for menaquinone). `pathway.pwml` there is byte-identical (sha256) to the
  `cc_show/d1203` copy. `C:/t/vis-pw8-work/scripts/show_replay.py` lines 64-93 write the payload after the offline id
  fill. The refusals happen inside the PWML writer at export (VIS-18 RESULT section 2: "Payloads already hold the
  fallback id on the row ... so this is where the output changes"). So the payload is the writer's input, and the PWML
  is the output that was judged.
- The DMK context comes from the paper behind the menaquinone showcase (PMC12421875; the leg's `01_source_text.txt`).
  The paper says "demethylmenaquinone (DMK)" with no chain length. The only chain lengths in the text ("menaquinone-7",
  "menaquinone-8") are in titles of cited papers about other organisms.
- The commit graph (read-only `git log`): 582a27dc is an ancestor of 74754359. The id-relevant merges in the range are
  VIS-13 `d95b7d15`, VIS-15 `1c888bde`, VIS-17 `2061c993`, VIS-18 `ef0c8c65` and VIS-19 `f9ca2f90`.
- Rulings read: `results/VIS-18.md`, `results/VIS-19.md`, `results/VIS-13.md` (sections 1-2), and
  `results/HANDOFF-2026-11-30.md` (PO rulings 2 and 3). The rulings are recorded in the handoff. `DECISIONS.md` has no
  entry on compound fallback or full names.

What I took from the worker without re-checking it: the "correct CID" column of `evidence.md`, which comes from PubChem
name searches. It is not needed for any ruling here, because no right CID was lost.

## Per-compound table

Old -> new tuples are (PathBank `<id>`, KEGG, ChEBI, HMDB, PubChem CID), from `ids.py`.

| # | pathway | compound | old -> new | what the old value was | ruling | reason (source) |
|---|---|---|---|---|---|---|
| 1 | chlorophyll | Mg2 | PathBank 58034 -> local 20010 (no ids before or after) | PathBank 58034 = MG(16:0/0:0/0:0), a monoacylglycerol, not Mg2+ | fine | wrong short-name match removed by VIS-13 `d95b7d15` (VIS-13 audit line 68; names snapshot) |
| 2 | chlorophyll | chlorophyll b | CID 7689 -> none | KEGG SID for C05307 (chlorophyll b). As a CID, 7689 is N-(4-hydroxyphenyl)octadecanamide | fine | a SID written as a CID; VIS-15 `1c888bde` (PubChem, checked) |
| 3 | chlorophyll | phytyl pyrophosphate | CID 7791 -> none | KEGG SID for C05427. CID 7791 is bis(2-ethylhexyl)amine | fine | SID as CID; VIS-15 (PubChem, checked) |
| 4 | chlorophyll | protoporphyrin IX | CID 5261 -> none | KEGG SID for C02191 (standardised CID 4971, protoporphyrin IX). CID 5261 is a phosphocholine ceramide | fine | SID as CID; VIS-15 (PubChem, checked) |
| 5 | coenzyme-a | aspartate | CID 47205730 -> none | KEGG SID for C16433. CID 47205730 is C10H17N3O3, not aspartate | fine | SID as CID; VIS-15 (PubChem, checked) |
| 6 | coenzyme-a | pantoate | CID 3805 -> none | KEGG SID for C00522. CID 3805 is a macrolide, C45H73NO16 | fine | SID as CID; VIS-15 (PubChem, checked) |
| 7 | enterobactin | isochorismate | CID 4141 -> none | KEGG SID for C00885. CID 4141 is 5-methylfurtrethonium | fine | SID as CID; VIS-15 (PubChem, checked) |
| 8 | furochromone | noreugenin | PathBank 21430 -> local 20008 (KEGG C20462 and ChEBI 67375 kept) | PathBank 21430 = Isobiflorin, a C-glucoside of noreugenin | fine | VIS-18 `ef0c8c65`: the unconfirmed fallback is refused (PO ruling 2, accurate fallback; VIS-18 audit "wrong"). The right KEGG and ChEBI ids stay (ChEBI 67375 = noreugenin, checked) |
| 9 | lipid-a | 2,3-diacylglucosamine | CID 7385 -> none | KEGG SID for C04824. CID 7385 is 3-amino-4-hydroxybenzenesulfonic acid | fine | SID as CID; VIS-15 (PubChem, checked) |
| 10 | lipid-a | Kdo-lipid A | CID 384585059 -> none | KEGG SID for C21998. As a CID it has no name or formula | fine | SID as CID; VIS-15 (PubChem, checked) |
| 11 | lipid-a | Kdo-lipid IVA | CID 8296 -> none | KEGG SID for C06024. CID 8296 is bis(2-chloroethyl) vinylphosphonate | fine | SID as CID; VIS-15 (PubChem, checked) |
| 12 | lipid-a | UMP | PathBank 41234, ChEBI 17277, CID 440448 -> local 20019, no ids | all three belong to UDP-MurNAc-pentapeptide: PathBank 41234, ChEBI 17277 (UDP-MurNAc-L-Ala-gamma-D-Glu-L-Lys-D-Ala-D-Ala) and CID 440448 (C40H65N9O26P2). UMP is CHEBI:16695 and CID 6030 | fine | wrong short-name row and the ids that came with it; VIS-13 `d95b7d15` (PWML), VIS-17 `2061c993` (SBML) (ChEBI and PubChem, checked) |
| 13 | lipid-a | myristoyl-ACP | CID 8056 -> none | KEGG SID for C05761. CID 8056 is 1,4-dibromobutane | fine | SID as CID; VIS-15 (PubChem, checked) |
| 14 | menaquinone | 1,4-dihydroxy-2-naphthoic acid | CID 6435 -> none | KEGG SID for C03657. CID 6435 is alloxantin | fine | SID as CID; VIS-15 (PubChem, checked) |
| 15 | menaquinone | SEPHCHC | CID 51090848 -> none | KEGG SID for C16519. CID 51090848 is a nitroindole amide, C16H19N3O4 | fine | SID as CID; VIS-15 (PubChem, checked) |
| 16 | menaquinone | DMK | PathBank 41675 -> local 20003 (no ids before or after) | PathBank 41675 = demethylmenaquinone-7. The paper names DMK with no chain length | fine | VIS-18 `ef0c8c65`: an unconfirmed fallback is refused (PO ruling 2). The VIS-18 audit rated it "doubtful", a representative form. Nothing in the paper confirms the -7 form, so the id is not shown to be right (paper text, checked) |
| 17 | menaquinone | MK | PathBank 15980, CID 13418 -> local 20004, no CID (CAS 115104-28-4, KEGG C11239 and ChEBI 6619 kept) | PathBank 15980 = melleolide K. CID 13418 is a chlorinated triazine; as a SID it is KEGG's deposit for C11239, which is MK-571 | fine | wrong short-name row (VIS-13 `d95b7d15`) and a SID written as a CID (VIS-15). Both values were wrong (PubChem, checked). See Observations: the kept ids are also wrong |
| 18 | menaquinone | isochorismate | CID 4141 -> none | KEGG SID for C00885. The same value as row 7 | fine | SID as CID; VIS-15 (PubChem, checked) |
| 19 | menaquinone | menaquinone | CID 4086 -> none | KEGG SID for C00828. CID 4086 is metaproterenol | fine | SID as CID; VIS-15 (PubChem, checked) |

## Totals

19 changed compound records (18 different compound/value pairs; isochorismate is counted in two files):
**19 fine, 0 regression, 0 cannot tell.**

- 14 records lost a KEGG PubChem SID that had been written as a CID. All 13 numbers check as KEGG SIDs for the
  record's own KEGG id, and none is a CID of the compound.
- 5 records lost a wrong PathBank row. 3 of them (Mg2, UMP, MK) were short-name matches (VIS-13). 2 of them
  (noreugenin, DMK) were unconfirmed fallbacks (VIS-18; noreugenin wrong, DMK doubtful).
- UMP also lost the wrong row's ChEBI and CID. MK also lost a SID written as a CID.
- No right id was lost. No id was added or changed to another database row.

## Regressions

None. No commit is blamed, and no PO question about a regression is needed.

## Open questions (not regressions; observations for the PO)

1. **MK still carries MK-571's ids in both versions.** CAS 115104-28-4, KEGG C11239 and ChEBI 6619 ("MK 571") are on the
   MK record in v12base and in d1203 alike. They describe a leukotriene-receptor drug, not menaquinone. The text says
   "MenG demethylates DMK to generate MK", so MK is menaquinone. Neither VIS-13 nor VIS-18 removed these ids. They do
   not come from the refused PathBank row; the likeliest source is an enrichment lookup of the bare string "MK", but
   this was not traced. This is an existing wrong output, not a loss.
   - Option (a): leave it. Cost: none; the wrong claim stays.
   - Option (b): a VIS-19-style full-name check on the enrichment ids (the paper defines "menaquinone (MK)" only
     loosely). Cost: a biology-path task with its own A/B.
   - Option (c): a reviewed `different` entry for (MK, ChEBI 6619 / KEGG C11239). Cost: one data row, but the
     confirmation file today holds PathBank pairs only, so this needs a small code change.
2. **Mg2 and UMP now have no id at all.** Nothing right was lost, but nothing right was gained either: Mg2+ and UMP
   (CHEBI:16695, CID 6030) are common compounds, and the full-name or cofactor path did not reach them. This is a gap
   for a later task, not a regression.
3. **Local ids overlap PathBank id numbers.** Local ids 20000+ are also real PathBank compound ids (for example 20010 =
   3-beta-cellobiosylcellobiose in the names snapshot). This convention already existed in v12base. VIS-13 section 1
   covers how the PathWhiz importer treats a compound with no pwc-id. Mentioned only so that a reader of the PWML does
   not take 20003 / 20004 / 20008 / 20010 / 20019 for PathBank matches.

## Dead ends

- My first id lookup used a `python -c` one-liner with stdin from /dev/null. It finished at once and left no process.
  I then switched to a script file (`pbnames.py`).
- `evidence.md` row 11 gives ChEBI 57865 as UMP's ChEBI. That is the 2- ion; the neutral UMP is 16695. Neither was ever
  written, so this does not affect any ruling.
- The worker lists 3 standardised CIDs for SID 7689; `cids_type=standardized` returns only 46173742. This does not
  affect any ruling.
- I did not trace which commit dropped MK's CID 13418 (VIS-13 removed the wrong row's ids, and VIS-15 removed SIDs as
  CIDs; either one would have done it). Both rules are right for this value.

## Evidence paths

- Worker evidence: `C:/t/vis-runs/scratch/sm-m/vis33/evidence.md`, `lookup.json`.
- My script: `C:/t/vis-runs/scratch/sm-m/vis33/pbnames.py` (PathBank names snapshot lookup, read-only).
- PWML: `C:/t/vis-pw12-work/cc_show/v12base/*.pwml`, `C:/t/vis-pw12-work/cc_show/d1203/*.pwml`.
- Replay output and payloads: `C:/t/vis-pw12-work/show/d1203/<slug>/`. Driver:
  `C:/t/vis-pw12-work/quick12.sh` and `C:/t/vis-pw8-work/scripts/show_replay.py`.
- Paper text (menaquinone):
  `C:/t/bt-corr/g3/legs/after-PMC12421875r2-strict/2026-11-17_1039/papers/PMC12421875/01_source_text.txt`.
- PubChem and ChEBI lookups: done live with curl. The URLs follow the templates in `evidence.md`; batch forms were
  `substance/sid/<13 ids>/xrefs/RegistryID,SourceName/JSON` and `compound/cid/<13 ids>/property/Title,MolecularFormula/JSON`.
