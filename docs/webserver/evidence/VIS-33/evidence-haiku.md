# VIS-33 evidence: 18 changed compound id rows (replay 74754359 vs VIS-12 base)

Lookups: `lookup.py` (raw responses in `lookup.json`, one key per URL), `parse.py` / `probe2.py` (summaries).
URL templates (full URLs are in lookup.json under each key):
- PC-C = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/N/property/Title,MolecularFormula,InChIKey/JSON` (key `cid_N`)
- PC-S = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/substance/sid/N/JSON` (key `sid_N`)
- PC-name = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/<name>/cids/JSON` (key `name_<name>`)
- ChEBI = `https://www.ebi.ac.uk/chebi/backend/api/public/compound/CHEBI:<id>/` (key `chebi_<id>`)

Note: the ChEBI backend payload in use carries no PubChem cross-reference (no source named PubChem in
`database_accessions`), so "correct CID" below comes from PubChem name search, and from the KEGG SID's own
standardised CID where the SID record gives one. Name search can return several CIDs; the first is listed.

## 1. Compound rows

Column "N" = the dropped number. Every N resolved as a PubChem CID (PC-C returns a record) AND as a KEGG SID (PC-S).
In the old files N was written as `pubchem-cid`; the SID record shows N is a KEGG substance, and the CID record for
the same number is a different compound.

| # | pathway | compound | old -> new (pathbank, kegg, chebi, hmdb, cid) | N as CID (PC-C) | N as SID (PC-S, KEGG id, standardised CID) | correct CID (source) | N = correct CID? | URLs |
|---|---|---|---|---|---|---|---|---|
| 1 | chlorophyll | chlorophyll b | CID 7689 dropped (C05307, CHEBI 27888) | CID 7689 = "Octadecanamide, N-(4-hydroxyphenyl)-" C24H41NO2 (unrelated) | SID 7689, KEGG C05307 (chlorophyll b), std CIDs 46173742, 5462224, 135398713 | 11593175 "Chlorophyll B" (name search `chlorophyll b`) | no; N is a SID | PC-C 7689, PC-S 7689, PC-name chlorophyll b, ChEBI 27888 |
| 2 | chlorophyll | phytyl pyrophosphate | CID 7791 dropped (C05427, 75837) | CID 7791 = "Bis(2-ethylhexyl)amine" C16H35N (unrelated) | SID 7791, KEGG C05427, std CID 14556929 | 71728454 "Phytyl diphosphate(3-)" (name search); ChEBI 75837 "phytyl diphosphate" | no; N is a SID | PC-C 7791, PC-S 7791, PC-name phytyl pyrophosphate, ChEBI 75837 |
| 3 | chlorophyll | protoporphyrin IX | CID 5261 dropped (C02191, 15430) | CID 5261 = phosphocholine-type cation C41H84N2O6P+ (unrelated) | SID 5261, KEGG C02191, std CID 4971 | 4971 "protoporphyrin IX" (name search and SID std CID agree); ChEBI 15430 "protoporphyrin" | no; N is a SID | PC-C 5261, PC-S 5261, PC-name protoporphyrin IX, ChEBI 15430 |
| 4 | coenzyme-a | aspartate | CID 47205730 dropped (C16433, 22660) | CID 47205730 exists, no title returned (formula C10H17N3O3) | SID 47205730, KEGG C16433, std CID 424 | 5960 "L-Aspartic Acid" (name search `L-aspartate`); ChEBI 22660 "aspartic acid" | no; N is a SID | PC-C 47205730, PC-S 47205730, PC-name L-aspartate, ChEBI 22660 |
| 5 | coenzyme-a | pantoate | CID 3805 dropped (C00522, 14737) | CID 3805 = macrolide C45H73NO16 (unrelated) | SID 3805, KEGG C00522, std CID 439251 | 439251 "Pantoic Acid" (SID std CID; name search `pantoate` also returns it as 2nd hit); ChEBI 14737 "pantoic acid" | no; N is a SID | PC-C 3805, PC-S 3805, PC-name pantoate, ChEBI 14737 |
| 6 | enterobactin + menaquinone | isochorismate | CID 4141 dropped (C00885, 29780) | CID 4141 = 5-Methylfurtrethonium C9H16NO+ (unrelated) | SID 4141, KEGG C00885, std CID 189062 | 5460580 "Isochorismate" (name search `isochorismate`); ChEBI 29780 "isochorismate(2?)" | no; N is a SID | PC-C 4141, PC-S 4141, PC-name isochorismate, ChEBI 29780 |
| 7 | furochromone | noreugenin | (21430, C20462, 67375) -> (20008, same) | n/a (CID not dropped) | n/a | 5375252 "Noreugenin" (name search); CHEBI 67375 and KEGG C20462 kept in both | n/a (PathBank id row, see section 2) | PC-name noreugenin, ChEBI 67375 |
| 8 | lipid-a | 2,3-diacylglucosamine | CID 7385 dropped (C04824, 16942) | CID 7385 = 3-amino-4-hydroxybenzenesulfonic acid C6H7NO4S (unrelated) | SID 7385, KEGG C04824, std CID 123907 | not established: no name search run for this compound; ChEBI 16942 is "lipid X" | no; N is a SID | PC-C 7385, PC-S 7385, ChEBI 16942 |
| 9 | lipid-a | Kdo-lipid A | CID 384585059 dropped (C21998) | CID 384585059 returns CID only, no title or formula | SID 384585059, KEGG C21998, std CID 138404143 | 11355423 "KDO2-Lipid A" (name search `Kdo2-lipid A`); not checked against KEGG C21998 | no; N is a SID | PC-C 384585059, PC-S 384585059, PC-name Kdo2-lipid A |
| 10 | lipid-a | Kdo-lipid IVA | CID 8296 dropped (C06024, 27439) | CID 8296 = bis(2-chloroethyl) vinylphosphonate C6H11Cl2O3P (unrelated) | SID 8296, KEGG C06024, std CID 25203768 | not established: no name search run; ChEBI 27439 "(KDO)-lipid IVA" | no; N is a SID | PC-C 8296, PC-S 8296, ChEBI 27439 |
| 11 | lipid-a | UMP | (41234, -, 17277, -, 440448) -> (20019, -, -, -, -) | n/a (CID 440448 dropped with the row; PathBank 41234 is the old id) | n/a | 6030 "Uridine Monophosphate" (name search `UMP`); ChEBI 57865 "uridine 5'-monophosphate(2?)" is the ChEBI for UMP per the name, the old ChEBI 17277 is not checked here | n/a (see section 2) | PC-name UMP, ChEBI 57865 |
| 12 | lipid-a | myristoyl-ACP | CID 8056 dropped (C05761, 50651) | CID 8056 = 1,4-dibromobutane C4H8Br2 (unrelated) | SID 8056, KEGG C05761, no standardised CID returned | none: ChEBI 50651 is "myristoyl-[acyl-carrier protein]" (a protein-bound acyl group); no small-molecule CID expected | no; N is a SID | PC-C 8056, PC-S 8056, ChEBI 50651 |
| 13 | menaquinone | DHNA (1,4-dihydroxy-2-naphthoic acid) | CID 6435 dropped (C03657, 11173) | CID 6435 = Alloxantin C8H6N4O8 (unrelated) | SID 6435, KEGG C03657, std CID 671 | 671 "1,4-Dihydroxy-2-naphthoic acid" (name search; SID std CID agrees); ChEBI 11173 "1,4-dihydroxy-2-naphthoate" | no; N is a SID | PC-C 6435, PC-S 6435, PC-name 1,4-dihydroxy-2-naphthoic acid, ChEBI 11173 |
| 14 | menaquinone | SEPHCHC | CID 51090848 dropped (C16519, 50271) | CID 51090848 = (4-ethoxypiperidin-1-yl)-(7-nitro-1H-indol-2-yl)methanone C16H19N3O4 (unrelated) | SID 51090848, KEGG C16519, std CID 24883454 | not established: no name search run; ChEBI 50271 is the SEPHCHC structure name | no; N is a SID | PC-C 51090848, PC-S 51090848, ChEBI 50271 |
| 15 | menaquinone | DMK | (41675, -, -, -, -) -> (20003, -, -, -, -) | n/a | n/a | not searched: PathBank-id row, see section 2 | n/a | PWML only |
| 16 | menaquinone | MK | (15980, C11239, 6619, -, 13418) -> (20004, same, CID dropped) | CID 13418 is the old pubchem-cid in the PWML; not checked as a standalone record | n/a | ChEBI 6619 and KEGG C11239 kept in both; no PubChem CID for MK established | n/a | ChEBI 6619 (not checked) |
| 17 | menaquinone | menaquinone | CID 4086 dropped (C00828, 16374) | CID 4086 = Metaproterenol C11H17NO3 (unrelated) | SID 4086, KEGG C00828, std CID 5280374 | 14009404 "Menaquinone" (name search `menaquinone`, first of several); ChEBI 16374 "menaquinone" | no; N is a SID | PC-C 4086, PC-S 4086, PC-name menaquinone, ChEBI 16374 |
| 18 | menaquinone | isochorismate (2nd listing) | same as row 6 (the ids.py output lists it under menaquinone too, with the same values) | same as row 6 | same as row 6 | same as row 6 | same as row 6 | same as row 6 |

Row count: 18 table rows, matching the 18 changed rows in the brief (row 18 is the second listing of row 6, shown
for completeness; the ids.py output reports 19 changed tuples in total across the six pathways, 18 unique).

Pattern in the 13 dropped numbers: all 13 are valid PubChem CIDs for unrelated compounds (rows 1-6, 8-10, 12-14, 17)
except CID 384585059 (row 9, no properties returned) and CID 47205730 (row 4, no title). All 12 numbers that have
a SID record carry a KEGG id; row 12 (SID 8056) has no standardised CID.

## 2. PathBank-id section (5 changed compound records)

Sources read:
- New ids: `C:/t/vis-pw12-work/cc_show/d1203/<slug>.pwml` (lines given). Old ids: `C:/t/vis-pw12-work/cc_show/v12base/<slug>.pwml`.
- `C:/t/vis-pw12-work/show/d1203/<slug>/final_payload.json` and `show/v12base/<slug>/final_payload.json`.

Finding: the `show/d1203` final_payload.json files still carry the OLD ids (58034, 21430, 41234, 41675, 15980) for these
compounds, with the same record in `show/v12base`. For chlorophyll and furochromone the two payload files differ in
bytes (sha256 prefix c6011bed vs ad5a898f; 4ff4a6c3 vs aa52339e) but the Mg2 / noreugenin records are identical, so
`show/d1203` does not reflect the replay's PWML. The PWML (cc_show) is the evidence used below.

| compound | old PathBank id (cc_show/v12base .pwml) | new id (cc_show/d1203 .pwml) | external ids old -> new (PWML) | payload record in show/d1203 (still old id) |
|---|---|---|---|---|
| Mg2 | `<id type="integer">58034</id>` (chlorophyll.pwml line 803) | `20010` (line 803) | all nil (hmdb, cas, kegg, pubchem, chebi, biocyc, chemspider, drugbank) -> all nil | `db_id 58034`, `chosen_rule legacy_pathwhiz_id_unverified`, `_mm_resolution exact_normalized_name matched`, class ion |
| noreugenin | 21430 (furochromone.pwml line 104) | 20008 | kegg C20462, chebi 67375, pubchem nil -> same | `db_id 21430`, `_mm_resolution high_confidence_fuzzy ambiguous` |
| UMP | 41234 (lipid-a.pwml line 501) | 20019 | pubchem 440448, chebi 17277 -> all nil | `db_id 41234`, `_mm_resolution pathbank_compound_id matched` |
| DMK | 41675 (menaquinone.pwml line 344) | 20003 (line 344) | all nil -> all nil | `db_id 41675`, `_mm_resolution high_confidence_fuzzy ambiguous` |
| MK | 15980 (menaquinone.pwml line 373) | 20004 (line 373) | cas 115104-28-4, kegg C11239, chebi 6619, pubchem 13418 -> pubchem nil, rest same | `db_id 15980`, `_mm_resolution exact_normalized_name ambiguous_exact_name` |

What the 2000x ids are: in the PWML they are plain integer ids with no external id fields (for Mg2, UMP, DMK) or only the
KEGG/ChEBI ids the old row already had (noreugenin, MK). The payload texts do not carry a "newly minted" field for them;
the only related field seen is the `_mm_resolution` status above. Not confirmed further (no PathBank DB access, per brief).

Open: the brief expected payload-level evidence for the new ids; the replay's payload (not the `show/d1203` copy) would
be needed to say how 2000x was assigned. Not found in the files read.

## 3. Git section (VIS-12 base 582a27dc .. replay 74754359; 139 commits in range)

Commits that touch PubChem CIDs, SIDs or compound matching (subject lines from `git log --oneline 582a27dc..74754359`):

- `dbf183fa` VIS-13: "do not write short-name-only PathBank compound ids; KEGG PubChem link is a SID"
- `1603aa21` VIS-13: "back out the KEGG PubChem SID change (pending a PO ruling)" (the SID change was backed out)
- `d65ba269` VIS-15: "a KEGG PubChem Substance id (SID) is never written as a PubChem CID"; merge `1c888bde`
  "Merge vis/kegg-sid (b049afe1) into webserver/refactor: never write a KEGG PubChem substance id as a compound id (VIS-15)"
  VIS-15 result doc, quoted: "All 70 KEGG SIDs written as CIDs in the corpus + showcases are gone (VIS-13 audit cause 3)."
  and "No SID -> CID derivation is possible offline ... So no CID is written for these compounds (fixed = 0, absent = 70)."
  Mechanism quoted: "So a SID is never promoted to `pubchem_cid`".
- `5a8bcb94` VIS-16: "refuse a short-name-only PathBank match whose short name names another compound, curated row or not";
  merge `907a1dbe` "refuse 45 reviewed PathBank rows matched only on another compound's short name (VIS-16)"
- `99f0705c` VIS-17: "SBML exporters refuse the compound ids the PWML writer refuses (wrong short-name PathBank row, KEGG PubChem SID)";
  merge `2061c993`
- `80106dce` VIS-18: "accurate fallback for ambiguous compound mappings (confirm the candidate before writing its id)";
  merge `ef0c8c65` "confirm a fallback candidate before writing its id (VIS-18)".
  VIS-18 result doc, quoted: "Nothing confirms -> no id: the record is written like a VIS-13 short-name refusal".
  PO ruling quoted: "we need to use that fall back consistently, we should have an accurate fall back" (2026-11-30).
  Short names quoted: "A short name PathBank generated (`Clove 3`, `MK`) never confirms."
- `0c59da37` VIS-19: "match an abbreviated compound on the full name the paper gives it"; merge `f9ca2f90`
  "match abbreviations the paper defines on their full name through the VIS-18 confirmation step (VIS-19)".
  VIS-19 result doc, quoted: "`refused` | F confirms neither the mapped id nor any row | no id ... the refused row's ids come off the row".
  PO ruling quoted: "identity is decided by database ids; match on the full name the text means ("glucose" for Glu), the label may stay short."
- `7b3eb92b` / `560df1bb` VIS-22: "read every id in a multi-id PathBank cell"; merge `c8e21001`. Not a CID-to-SID change;
  listed because it changes which PathBank row an id is read from. Not checked against the 18 rows.
- `0b1be0ba` VIS-23 (failed downloads not cached): not a compound-id change; listed for completeness only.

Kind of change, by the brief's three categories:
1. SID-not-CID drop: rows 1-6, 8-10, 12-14, 17 (VIS-15, plus VIS-13 audit cause 3 in the VIS-15 text).
2. Abbreviation names no longer matched / short names no longer confirm: DMK and MK (short names; VIS-16, VIS-18), Mg2, UMP,
   noreugenin (PathBank-id changes; these go through the VIS-18 fallback and VIS-19 full-name path). The PWML does not say
   which rule caused each 2000x id. Attribution to a specific commit is therefore not shown.
3. Anything else: VIS-22 multi-id cell reading (listed above, unchecked against these rows).

No verdicts given, per brief.

## 4. Could not look up

- ChEBI PubChem cross-reference: not in the ChEBI backend payload; used name search instead.
- Correct CID for rows 8, 10, 14 (2,3-diacylglucosamine, Kdo-lipid IVA, SEPHCHC): no name search run in this pass.
- Row 9 CID 384585059 and row 4 CID 47205730: PubChem returns a CID with no title/formula, so the compound identity is not established.
- Row 16 MK CID 13418: not checked as a standalone PubChem record.
- 2000x PathBank ids: no "newly minted" marker found in the files read; `show/d1203` payloads are stale (old ids).
