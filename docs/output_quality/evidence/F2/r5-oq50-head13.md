# Source and id count: oq50-head13

Read-only count over the finished outputs (payload, SBML, drawing). A2 pass: False. A3 pass: False (drawing False, SBML False).

| pathway | elements | unsourced | (if short quotes counted) | not in payload | no UniProt | no ChEBI | other no id | no-id flagged in drawing | no-id flagged in SBML | tier mix | not verified | not_stated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| artemisinin | 38 | 10 | 10 | 1 | 2 | 4 | 0 | unflagged 6 | unflagged 6 | t1 12, t2 9, t3 6, t6 11 | 0 | 1 |
| biotin | 34 | 5 | 5 | 0 | 2 | 1 | 0 | unflagged 3 | unflagged 3 | t1 23, t2 5, t6 6 | 0 | 1 |
| irinotecan | 35 | 4 | 3 | 0 | 0 | 1 | 0 | unflagged 1 | unflagged 1 | t1 28, t2 2, t6 5 | 0 | 1 |
| irinotecan_live | 25 | 1 | 1 | 0 | 0 | 0 | 0 | - | - | t1 21, t2 2, t6 2 | 0 | 1 |
| urea_cycle | 86 | 8 | 8 | 4 | 2 | 11 | 0 | unflagged 13 | unflagged 13 | t1 56, t2 17, t3 5, t6 8 | 0 | 0 |
| **total** | 218 | 28 | 27 | 5 | 6 | 17 | 0 | flagged 0, unflagged 23, not drawn 0 | flagged 0, unflagged 23, not in SBML 0 | t1 140, t2 35, t3 11, t6 32 | 0 | 4 |

Links (regulation) without a verified quote: 6 of 20 (beside A2, not counted in it).

Info: elements sourced only by an id the pipeline marks unverified: 5; molecules whose ChEBI/UniProt id is unverified: 9; Rhea records in the payload: 18, written in the SBML: 0; ChEBI/UniProt ids of species in the SBML: 102, written there: 102.

Tier 6 = nothing found (unsourced). Tier 1 = quote of the user's text, 2 = local PathBank data, 3 = online curated (UniProt API, Rhea), 4 = other paper, 5 = named rule.

## artemisinin

paper text: user's text 01_source_text.txt; PMID 40274872

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 23 | 20 | 3 | t1 5, t2 9, t3 6, t6 3 |
| reaction | 12 | 7 | 5 | t1 7, t6 5 |
| compartment | 3 | 0 | 2 | t6 3 |

Unsourced (10):

- compartment `cell`: no database id, no verified quote
- compartment `cell line`: not in payload (seen in sbml:c_cell_line)
- reaction `AaDHAADH(P26L)-catalyzed conversion of AA to DHAA`: no database id, no verified quote
- reaction `AaDHAADH-catalyzed conversion of DHAA to AA`: no database id, no verified quote
- reaction `ADH1 reaction`: no database id, no verified quote
- reaction `AO oxidation to AA`: no database id, no verified quote
- reaction `FPP synthase reaction`: no database id, no verified quote
- species `dimethylallyl pyrophosphate`: no database id, no verified quote
- species `AaDHAADH(P26L)`: no database id, no verified quote
- species `AaDHAADH`: no database id, no verified quote

Quote gate (F1): dropped 0, not checked 0; unsourced by the gate 0. Not verified (0), not_stated: visible open gap (1), steps whose place is not stated: 10.

- not_stated compartment `location not stated`: not_stated: visible open gap

No UniProt: AaDHAADH(P26L), AaDHAADH

No ChEBI: artemisinic acid, artemisinic aldehyde, dihydroartemisinic aldehyde, dimethylallyl pyrophosphate

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 6}; SBML {'unflagged': 6}. Reactions with a Rhea record: 2, Rhea id written in the SBML: 0.

## biotin

paper text: user's text 01_source_text.txt; PMID 41189393

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 18 | 18 | 0 | t1 13, t2 5 |
| reaction | 13 | 9 | 4 | t1 9, t6 4 |
| compartment | 3 | 1 | 1 | t1 1, t6 2 |

Unsourced (5):

- compartment `cytoplasm`: no database id, no verified quote
- reaction `KAPA to DAPA (BioA)`: no database id, no verified quote
- reaction `BioD reaction`: no database id, no verified quote
- reaction `BioB reaction`: no database id, no verified quote
- reaction `BioY-mediated biotin transport`: no database id, no verified quote

Quote gate (F1): dropped 0, not checked 0; unsourced by the gate 0. Not verified (0), not_stated: visible open gap (1), steps whose place is not stated: 1.

- not_stated compartment `location not stated`: not_stated: visible open gap

No UniProt: BioF, BioD

No ChEBI: 7-keto-8-aminopelargonic acid

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 3}; SBML {'unflagged': 3}. Reactions with a Rhea record: 2, Rhea id written in the SBML: 0.

## irinotecan

paper text: user's text 01_source_text.txt; PMID 42272844

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 17 | 17 | 0 | t1 15, t2 2 |
| reaction | 14 | 12 | 2 | t1 12, t6 2 |
| compartment | 4 | 1 | 2 | t1 1, t6 3 |

Unsourced (4):

- compartment `liver`: no database id, no verified quote (only a quote under 20 characters)
- compartment `gut lumen`: no database id, no verified quote
- reaction `biliary excretion of SN-38`: no database id, no verified quote
- reaction `biliary excretion of SN-38G`: no database id, no verified quote

Links without a verified quote (3 of 8; beside A2): Sorafenib inhibits UGT1A1; Sorafenib inhibits CYP3A4; Sorafenib inhibits CYP3A5

Quote gate (F1): dropped 0, not checked 0; unsourced by the gate 0. Not verified (0), not_stated: visible open gap (1), steps whose place is not stated: 4.

- not_stated compartment `location not stated`: not_stated: visible open gap

No UniProt: none

No ChEBI: M4

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 1}; SBML {'unflagged': 1}. Reactions with a Rhea record: 0, Rhea id written in the SBML: 0.

## irinotecan_live

paper text: user's text 01_source_text.txt; PMID 42272844

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 16 | 16 | 0 | t1 14, t2 2 |
| reaction | 6 | 5 | 1 | t1 5, t6 1 |
| compartment | 3 | 2 | 0 | t1 2, t6 1 |

Unsourced (1):

- reaction `UGT1A1-mediated glucuronidation of SN-38 to SN-38G`: no database id, no verified quote

Links without a verified quote (3 of 10; beside A2): Sorafenib inhibits UGT1A1; Sorafenib inhibits CYP3A4; Sorafenib inhibits CYP3A5

Quote gate (F1): dropped 0, not checked 0; unsourced by the gate 0. Not verified (0), not_stated: visible open gap (1), steps whose place is not stated: 3.

- not_stated compartment `location not stated`: not_stated: visible open gap

No UniProt: none

No ChEBI: none

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing -; SBML -. Reactions with a Rhea record: 0, Rhea id written in the SBML: 0.

## urea_cycle

paper text: user's text 01_source_text.txt; PMID 42272250

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 51 | 50 | 1 | t1 32, t2 17, t3 1, t6 1 |
| reaction | 27 | 26 | 1 | t1 22, t3 4, t6 1 |
| compartment | 8 | 2 | 6 | t1 2, t6 6 |

Unsourced (8):

- compartment `macrophage`: no database id, no verified quote
- compartment `cell`: no database id, no verified quote
- compartment `cytosol (hepatic stellate cell)`: not in payload (seen in sbml:c_cytosol_hepatic_stellate_cell)
- compartment `cytosol (hepatocyte)`: not in payload (seen in sbml:c_cytosol_hepatocyte)
- compartment `cytosol (macrophage)`: not in payload (seen in sbml:c_cytosol_macrophage)
- compartment `mitochondrial matrix (hepatocyte)`: not in payload (seen in sbml:c_mitochondrial_matrix_hepatocyte)
- reaction `eNOS reaction (hepatocyte cytosol)`: no database id, no verified quote
- species `Pi`: no database id, no verified quote

No UniProt: glutamine synthetase, soluble guanylate cyclase

No ChEBI: Hydrogen carbonate, glutamate, AMP, putrescine, spermidine, spermine, aspartate, Pi, CoA, ornithine, arginine

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 13}; SBML {'unflagged': 13}. Reactions with a Rhea record: 14, Rhea id written in the SBML: 0.

