# Source and id count: oqkit-oq41-r4on

Read-only count over the finished outputs (payload, SBML, drawing). A2 pass: False. A3 pass: False (drawing False, SBML False).

| pathway | elements | unsourced | (if short quotes counted) | not in payload | no UniProt | no ChEBI | other no id | no-id flagged in drawing | no-id flagged in SBML | tier mix | not verified | not_stated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| artemisinin | 39 | 10 | 10 | 2 | 2 | 4 | 0 | unflagged 6 | unflagged 6 | t1 14, t2 9, t3 6, t6 10 | 0 | 0 |
| biotin | 29 | 4 | 3 | 0 | 2 | 1 | 0 | unflagged 3 | unflagged 3 | t1 20, t2 5, t6 4 | 0 | 0 |
| irinotecan | 36 | 7 | 5 | 1 | 0 | 3 | 0 | unflagged 3 | unflagged 3 | t1 21, t2 8, t6 7 | 0 | 0 |
| urea_cycle | 85 | 16 | 16 | 5 | 2 | 11 | 0 | unflagged 13 | unflagged 13 | t1 43, t2 23, t3 3, t6 16 | 0 | 0 |
| **total** | 189 | 37 | 34 | 8 | 6 | 19 | 0 | flagged 0, unflagged 25, not drawn 0 | flagged 0, unflagged 25, not in SBML 0 | t1 98, t2 45, t3 9, t6 37 | 0 | 0 |

Links (regulation) without a verified quote: 3 of 10 (beside A2, not counted in it).

Info: elements sourced only by an id the pipeline marks unverified: 5; molecules whose ChEBI/UniProt id is unverified: 6; Rhea records in the payload: 15, written in the SBML: 0; ChEBI/UniProt ids of species in the SBML: 67, written there: 66.

Tier 6 = nothing found (unsourced). Tier 1 = quote of the user's text, 2 = local PathBank data, 3 = online curated (UniProt API, Rhea), 4 = other paper, 5 = named rule.

## artemisinin

paper text: user's text 01_source_text.txt; PMID 40274872

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 23 | 20 | 3 | t1 5, t2 9, t3 6, t6 3 |
| reaction | 10 | 6 | 4 | t1 6, t6 4 |
| compartment | 6 | 3 | 3 | t1 3, t6 3 |

Unsourced (10):

- compartment `cell`: no database id, no verified quote
- compartment `cell line`: not in payload (seen in sbml:c_cell_line)
- compartment `unspecified location`: not in payload (seen in sbml:c_unspecified_location)
- reaction `AaDHAADH(P26L)-catalyzed conversion of AA to DHAA`: no database id, no verified quote
- reaction `AO oxidation to AA`: no database id, no verified quote
- reaction `FPP synthase reaction`: no database id, no verified quote
- reaction `ADH1 reaction`: no database id, no verified quote
- species `dimethylallyl pyrophosphate`: no database id, no verified quote
- species `AaDHAADH(P26L)`: no database id, no verified quote
- species `AaDHAADH`: no database id, no verified quote

No UniProt: AaDHAADH(P26L), AaDHAADH

No ChEBI: artemisinic acid, artemisinic aldehyde, dihydroartemisinic aldehyde, dimethylallyl pyrophosphate

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 6}; SBML {'unflagged': 6}. Reactions with a Rhea record: 2, Rhea id written in the SBML: 0.

## biotin

paper text: user's text 01_source_text.txt; PMID 41189393

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 18 | 18 | 0 | t1 13, t2 5 |
| reaction | 7 | 6 | 1 | t1 6, t6 1 |
| compartment | 4 | 1 | 3 | t1 1, t6 3 |

Unsourced (4):

- compartment `cytoplasm`: no database id, no verified quote
- compartment `cell membrane`: no database id, no verified quote (only a quote under 20 characters)
- compartment `cell`: no database id, no verified quote
- reaction `KAPA to DAPA (BioA)`: quote names only the enzyme (a verified quote that names no main input, output or cargo)

No UniProt: BioF, BioD

No ChEBI: 7-keto-8-aminopelargonic acid

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 3}; SBML {'unflagged': 3}. Reactions with a Rhea record: 2, Rhea id written in the SBML: 0.

## irinotecan

paper text: user's text 01_source_text.txt; PMID 42272844

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 17 | 17 | 0 | t1 9, t2 8 |
| reaction | 12 | 10 | 2 | t1 10, t6 2 |
| compartment | 7 | 2 | 5 | t1 2, t6 5 |

Unsourced (7):

- compartment `cell`: no database id, no verified quote
- compartment `liver`: no database id, no verified quote (only a quote under 20 characters)
- compartment `intestine`: no database id, no verified quote (only a quote under 20 characters)
- compartment `gut lumen`: no database id, no verified quote
- compartment `unspecified location`: not in payload (seen in sbml:c_unspecified_location)
- reaction `biliary excretion of SN-38`: no database id, no verified quote
- reaction `biliary excretion of SN-38G`: no database id, no verified quote

Links without a verified quote (3 of 8; beside A2): Sorafenib inhibits UGT1A1; Sorafenib inhibits CYP3A4; Sorafenib inhibits CYP3A5

No UniProt: none

No ChEBI: irinotecan (CPT-11), SN-38, M4

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 3}; SBML {'unflagged': 3}. Reactions with a Rhea record: 0, Rhea id written in the SBML: 0.

## urea_cycle

paper text: user's text 01_source_text.txt; PMID 42272250

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 52 | 51 | 1 | t1 27, t2 23, t3 1, t6 1 |
| reaction | 21 | 16 | 5 | t1 14, t3 2, t6 5 |
| compartment | 12 | 2 | 10 | t1 2, t6 10 |

Unsourced (16):

- compartment `hepatocyte`: no database id, no verified quote
- compartment `hepatic stellate cell`: no database id, no verified quote
- compartment `macrophage`: no database id, no verified quote
- compartment `cell`: no database id, no verified quote
- compartment `liver`: no database id, no verified quote
- compartment `cytosol (hepatic stellate cell)`: not in payload (seen in sbml:c_cytosol_hepatic_stellate_cell)
- compartment `cytosol (hepatocyte)`: not in payload (seen in sbml:c_cytosol_hepatocyte)
- compartment `cytosol (macrophage)`: not in payload (seen in sbml:c_cytosol_macrophage)
- compartment `mitochondrial matrix (hepatic stellate cell)`: not in payload (seen in sbml:c_mitochondrial_matrix_hepatic_stellate_ce)
- compartment `mitochondrial matrix (hepatocyte)`: not in payload (seen in sbml:c_mitochondrial_matrix_hepatocyte)
- reaction `eNOS reaction (hepatocyte cytosol)`: no database id, no verified quote
- reaction `CPS1 reaction`: quote names only the enzyme (a verified quote that names no main input, output or cargo)
- reaction `OTC reaction`: quote names only the enzyme (a verified quote that names no main input, output or cargo)
- reaction `ASS1 reaction`: quote names only the enzyme (a verified quote that names no main input, output or cargo)
- reaction `ASL reaction`: quote names only the enzyme (a verified quote that names no main input, output or cargo)
- species `Pi`: no database id, no verified quote

No UniProt: glutamine synthetase, soluble guanylate cyclase

No ChEBI: Hydrogen carbonate, glutamate, AMP, putrescine, spermidine, spermine, aspartate, Pi, CoA, ornithine, arginine

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 13}; SBML {'unflagged': 13}. Reactions with a Rhea record: 11, Rhea id written in the SBML: 0.

