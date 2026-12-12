# Source and id count: r4-four

Read-only count over the finished outputs (payload, SBML, drawing). A2 pass: False. A3 pass: False (drawing False, SBML False).

| pathway | elements | unsourced | (if short quotes counted) | not in payload | no UniProt | no ChEBI | other no id | no-id flagged in drawing | no-id flagged in SBML | tier mix | not verified | not_stated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| irinotecan | 35 | 4 | 3 | 0 | 0 | 1 | 0 | unflagged 1 | unflagged 1 | t1 25, t2 5, t6 5 | 0 | 1 |
| irinotecan_live | 25 | 1 | 1 | 0 | 0 | 0 | 0 | - | - | t1 18, t2 5, t6 2 | 0 | 1 |
| lipid-a | 91 | 13 | 11 | 0 | 2 | 19 | 1 | not_drawn 1, unflagged 21 | unflagged 22 | t1 62, t2 15, t3 1, t6 13 | 0 | 0 |
| urea_cycle | 86 | 8 | 8 | 4 | 2 | 11 | 0 | unflagged 13 | unflagged 13 | t1 56, t2 17, t3 5, t6 8 | 0 | 0 |
| **total** | 237 | 26 | 23 | 4 | 4 | 31 | 1 | flagged 0, unflagged 35, not drawn 1 | flagged 0, unflagged 36, not in SBML 0 | t1 161, t2 42, t3 6, t6 28 | 0 | 2 |

Info: elements sourced only by an id the pipeline marks unverified: 7; molecules whose ChEBI/UniProt id is unverified: 8; Rhea records in the payload: 14, written in the SBML: 0; ChEBI/UniProt ids of species in the SBML: 94, written there: 94.

Tier 6 = nothing found (unsourced). Tier 1 = quote of the user's text, 2 = local PathBank data, 3 = online curated (UniProt API, Rhea), 4 = other paper, 5 = named rule.

## irinotecan

paper text: user's text 01_source_text.txt; PMID 42272844

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 17 | 17 | 0 | t1 12, t2 5 |
| reaction | 14 | 12 | 2 | t1 12, t6 2 |
| compartment | 4 | 1 | 2 | t1 1, t6 3 |

Unsourced (4):

- compartment `liver`: no database id, no verified quote (only a quote under 20 characters)
- compartment `gut lumen`: no database id, no verified quote
- reaction `biliary excretion of SN-38`: no database id, no verified quote
- reaction `biliary excretion of SN-38G`: no database id, no verified quote

Quote gate (F1): dropped 0, not checked 0; unsourced by the gate 0. Not verified (0), not_stated: visible open gap (1), steps whose place is not stated: 4.

- not_stated compartment `location not stated`: not_stated: visible open gap

No UniProt: none

No ChEBI: M4

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 1}; SBML {'unflagged': 1}. Reactions with a Rhea record: 0, Rhea id written in the SBML: 0.

## irinotecan_live

paper text: user's text (payload source_text_index, tokens only); PMID 42272844

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 16 | 16 | 0 | t1 11, t2 5 |
| reaction | 6 | 5 | 1 | t1 5, t6 1 |
| compartment | 3 | 2 | 0 | t1 2, t6 1 |

Unsourced (1):

- reaction `UGT1A1-mediated glucuronidation of SN-38 to SN-38G`: no database id, no verified quote

Quote gate (F1): dropped 0, not checked 0; unsourced by the gate 0. Not verified (0), not_stated: visible open gap (1), steps whose place is not stated: 3.

- not_stated compartment `location not stated`: not_stated: visible open gap

No UniProt: none

No ChEBI: none

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing -; SBML -. Reactions with a Rhea record: 0, Rhea id written in the SBML: 0.

## lipid-a

paper text: user's text (payload source_text_index, tokens only); PMID 40752575

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 47 | 40 | 7 | t1 24, t2 15, t3 1, t6 7 |
| reaction | 37 | 33 | 4 | t1 33, t6 4 |
| compartment | 7 | 5 | 2 | t1 5, t6 2 |

Unsourced (13):

- compartment `inner membrane`: no database id, no verified quote (only a quote under 20 characters)
- compartment `outer membrane`: no database id, no verified quote (only a quote under 20 characters)
- reaction `LpxK reaction`: no database id, no verified quote
- reaction `WaaA reaction`: no database id, no verified quote
- reaction `LpxK reaction`: no database id, no verified quote
- reaction `WaaA reaction`: no database id, no verified quote
- species `UDP-N2,O3-bis[(R)-3-hydroxymyristoyl]-α-D-glucosamine`: no database id, no verified quote
- species `Kdo-lipid A (LpxL product)`: no database id, no verified quote
- species `lipid IVA 4'-phosphate`: no database id, no verified quote
- species `Kdo-lipid A with laurate`: no database id, no verified quote
- species `phosphorylated lipid A`: no database id, no verified quote
- species `UDP-3-O-(R-3-hydroxydecanoyl)-glucosamine`: no database id, no verified quote
- species `GcvB`: no database id, no verified quote

No UniProt: LpxL, LpxM

No ChEBI: R-3-hydroxymyristoyl-ACP, UMP, core-lipid A, UDP-3-O-(R-3-hydroxymyristoyl)-glucosamine, UDP-2,3-diacylglucosamine, tetra-acylated disaccharide, lauroyl-ACP, tetra-acylated disaccharide intermediate, UDP-N2,O3-bis[(R)-3-hydroxymyristoyl]-α-D-glucosamine, UDP-3-0-[(R)-3-hydroxymyristoyl]-α-D-glucosamine, Kdo-lipid A (LpxL product), lipid IVA 4'-phosphate, Kdo-lipid A with laurate, Kdo-lipid A, phosphorylated lipid A, lauroyl-lipid A, (p)ppGpp, UDP-3-O-(R-3-hydroxymyristoyl)-N-acetylglucosamine, UDP-3-O-(R-3-hydroxydecanoyl)-glucosamine

Other no-id (undeclared / nucleic acid): GcvB

No-id items flagged: drawing {'unflagged': 21, 'not_drawn': 1}; SBML {'unflagged': 22}. Reactions with a Rhea record: 0, Rhea id written in the SBML: 0.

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

