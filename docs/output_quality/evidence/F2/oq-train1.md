# Source and id count: oq-train1

**INCOMPLETE: 3 pathway(s) could not be counted in full; A2 and A3 fail.**

- `biotin`: missing final_payload.json, served.sbml, svg; TypeError: unhashable type: 'list'
- `irinotecan`: missing final_payload.json, served.sbml, svg; TypeError: unhashable type: 'list'
- `urea_cycle`: missing final_payload.json, served.sbml, svg; TypeError: unhashable type: 'list'

Read-only count over the finished outputs (payload, SBML, drawing). A2 pass: False. A3 pass: False (drawing False, SBML False).

| pathway | elements | unsourced | (if short quotes counted) | not in payload | no UniProt | no ChEBI | other no id | no-id flagged in drawing | no-id flagged in SBML | tier mix | not verified | not_stated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| artemisinin | 41 | 10 | 10 | 2 | 2 | 4 | 0 | unflagged 6 | flagged 2, unflagged 4 | t1 16, t2 9, t3 6, t6 10 | 0 | 0 |
| **total** | 41 | 10 | 10 | 2 | 2 | 4 | 0 | flagged 0, unflagged 6, not drawn 0 | flagged 2, unflagged 4, not in SBML 0 | t1 16, t2 9, t3 6, t6 10 | 0 | 0 |

Info: elements sourced only by an id the pipeline marks unverified: 1; molecules whose ChEBI/UniProt id is unverified: 1; Rhea records in the payload: 2, written in the SBML: 2; ChEBI/UniProt ids of species in the SBML: 17, written there: 17.

Tier 6 = nothing found (unsourced). Tier 1 = quote of the user's text, 2 = local PathBank data, 3 = online curated (UniProt API, Rhea), 4 = other paper, 5 = named rule.

## artemisinin

paper text: user's text 01_source_text.txt; PMID 40274872

| kind | total | sourced | unsourced | by tier |
|---|---|---|---|---|
| species | 23 | 20 | 3 | t1 5, t2 9, t3 6, t6 3 |
| reaction | 12 | 7 | 5 | t1 7, t6 5 |
| compartment | 6 | 4 | 2 | t1 4, t6 2 |

Unsourced (10):

- compartment `cell line`: not in payload (seen in sbml:c_cell_line)
- compartment `unspecified location`: not in payload (seen in sbml:c_unspecified_location)
- reaction `AaDHAADH(P26L)-catalyzed conversion of AA to DHAA`: no database id, no verified quote
- reaction `AaDHAADH-catalyzed conversion of DHAA to AA`: no database id, no verified quote
- reaction `ADH1 reaction`: no database id, no verified quote
- reaction `AO oxidation to AA`: no database id, no verified quote
- reaction `FPP synthase reaction`: no database id, no verified quote
- species `dimethylallyl pyrophosphate`: no database id, no verified quote
- species `AaDHAADH(P26L)`: no database id, no verified quote
- species `AaDHAADH`: no database id, no verified quote

No UniProt: AaDHAADH(P26L), AaDHAADH

No ChEBI: artemisinic acid, artemisinic aldehyde, dihydroartemisinic aldehyde, dimethylallyl pyrophosphate

Other no-id (undeclared / nucleic acid): none

No-id items flagged: drawing {'unflagged': 6}; SBML {'unflagged': 4, 'flagged': 2}. Reactions with a Rhea record: 2, Rhea id written in the SBML: 2.

