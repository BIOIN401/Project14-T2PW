# Job 74 result: amounts and bracketed short forms inside names

Commits on `slim/fetch-j74`: `b65135dd` (code and test), `527fddaf` (ERRORS A55). Not pushed.
Lines: `t2pw_slim/` +16 -2, `tests/` +13 -1. `tests/unit` 371 passed, 0 survivors. No file over 400 lines.

## A. Built
- Source: only the search loop. All 51 amount-named compounds are a whole term of an equation a KEGG or Rhea tool showed
  in that run. No paper extraction reply holds one (`m2.py`, `m4.py`).
- Fix: `llm/agent_ground.split_amounts`, called once in `agent._take` before grounding and merge. Name "N X" becomes X with
  coef N only when "N X" is a whole term of a shown line. The model's own coef stays. No word list.
- Limit: a name the model respells ("2 H+" against a shown "2 H(+)") is not split. None seen.
- "n" and "(n+1)": not touched. "n H2O" stays a name, as the KEGG tool's `^\d+\s+` strip also leaves it. None seen as a
  compound here; "n-7 Unsaturated acyl-[ACP]" is a real name and stays.

## Replay (`replay.py`, 82 tuning rows, hold rows never read; lines rebuilt from the cache, 411 tool calls, same ids)
The 18 Reactome calls missed the cache; no amount name depends on them. 75 uses split (41 solid), 14 rows change.

| set | solid found/extra | dashed found/extra |
|---|---|---|
| pb36 | 443/324 -> 443/324 | 155/498 -> 155/498 |
| set32 | 211/234 -> 211/234 | 59/426 -> 59/426 |
| dev24 | 110/260 -> 110/259 | 29/350 -> 29/350 |

Steps: made solid 0, demoted 0, added 0, joined as copies 4. Each joined step cites the same database id as the step it
joins, with the same main compounds (`mj.py`), so no reaction is lost: pb36/15 r5 into r21 (KEGG R01454), gibberellin r15
into r4 (R06292) and r16 into r7 (R06295), dev24/110 r22 into r32 (RHEA:48964).

Not replayed: the lookups after the loop (KEGG connect, split, promote, Rhea). The new ids can change them in a live run.

## Compounds that changed (read by hand, all are amounts)
- Joined the compound the run already had: H+, H(+), H2O, ATP, AMP, diphosphate, orthophosphate, L-serine ("serine"),
  2,3-dihydroxybenzoate, NADPH, adrenal ferredoxin (reduced, oxidized), [thyroglobulin]-3,5-diiodo-L-tyrosine,
  thiosulfate, sulfate, ferri- and ferrocytochrome c.
- New ids: trans,trans-farnesyl diphosphate 17407/C00448; NADP+ 18009; NADPH 16474; electron 10545; ferri/ferrocytochrome c
  15991, 16928; ferredoxin 17908, 17513; hydrogensulfite 17137 (also joins the row's other HSO3- id); H+, H2O, H(+).
- Still no id: Fe(II)- and Fe(III)-[cytochrome], and their name is now right.

## SBML (`msb.py`): libsbml errors 0 before and after
| row | species | stoichiometry 2+ before -> after |
|---|---|---|
| set32 omega3 | 48 -> 48 (no amount names left) | 0 -> 16 |
| dev24/110 | 75 -> 74 | 1 -> 6 |
| pb36/30 | 53 -> 48 | 5 -> 10 |

## B. Measured, not built (`mb.py`, `mbs.py`)
18 names ending in a bracket with no id. Without the bracket ChEBI resolves correctly:
- bracket with no chain text, 3: "Acetaminophen (TN TYLENOL)", "Paracetamol (acetaminophen, PCM)", "pretyrosine (arogenate)".
- bracket with chain text, 2: "oleic acid (OA, 18:1 n-9)", "trans-vaccenic acid (VA, trans-11 18:1)".
Unsafe: "eicosatetraenoic acid (ETA, 20:4 n-3)" and "(ETE, 20:3 n-3)" both go to the same generic entry, and the same-id
merge would then join two molecules; EDA and 24:6 n-3 lose the n position. MIT is ambiguous; PCM-*, heparosan, CLA: no hit.
A safe rule (no chain or isomer text in the bracket) gets 3, under the brief's 5. Giving all 5 their ids changes no score.

## C. Report only (`mc.py`; KEGG entries from the cache only, 2577 compound entries)
| solid uses with one id | uses | compounds |
|---|---|---|
| ChEBI only, a conjugate or tautomer record has one KEGG id | 153 | 63 |
| ChEBI only, those records give several | 2 | 1 |
| ChEBI only, its own record has it (added after the compound lookup) | 19 | 4 |
| ChEBI only, no source read | 154 | 92 |
| KEGG only, a cached KEGG entry names a ChEBI id | 70 | 25 |
| KEGG only, no cached entry with a link | 119 | 28 |

Depends on the KEGG id: KEGG connect and split, promote, quote confirm and the solid gates' main compounds. Merging copies
goes by ChEBI id and family, so mostly the 70 "KEGG only" uses matter there.
One proposal (not built): when a ChEBI compound has no KEGG cross-reference and its charge-form records give exactly one,
take it and say so in the evidence (155 uses, about 10 lines). It can add steps through KEGG connect, so it needs its own
replay. `lookup/compounds.py` is at 400 lines.

## For the main session
Live rows that exercise the change: pb36 15, 30, 34; set32 omega3, gibberellin, sulfate; dev24 110, 117.

Dead end: full-run replay was not used (live batch, no KEGG). Scripts are in this folder; `run.sh` is the bounded wrapper.
Requests: ChEBI, OLS and PubChem at most one a second; no KEGG request.
