# Job 86: the go tool of the search loop

Branch slim/fetch-j86, head 2b93ebd9. Merged slim/loop (77d8b297, docs only) at a59ac822. Not pushed, not merged. No model calls.

## Built
- `t2pw_slim/lookup/uniprot_go.py` (new, 94 lines): QuickGO finds the GO biological process by name; one UniProt request per process (reviewed, organism taxon with strains, cc_catalytic_activity) gives gene, protein, EC, Rhea id and equation.
- `llm/agent_tools.py`: tool `go` with `q` (name or GO id) and optional `find`. Listed ids go into Tools.seen and `Tools.proven`; `organism_reason` passes a proven id without an EC.
- `llm/prompts/agent.txt` (agent-3): the `go` entry, databases first and papers after.
- `llm/agent_ground.py`: an id is matched on its equation, not on the whole line.
- It adds no step. agent_pick picks up KEGG ids only.
- `agent.py` and `config.py` are not touched.

Lines against 77d8b297: t2pw_slim +165 -14. tests +70 -0.
Unit tests: 404 passed, 0 surviving processes.

## Review conditions (C:/t/slimfetch/j86rev/VERDICT.md)
1. Shared-word ranking and FILLER deleted; QuickGO's order, first 6. "Citric acid cycle" now offers GO:0006099 first, "Pentose phosphate pathway" offers GO:0006098 first.
2. Only `l-` is stripped. Test line added. "D-Proline Degradation" now picks nothing.
3. Reactions with "(in)" or "(out)" are left out (GO:0006525 goes from 20 lines to 14).
4. Prompt: a listed reaction is not proof that it belongs; an equation has no direction.
5. Prompt example is GO:0000000.

Low findings, all four taken: a GO id that is not a current biological process is refused (GO:0005739 is); UniProt's direction flag is no longer read at all, so equations keep Rhea's written order; an empty result says it is not proof of absence; "electron transport" processes are offered. Also deleted: the taxon lookup (run.py sets pw.taxon) and the second cut of the choices.

## The grounding hole: half fixed
Measured by replaying the database calls of 154 saved runs from the cache (s_, g_, 1xx and 2xx folders; no pb36 folder opened), amounts split as the loop does, Greek letters spelled out. 676 id-backed steps passed the old line check.

| Rule | Fails | Taken |
|---|---|---|
| The equation, not the whole line, names one of the step's compounds | 1 | yes |
| Also a main compound of each side is in the reaction | 65 more | no |

- The 1: a pantothenate kinase step citing a pantetheine kinase id (R02971). The step is real, the id is wrong. It would now be possible (dashed).
- The 65: some cite wrong ids (for example many arginine and glutamate steps citing R00667), but many are right steps written another way (PLP, GDP-D-mannose, Arg, EPSP, PEP, LA). The rule needs compound identity, not name text, so it is left out.
- So the reviewer's example, prephenate -> L-tryptophan citing a tryptophan synthase reaction, **still passes**, because L-tryptophan is in the equation. What is closed is a match on the enzyme's name alone.
- Without Greek letters spelled out, the equation rule alone failed 9 right steps (alpha against α).
- The currency check now runs before the name check, so a currency-only reaction keeps its held evidence.

Lists of the failures: idcheck_lost.txt (lines marked EQ and SIDE).

## Real calls (final code)
"Belong" is my own reading: a conversion on the textbook route the name asks for. Cofactor and generic forms of a route step count. Side substrates and other routes do not. I opened no review page for it.
"KEGG map": the listed Rhea id has a Rhea to KEGG cross reference to a reaction on the matching map. A lower bound, since many Rhea ids have none.

| Pathway name, organism | Process | Genes | Reactions, shown | Belong (my reading) | On KEGG map |
|---|---|---|---|---|---|
| Pterine Biosynthesis, human | GO:0042559 (by id) | 13 | 17, 17 | 7 | 6 |
| Arginine and Proline Metabolism, human | GO:0006560 (by id) | 10 | 21, 21 | 10 | 9 |
| same | GO:0006525 (by id) | 15 | 14, 14 | 8 | 8 |
| Uracil Degradation III, E. coli | GO:0006212 (by name) | 10 | 15, 15 | 7 | 4 |
| Sulfur Metabolism, E. coli | GO:0000103 (by id) | 7 | 4, 4 | 4 | 3 |
| Ubiquinone Biosynthesis, yeast | GO:0006744 (by name) | 14 | 16, 14 | 11 | 3 |
| Phenylalanine Metabolism, yeast | GO:0006559 (by id) | 4 | 12, 12 | 1 | 1 |
| same | GO:0009094 (by id) | 4 | 6, 6 | 3 | 2 |
| Carotenoid biosynthesis, Arabidopsis | GO:0016117 (by name) | 23 | 25, 16 | 8 | 1 |
| Glutathione biosynthesis, Arabidopsis | GO:0006750 (by name) | 2 | 2, 2 | 2 | 2 |

61 of 121 shown lines belong. ground() on all 121 ids: 121 filled, 28 with no EC.
"By id": I picked the id from the choices, standing in for the model.

## Main risk
Half of the lines are not steps of the pathway, and every listed id passes the species check. ground() does not test belonging. Only the prompt guards this. The first live row should count solid steps that cite a go id and do not belong.

## Not tested
- Any model use: whether it calls `go`, which process it picks, what it takes. The prompt changed, so no replay is possible.
- Change to pathway output: no run was made, so no step was labelled found or extra.

## Seen limits
- GO annotation has holes (cysH is not under sulfate assimilation; yeast phenylalanine catabolism holds only decarboxylases).
- A cut list can drop a route step (lutein in the carotenoid list); `find` returns it.
- "Pterine Biosynthesis" in that spelling finds no process and offers unrelated choices.
- Broad processes in species with many reviewed strains reach the 500 entry limit; the tool says so.
- A substrain name gives 0 genes.
- `lookup/quote_org.py` and `quote_confirm.py` do not look at the proven ids (left alone as told). Not verified; for the later species-check job.
- The docstring of `agent.py` and slim/README.md do not list the tool.

## Dead ends
- ftp.expasy.org could not be reached; the Rhea search columns gave the same cross references.
- One earlier reply was stopped by a safety classifier after the API probe; resumed on the coordinator's message.

## Scripts (C:/t/slimfetch/j86/)
run.sh, unit.sh (bounded wrapper); probe.py; live.py; ground.py; keggmap.py; idcheck.py (first measurement), eqcheck.py (equation rule alone), idcheck2.py (final measurement); edit*.py and sub.py.

## ERRORS row, as text
| A67 | The loop has no way to list the enzymes an organism has for a process; Rhea ids with no EC could never pass the species check; an id could be matched on the enzyme's name | job 86 and its review | `kegg`, `rhea` and `reactome` search by compound or id; `organism_reason` needs an EC (job 80); `check_id` read the whole result line | Tool `go` (lookup/uniprot_go.py): GO process by name in QuickGO's order, reviewed UniProt entries of the organism, one line per Rhea id, no transports, proven without EC. `check_id` reads the equation. 121 listed ids pass ground(), 28 with no EC; 61 of the 121 belong to the named route. Saved steps: 1 of 676 loses its id (a wrong id). Open: no live model run; off-route lines pass the species check; one compound is still enough for an id (the each-side rule failed 65, many of them right); GO annotation holes; the quote organism check does not read the ids |
