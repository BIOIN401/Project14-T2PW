# Job 86 review: the go tool. Head 981bc517, base 9e291810
**APPROVE WITH CONDITIONS.** It is only a tool and the species proof is sound. Process choice hides or swaps the right process, and transport lines pass the currency check. Conditions 1 to 5 before merge.

## Conditions
1. HIGH, `lookup/uniprot_go.py:38-40`, `choose`. The shared-word ranking throws away QuickGO's best hit. "Citric acid cycle" (saved row p_3) offers only "citric acid secretion"; QuickGO put the tricarboxylic acid cycle first. "Pentose phosphate pathway" never shows the pentose-phosphate shunt. Fix: delete `want`, `shared`, `ranked` and `FILLER`, return `found[:CHOICES]`. On 13 names QuickGO's order put the expected process in the first six 10 times, today's ranking 7 times, and no name got lost.
2. HIGH, `uniprot_go.py:30`, `key`. D- and L- fold together, so a D- name silently picks the L- process: D-lysine, D-tryptophan, D-methionine, D-arginine and D-proline all did. All listed ids then count as proven. Fix: strip `l-` only, and add one D- line to the unit test.
3. HIGH, `uniprot_go.py:74-90`. Transport reactions are listed (11 of 46 for glycolysis, 10 of 18 for the malate-aspartate shuttle). "H(+)(in)" is not read as currency, so the NAD(P) transhydrogenase copied whole is `filled`, and so is H(+)(in) -> H(+)(out). The loop can only write reactions, so these become solid false conversions. Fix: skip a reaction whose name holds "(in)" or "(out)", one line, and say so in the docstring.
4. MEDIUM, `llm/prompts/agent.txt:17-20`. The prompt does not say the equation has no direction. Lines shown against the route: succinate-CoA ligase, fumarase and PGK, anthranilate phosphoribosyltransferase, DHFR. UniProt's own flag turns ornithine carbamoyltransferase backwards. Fix: one sentence, "An equation has no direction: write the step the way the pathway runs."
5. MEDIUM, `agent.txt:17`. The example GO:0006783 is heme biosynthesis, and s_heme is a saved row. Fix: a placeholder such as GO:0000000.

## Other findings, not blocking
6. MEDIUM, `agent_tools.py:259` with `agent_ground.py:132`. The line now holds the protein name, and the id check reads the whole line. A made-up step prephenate -> L-tryptophan citing RHEA:14081 is `filled`, because the protein is called tryptophan synthase. Next grounding job: compare with `seen.parts`, not the line.
7. LOW, `agent_tools.py:246-247`. An id is not checked: GO:0005739 (mitochondrion) lists 20 proven ids, GO:0004096 (an activity) 5, and an obsolete id reads as "0 genes". One line: refuse when the aspect is not biological_process or the term is obsolete.
8. LOW, `uniprot_go.py:80-83`. Direction comes from the first entry only, so DHFR stays unturned although a later entry gives it.
9. LOW. A substrain name (E. coli MG1655) gives 0 genes, since UniProt files them under K-12. It reads like absence. The saved sets I read use the species name.
10. LOW. The "transport" filter also hides electron transport chain processes.

## The seven questions
1. Only a tool: yes. `pick_up` takes KEGG R ids only: 0 picked from go replies alone. On 4 saved runs (g_20, s_histamine, p_9, p_1) with their kegg calls replayed, picks were the same with and without go (3, 0, 0, 0).
2. Species: right. Reviewed, organism taxon and below, id read from that entry's own activity, only shown ids proven. run.py sets the taxon by exact scientific name.
3. Equations: " + " and coefficients parse well. Direction and transport: conditions 3 and 4. Generic "a ..." lines are kept and pass.
4. Choice: no broad parent picked silently; the 500 limit and the cut are stated. Conditions 1 and 2.
5. Prompt: short, databases first, says to take only steps that belong. Conditions 4 and 5.
6. Requests: one QuickGO and one UniProt per call, cached. Failure becomes a tool error the model reads (by reading, not forced). Only the name, GO id and taxon are sent.
7. Can go: `FILLER` and the ranking (condition 1), the taxon lookup at `agent_tools.py:243-245` (run.py:121 already sets it), the second cut `[:6]` next to `CHOICES = 8`.

## Measured, three new names (my own reading of the lines)
| Name | Process | Shown of all | On the route |
|---|---|---|---|
| Glycolysis, human | by name | 22 of 46 | 11 |
| Tryptophan biosynthesis, Arabidopsis | by name | 9 of 9 | 6 |
| Citric acid cycle, human | none by name; GO:0006099 by id | 21 of 31 | 11 |

28 of 52 belong, 24 do not (coder: 61 of 128). All 52 are `filled` when copied. Found, extra and wrong in a pathway: not measurable without a model run.
Unit tests: 403 passed, 0 survivors. Lines: t2pw_slim/ +160 -8, tests/ +57 -0. Files under 400 lines, no t2pw import, no mocks, inside the brief.

## For the product owner
Only the prompt keeps the off-route half out. The first live row should count solid steps that cite a go id and do not belong (agent.jsonl holds the ids). If many do, the loop needs a belonging check before this tool is used widely.
