# Sonnet runs, audited: how accurate, how full, and whose fault the rest is

Question from the product owner: did Sonnet do well, and is what is left our code? This reads the seven marked Sonnet runs of
[MODEL_COMPARISON.md](MODEL_COMPARISON.md) again (code `e093d124`). No new run and no paid model call.

## Answer

- **Wrong steps are nearly all our code.** 90 of 107 solid steps are right (84%). Of the 17 wrong, code let in or added 15 and the model 2.
- **Missing steps are shared.** The databases give 103 main steps for the seven pathways; 78 are solid (76%). Of the 25 others, 16 are ours
  (code 10, search results cut short 4, a stop rule 2) and 9 are the model's.
- **So Sonnet is not near perfect by itself.** It ended the search itself in five of seven runs, with 1 to 14 searches left. In dev24/104 it stopped
  with half the pathway not looked for. With every fault of ours fixed these runs would reach at most 94 of 103 (91%).

## 1. Accuracy

A fresh Opus reader marked 50 steps without the first marks: all 23 that were wrong or unclear, and 27 drawn at random from the 84 right.

| First mark | Steps | Now right | Now wrong |
|---|---|---|---|
| right (sample) | 27 | 27 | 0 |
| wrong | 14 | 0 | 14 |
| unclear | 9 | 6 | 3 |

This gives 84 + 6 = 90 of 107. The 57 right steps outside the sample were not read again. 8 of the 17 wrong and 14 of the 33 right are close calls.
Moved to right: 204 S009, S014, S032; 112 S014, S032, S033. Moved to wrong: 204 S015; 112 S044, S045.

| Wrong steps | Count | Where from |
|---|---|---|
| Transports of another pathway (204 t4 t5 t7 t8; 115 t2 t3 t4 t5 t7) | 9 | code: the model had labelled all nine `neighbour`; the scope rule never dashes a transport |
| Module M00003 filled into glycerol metabolism (113 r7 to r10) | 4 | code: the model never proposed them |
| Reactome steps with no known human enzyme (112 r8, r16) | 2 | code: the import does not check for a gene |
| 112 r25 (species), 204 t6 (scope) | 2 | model |

The four steps of 113 are one decision: real *E. coli* reactions, wrong only because lower glycolysis is read as a neighbour of glycerol metabolism.

## 2. Fullness without PathBank

Main steps listed by the readers from KEGG, Reactome, Rhea and UniProt for the named pathway in the organism.

| Pathway | Database steps | Solid | Dashed | Missing | PathBank found | PathBank steps that look odd |
|---|---|---|---|---|---|---|
| fresh24/204 | 16 | 14 | 1 | 1 | 9 of 15 | 7 |
| fresh24/210 | 6 | 2 | 0 | 4 | 1 of 5 | 0 |
| dev24/112 | 32 | 26 | 2 | 4 | 10 of 14 | 3 |
| dev24/113 | 6 | 5 | 1 | 0 | 5 of 16 | 12 |
| dev24/115 | 8 | 6 | 0 | 2 | 6 of 8 | 2 |
| dev24/104 | 10 | 5 | 0 | 5 | 2 of 9 | 3 |
| dev24/124 | 25 | 20 | 4 | 1 | 14 of 16 | 0 |
| **All** | **103** | **78 (76%)** | **8** | **17** | **47 of 83 (57%)** | **27** |

- Odd PathBank steps: 204 K05 K06 K08 K09 K10 K11 K13; 112 K00 K03 K13; 113 K00 to K09, K12, K15; 115 K03 K07; 104 K01 K03 K06. Odd means no such reaction,
  another organism, a repeated or lumped step, or another pathway. In 113 most are glycolysis, which is a scope call. An odd step is not always an error.
- Of the 56 other PathBank steps the scorer finds 41. It misses two that are in the run (104 K04, 124 K10), so 43 of 56 (77%), close to the 76% above.
- The scorer also counts three steps the runs do not have (113 K06 K07, 115 K07).
- Strict reading: 112 D28 to D31 and D11 have no identified human enzyme. Without them it is 77 of 98 (79%), and the misses are ours 12, model 9.

## 3. Cause of each step that is not solid

| Cause | Steps | Which | Where |
|---|---|---|---|
| code | 10 | 112 D28 to D31 | `lookup/reactome.py:_frame` takes only type Reaction; BlackBoxEvent is dropped with no note |
| | | 112 D03 | same function: a participant that is a set of molecules drops the step |
| | | 204 D15, 124 D06, 124 D19 | `llm/agent_tools.py:organism_reason` looks at EC numbers only: non-enzymatic reactions and genes KEGG links by KO are dashed |
| | | 124 D23, D24 | `llm/agent_ground.py:check_id` calls NAD a side compound although NAD is the pathway's subject |
| tool | 4 | 204 D10, 124 D25 | a KEGG map shows 20 reactions (`MAP_HITS`); R11763 and R03004 come later |
| | | 210 D03, D04 | other KEGG and Rhea searches show 8 (`HITS`); RHEA:33223 and R01859 come later |
| budget | 2 | 210 D05, D06 | `llm/agent.py` `MAX_DRY`: ended after 6 dry searches, 13 left. The next search might not have found them |
| model, not searched | 6 | 104 D06 to D09, 113 D06, 115 D07 | said done with 11, 14 and 10 searches left |
| model, seen and not proposed | 3 | 104 D10, 112 D32, 115 D06 | R01177, R04941 and RHEA:11224 were in its prompts. The last two are defensible |

How sure: all 10 code causes are high, 2 of 4 tool causes, neither budget cause, and 5 of 9 model causes (all in 104).

How the loops ended: Sonnet said done in 204 (19 of 20 searches), 104 (9), 113 (6), 115 (10) and 124 (11). `MAX_DRY` ended 210 (7).
The safety filter ended 112 (14); its last search was about D28 to D31, which code had already dropped. No loop reached the cap of 20.

Outages: no loop search was refused by a database. HMDB refused in all seven runs (HTTP 403) and three publisher PDFs were refused. No reader traced a lost step to either.

Copies, not counted as wrong: in 124 `NAD+` and `NAD(+)` stay two compounds (`build/merge.py:name_key`), so r20 repeats r9, r6 repeats r23, and r9 makes NAD twice.

In 115, 46 of 51 reactions are dashed. That lost nothing: one of them is a step of this pathway and it is solid as r42.

## 4. The three code causes that cost the most

| Place | Steps | On `slim/loop` at `9800ba35` |
|---|---|---|
| `build/scope.py:mark`, transports never dashed | 9 wrong | The rule is unchanged. Job 126 (`dash_unconfirmed`) dashes all nine, as they have only a paper |
| `lookup/reactome.py:_frame` | 5 missing, 2 wrong | open |
| `lookup/kegg.py:_frame(between)` with `lookup/kegg_look.py:locate` | 4 wrong | open. It read R01012 (C00074 in, C00111 out) as a short form of M00003, though C00111 comes from C00184 |

Also open: the EC-only check (3), the NAD side-compound rule (2), the result limits (4), the NAD names.

**Job 126 has a price.** Its condition, applied to these saved files, dashes 25 solid steps: 10 of the 17 wrong and 15 right ones, among them 204 r2 and r3
and 124 r9. That leaves 82 solid, 75 of them right (91%). Job 129 may bring some back. Only a new run can tell.

## Limits

- One run per pathway, seven pathways. The database lists, the odd marks and the causes are each one Sonnet reader's; only the accuracy marks have a second reader.
- Checked again by the main session: the code of every place named in sections 3 and 4, that the four `tool` reactions are in no prompt, that the `seen` ones are,
  the labels and evidence of all 23 steps, and the loop endings.
- These numbers are not comparable with Gemma's: its runs were not audited this way.
