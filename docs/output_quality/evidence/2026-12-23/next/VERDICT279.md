# Verdict, job 279 (73d0da46, a78e9923 on slim/fetch-j279): APPROVE

Labels are AI-made. No model call, no live request, no KEGG request, no `.env` read, shared cache not written.

## Findings
Nothing blocks. No step, id, place, enzyme or source changed in any replay.

Notes, by weight:
1. **The report's replay covers only the database frames on an empty pathway.** RESULT.md says so for M1 but M3 reads wider than it is. I ran the
   missing stages (below). They give the same answer, so this is no condition.
2. **`side` changes, not reported.** `build/merge.py:86` sets `side=is_currency(name)`. A box called by a placeholder was a main molecule; as
   `dioxygen`, `water` or `carbon dioxide` it is a side molecule. That is right. In s_aba c21 goes main to side, and the KEGG split no longer
   treats oxygen as a main input (its notes on C00007 are gone). No step changed.
3. **A name-only run of Phaseic acid now gets a frame search.** `frame_names` gave nothing (a digit in the placeholder), now `(+)-abscisate`: up to 4
   more search requests (`inputs/search.py:263-269`). M4 allows it (that run has a placeholder), but the report says "no request added".
4. **Two prompts change in s_aba and s_phaseic** (second look, main route), so their cached replies no longer fit. A rerun makes 2 new model calls per row.
5. **"Plant Reactome" is too narrow** in the code comment (`lookup/reactome.py:36`) and in ERRORS row H10. 4 of the 16 rows are human Reactome (sc_p_13,
   sc_p_17, j223_p02, j223_p03). The rule covers both, only the words are wrong. Smallest fix: write "Reactome and Plant Reactome".
6. When the placeholder is the only name it stays; the name of the ChEBI id beside it is not looked up, though the brief asked for that. 0 of 251 cached
   records need it, because ChEBI's names are already added to the list first. Fine to leave.

## 1. Callers of the name
`_entity` feeds: `frame` (name is a key: `name_key`, `own_names`, `pairs`, joins, transport test `a == b`), `scout` (search names), `place_from_enzyme`
(`own_record`, names as keys), `llm/agent_tools.py:303` (the line the model reads). So the name is a key, and a full replay was needed.

Whole `run()` offline, same tree, only the old rule put back (`rep.py`, `cmp.py`, `cmp2.txt`). Papers, extraction, merge, frames, search loop, lookups, checks:

| Row | Steps | Solid | Molecules | Difference |
|---|---|---|---|---|
| s_aba | 23 to 23 | 11 to 11 | 32 to 32 | c21 `dioxygen`, now side; same id |
| s_phaseic | 6 to 6 | 5 to 5 | 16 to 16 | c12 `(+)-abscisate`; same id |
| g_2 | 60 to 60 | 14 to 14 | 76 to 76 | none |
| g_3 | 82 to 82 | 23 to 23 | 66 to 66 | none |
| g_5 | 58 to 58 | 25 to 25 | 63 to 63 | none |
| g_20 | 66 to 66 | 16 to 16 | 78 to 78 | none |
| g_54 | 11 to 11 | 6 to 6 | 14 to 14 | none |
| g_58 | 23 to 23 | 10 to 10 | 35 to 35 | none |
| g_96 | 26 to 26 | 12 to 12 | 41 to 41 | none |
| g_98 | 4 to 4 | 4 to 4 | 13 to 13 | none |
| s_carotenoid | 80 to 80 | 49 to 49 | 99 to 99 | none |
| p_13 | 53 to 53 | 37 to 37 | 67 to 67 | none |
| p_17 | 106 to 106 | 72 to 72 | 131 to 131 | none |

These 13 stand for all 16 rows (j223_p02, j223_p03 and j233 g_20 repeat p_17, p_13 and g_20). Placeholders left in names or synonyms: 0. Real names lost: 0.
**Steps gained: 0. Steps lost: 0. By label: nothing to label.** A row whose records list no placeholder runs the same code path, so it cannot change.
The replay is faithful for the two named rows: the old rule gives the saved counts (23/11, 6/5).

Scout stage, all 124 plant rows (118 names): 3 rows get another name, 0 steps differ, 1 list of search names differs (note 3).
**Pathways the coder did not name** (`allp.py`): every Reactome and Plant Reactome pathway whose records are cached. 100 replayed, 40 list a placeholder,
8 had a placeholder as a name (water, carbon dioxide, sucrose, oxygen, abscisate; also Tryptophan, Stachyose, Sucrose, Ascorbate, Choline III and
ABA homeostasis), 0 steps differ.

## 2. The pattern
`phys-ent-participant` plus digits, whole string. In 6,561 cached records and 217 rows nothing else looks like it, and no display name holds it. No real
name can match. Placeholder as the only name: 0 of 251; it is then kept (run by hand). Empty list gives `?`, as before.
Three placeholders stand on records of two different ChEBI ids each: as synonyms they could have joined two molecules. Now they cannot.

## 3. M1 and M2
M2, own count: 217 rows, 167 strings (2 names, 165 synonyms) in 16 rows, 0 others. Same as the report.
251 records list one, 15 change name. All 15 read against ChEBI's own cached record of the id, all 15 right:

| Record | New name | ChEBI | Match |
|---|---|---|---|
| R-ALL-1130649 | (+)-abscisate | 37569 | label |
| R-ALL-1130858 | sucrose | 17992 | label |
| R-ALL-1131965, R-ALL-8858212 | water | 15377 | label |
| R-ALL-1131974 | dihydrogen | 18276 | label |
| R-ALL-1132234 | zymosterol | 18252 | label |
| R-ALL-1132279 | gibberellin A12 | 30088 | synonym |
| R-ALL-1250412, R-ALL-8858231 | dioxygen | 15379 | label |
| R-ALL-8858209 | glycine betaine | 17750 | label |
| R-ALL-8858210 | NADH(2-) | 57945 | label, other minus sign |
| R-ALL-8858240 | NAD(+) | 57540 | the usual name of this record, which ChEBI labels NAD(1-) |
| R-ALL-8932671 | carbon dioxide | 16526 | label |
| R-ALL-8987493, R-ALL-8987585 | glycine | 15428 | label |

## 4. M4
Whole runs: the list of unanswered addresses is the same on both sides in all 13 rows, 0 new. Name-only Phaseic acid is the exception (note 3).

## 5. H11
Cause shown. g_82 `llm/PMID_39117340_1.json` holds 11 `\u007f` and 11 `\u001b` and no Greek letter or U+FFFD; the saved paper text holds beta 13, zeta 1,
alpha 1 before "-carotene" and no bad sign. s_cysteine's cached reply holds `\u0011`, `\u001b`, `\u001c`, `\u007f`. `llm/schema.py:35` turns each into U+FFFD.
Code `\u001c` stands for gamma (lyase) and beta (synthase) in one reply, so the codes are no mapping. ERRORS row H11 is true as written.
"Not built" follows from the fixed mark M3: g_82's c5 is zeta- and beta-carotene in one box, and r4 is c5 to c5. A repair must change those steps.
ERRORS row H10 is true apart from note 5.

## 6. Tests and rules
741 passed, 0 surviving processes. `reactome.py` 367 lines. No mock, no `t2pw` import, no environment read. Files inside the brief.
Lines: `t2pw_slim/` +11 -2, `tests/` +9 -1, ERRORS.md +2 -2. Nothing to delete.

## Not checked
- The second look and the main route with the new names in s_aba and s_phaseic: they need a model call. With the old names the second look added no step there.
- The search loop in g_3, g_5, g_98 and p_17: its cached replies no longer fit this tree under either rule, so both sides ran without it.
- The drawings by eye. A live run.

## For the product owner
Nothing on H10. H11: the marks forbid any step change, so the broken self-step in g_82 stays. A new job could ask the model again when a reply holds control characters.
