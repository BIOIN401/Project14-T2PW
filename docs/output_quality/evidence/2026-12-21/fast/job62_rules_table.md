# Job 62 result: keep only the rules that pay

Branches (worktree C:/t/slimfetch/wt62, base 1134335a, nothing pushed or merged):
- slim/fetch-j62c: 705a6816, OpenAlex removed (see OPENALEX.md).
- slim/fetch-j62: parts A and B plus ERRORS.md A45 (c83a68bf, docs only). Merges cleanly with j62c (merge-tree only, tests not run on the merge).
- slim/abl62-second-look, -gap, -open-papers, -split: one commit each that turns one stage off. Not for merge.

## After the review (VERDICT.md in j62rev; this replaces what follows where they differ)
- Restored: the spontaneous rule (heme R03166: 18 of 21 with it, 17 without, reviewer's heme2.py rerun on the final branch), the gene record
  run.kegg_promote (RULES.md rule 9; bridge-only field not_chained dropped), the quote follow-back (the whole function, as on base).
- Still deleted: bridge, one-sided, pick-up, unused code. kegg_split does promote possible steps (kegg_split.py:276), so my earlier
  'no later rule promotes' was wrong, as was 'only promoted steps fed the follow-back' and 'nothing can make picked steps solid'.
- Pick-up: 60 to 62 dashed steps (not 96), solid change 0 found and 0 extra.
- Branch: f7d1fd46, 97f65c8c, c09ed858 (merge of build-kdfkfd with job 64, ERRORS.md rows kept), f75c2937 (A45). 347 unit tests pass, 0 survivors.
- Against slim/build-kdfkfd: t2pw_slim +93 -314, tests +16 -67. abl62-* branches are unchanged (cut from 3117d886, before these fixes).

## Data
"new" = 45 scored runs after job 58 (j58, j58hold, m58 fast, m58 pb36 rows 1-21 as they stood; set32 not there yet).
Baseline: found 664/1115, extra 501. "old" = pb36 36 rows + 32 scored rows on ce01af6b: found 492/1096, extra 595.
"Remove" = that source's solid steps made possible (or the rule's change undone) and the real scorer rerun. Downstream stages are not rerun.
Columns: fired, change in found / extra when removed (new; old in brackets). Extra means not in PathBank, which is not the same as wrong.

## Table (line numbers on slim/fetch-j62, files under t2pw_slim/)
| rule | where | recorded as | fired new (old) | found/extra if removed | verdict |
|---|---|---|---|---|---|
| promote: bridge | lookup/kegg_promote.py (deleted) | run.kegg_promote | 0 (1) | 0/0 (-1/0) | delete |
| promote: one-sided | lookup/kegg_onesided.py (deleted) | run.kegg_promote | 0 (14) | 0/0 (-5/-9) | delete |
| promote: spontaneous | lookup/kegg_promote.py | run.kegg_promote | 0 (1) | reviewer: -1/0 on heme (set32) | keep (restored) |
| quote follow back to possible | lookup/quote_org.py | run.quote_organism.follow | 0 (2), 1 in plants v2 | 0/0 (0/+2) | keep (restored) |
| pick-up of listed reactions | llm/agent_pick.py (deleted) | run.agent.picked | 60 to 62 dashed steps (45) | solid 0/0 | delete |
| KEGG map frame | lookup/kegg.py:90 | evidence note | 1776 | -388/-175 | keep |
| KEGG module frame | lookup/kegg.py:90 | evidence note | 141 | -52/-19 | keep |
| Reactome frame | lookup/reactome.py:57 | evidence db | 81 | -32/-38 | keep |
| PlantCyc frame | lookup/plantcyc.py:67 | evidence db | 5 | 0/0 (-10/-5) | keep |
| Plant Reactome frame | lookup/reactome.py:57 | evidence db | 28 | 0/0 (-1/0) | keep |
| search loop steps | llm/agent.py:71 | run.agent | 344 | -60/-80 | keep |
| KEGG connect (adds possible only) | lookup/kegg.py:314 | run.kegg_connect | 148 | 0/-2 (-7/-24) | keep: only source of 3 PathBank steps shown dashed |
| KEGG split | lookup/kegg_split.py:39 | run.kegg_split | 17 | 0/-7 (-3/-13) | undecided, batch |
| second look | llm/second_look.py:91 | note | 3 | 0/-2 (0/0) | undecided, batch |
| gap search | llm/gap_papers.py:170 | note, run | 1 | 0/-1 (0/-1) | undecided, batch |
| open papers for KEGG steps | llm/kegg_papers.py:53 | papers found_by kegg_frame | 9 papers | no status change | undecided, batch (cost only) |
| Rhea EC enzyme fill (adds no step) | lookup/rhea_ec.py:29 | run.rhea_ec_fill | 0 added | 0/0 | keep (fills enzymes) |
| Rhea side molecules | lookup/rhea.py:299 | run.rhea_added | 358 | 0/0 (scorer ignores) | keep |
| orient turn | build/orient.py:107 | run.orient | 72 | -1/+1 (-2/+2) | keep |
| orient kept by chemistry | build/orient.py:107 | run.orient | 2 | 0/0 | keep (direction guard, scorer is blind to it) |
| frame: O2/water against class | lookup/kegg.py:249 | note | 0 | 0/0 | keep: fires when KEGG's written side would make O2 from an oxygenase; removing it lets that go solid |
| frame: paper states the reverse | lookup/kegg.py:251 | note | 4 | +1/+1 (+1/+2) | keep: as many extras as found |
| R00220 / R02287 hold | lookup/kegg_hold.py:28 | run.kegg_hold | 1 | +1/0 | keep (product owner ruling) |
| quote organism demotion | lookup/quote_org.py:45 | run.quote_organism | 57 | 0/+37 (0/+79) | keep |
| off_route demotion | checks/off_route.py:31 | check off_route | 48 | +1/+37 (0/+29) | keep |
| route_scope (neighbour to core) | checks/shape.py:52 | check route_scope | 0 | 0/0 | keep: fires when the model labels a route step "neighbour"; without it off_route demotes that step |
| copy of a solid step stays possible | llm/agent_ground.py:151 | note | 0 | 0/0 | keep: stops a duplicate going solid |
| rejoin / summary marking | build/rejoin.py:158 | run.rejoined, run.summary_steps | 96 / 17 | not replayable | keep (merges duplicates) |
| name join, id remerge | build/name_join.py:88 | run.name_joins, compounds_joined_by_id | 19 / 84 | not replayable | keep |
| agent demotions (organism, table) | llm/agent.py:71 | run.agent.demoted_* | 158 / 1 | not replayable | keep (they stop wrong solid steps) |
| accept_steps thrown away | llm/second_look.py | note | 57 | not replayable | keep (quote guard) |
| extend (SLIM_EXTEND, off) | possible/extend.py:100 | run.extend | 0 (never on) | 0/0 | not deleted: product owner's call (a feature flag, against rule 8) |
| verify (SLIM_VERIFY, off) | checks/verify.py:24 | run.verify_counts | 0 (never on) | record only | same |

Bridge and one-sided fired 0 times after job 58: each needs an own-map step with an ortholog gene and no EC gene (R03383 in pb36 row 9 is
one, and it did not chain).

## Checks that only record (rule 9; not candidates), new set, verdict counts
chebi_agrees flag 60, chebi_agrees pass 3572, class_term flag 142, db_match_rule flag 231, gaps flag 6519, gaps pass 167, gaps unknown 1468, hmdb_lookup unknown 99, junk_name flag 4, name_in_text flag 291, name_in_text pass 1590, off_route flag 48, paper_supports_place flag 89, paper_supports_place pass 23, paper_supports_reaction flag 262, paper_supports_reaction pass 340, paper_supports_reaction unknown 896, pathbank_confirmed flag 6, pathbank_confirmed pass 2732, place_inferred flag 35, quote_organism flag 57, quote_organism pass 34, rhea_balance pass 519, rhea_direction pass 519, rhea_enzyme flag 72, rhea_enzyme pass 442, rhea_enzyme_expects flag 454, rhea_fit flag 884, rhea_fit pass 519, rhea_fit unknown 110, shared_id flag 204, transport_sides flag 10, transport_sides pass 22, uniprot_organism flag 43, uniprot_organism pass 207

## What the deletions change
No saved post-58 run changes a solid step. The dashed picked steps are gone; none is the only source of a PathBank step.

## Dead ends
- KEGG ortholog gene test in the frame (job 58 reviewer's suggestion). Saved states showed +1 found (R03383, EC 6.2.1.-), 0 extra. Running frame() on all 71
  pathway names (frame.py, fscore.py) gave +3 found, +15 extra (methyltransferase side reactions, strigolactone steps in carotenoid). Commit dropped.
- kegg_hold removal looks like +1 found; it is a ruling, left alone.

## Batches for the main session (live rows)
1. slim/fetch-j62 on the fast12 set against m58: expect no change in solid steps.
2. j62c: plant rows 2, 15, 24, 60, 71 first, then as OPENALEX.md says. Set UNPAYWALL_EMAIL first.
3. Ablations, each against (1), fast12: abl62-second-look (1a7cb902), abl62-gap (4d508380), abl62-open-papers (c0affef9), abl62-split (f63084b8).
   Delete a stage when found does not drop and extra does not rise. Identical runs differ, so repeat a row before calling a loss.

## Checks run
tests/unit: 343 passed on the final code (0 surviving processes). Ruff F,E9 clean on t2pw_slim outside vendor/. Every t2pw_slim module imports.
The search loop's kegg, rhea and reactome tools were each called once against the real services (tools.py) because unit tests do not reach them
(a tuple-shape bug from the pick-up removal was caught by reading, before commit). kegg_split has no unit cover: ruff caught a missing import there.
One earlier flake on test_pwml.py::test_validate_finds_no_problems during the OpenAlex work (passed alone and twice more).

## Scripts (C:/t/slimfetch/j62/)
ablate.py (table), poss.py (dashed-only PathBank steps), pick.py, frame.py + fdiff.py + fscore.py (frame base against new), tools.py, oa_count.py.

## Lines
slim/fetch-j62: t2pw_slim +67 -481, tests +10 -101. slim/fetch-j62c: non-test +12 -61, tests +15 -33.
