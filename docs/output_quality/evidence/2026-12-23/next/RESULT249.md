# Job 249: pin one provider for the extraction calls only (prepared, draw not run)

No model call was made by this job. Marks M1 to M4 are open.

## Prompts (step 1): enough exist
`survey.py`, output `survey.out`. 74 saved extraction files in the six named folders. Every one was rebuilt as `extract_papers` builds it and
found in the reply cache under today's key (0 misses), so each is exactly what today's code sends.
20 had a first reply under 2 steps, 3 belong to pathways job 243 used. **51 fair prompts over 24 different pathways.** 10 picked with seed 249 (`prompts.json`).
One rule added before any draw: "X" and "X: integrated pathway" count as one pathway.

## Provider (step 2): KT
Rule as coded: most accepted replies among providers whose cut plus empty share is at most the overall share (3 of 76, 0.039).
Read as a count (at most the average per provider, 0.30), the answer is the same.

| provider | accepted | cut | empty |
|---|---|---|---|
| KT | 22 | 0 | 0 |
| Inworld | 20 | 0 | 0 |
| ModelRun | 12 | 0 | 0 |
| Amazon Bedrock | 4 | 0 | 3 |
| Inferact vLLM | 4 | 0 | 0 |
| NextBit | 4 | 0 | 0 |
| PrimeIntellect | 3 | 0 | 0 |
| Friendli | 2 | 0 | 0 |
| CoreWeave | 1 | 0 | 0 |
| DeepInfra | 1 | 0 | 0 |

73 saved calls (copies of one cached reply counted once). KT is close to Inworld (22 against 20).

## Cost (step 3)
From job 243's 75 extraction draws: 5.06e-8 dollars per prompt character. Estimate for 100 calls **$0.157**, over the $0.15 line, because these prompts are longer than job 243's.
`draw249.py` stops at $0.148 (room for the M4 call). By the estimate it completes 9 prompts and stops before P10; M1 needs 8.
The estimate is rough: price differs by provider (job 243 extraction means: KT 0.00078, ModelRun 0.00053, Inworld 0.00094 a call).

## Commands, for the main session
```
bash C:/t/slimfetch/run1.sh j249 C:/t/slimfetch/wt249 draw1 C:/t/slimfetch/j249/draw249.py C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim/.env
bash C:/t/slimfetch/run1.sh j249 C:/t/slimfetch/wt249 down1 C:/t/slimfetch/j249/draw249.py C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim/.env --down
bash C:/t/slimfetch/run1.sh j249 C:/t/slimfetch/wt249 sheet1 C:/t/slimfetch/j249/sheet.py
bash C:/t/slimfetch/run1.sh j249 C:/t/slimfetch/wt249 marks1 C:/t/slimfetch/j249/sheet.py marks     (after the labels are filled)
```
The draw may take more than the wrapper's 570 s: set `TMO=1800` in front and run it in the background. It resumes from `draws.jsonl` if run again (new label).

## Labelling (step 4)
The labeller gets `sheet.csv` only, never `sheet_key.json` or `draws.jsonl`. Columns to fill: `stated (yes/no)` and `same as`.
The paper text is at the path in `paper file`. `sheet.py marks` computes M1 to M3:
M1 counts two draws as differing by the step sides and cargo, as job 243 did (enzyme names not counted).
M2 and M3 count steps joined by `same as` as one step; a group is stated if any member is marked yes.
`sheet.py` and `marks` were tried on made-up draws in `try/` (not results).

## Code (step 5), commit e8504efc
- `config.py`: `SLIM_EXTRACT_PROVIDER`, default `KT`, written into run files with the model.
- `llm/client.py`: `provider_field`; only a prompt version starting `extract` sends `order` with fallbacks allowed. A provider on the ignore list is not asked for.
- Reply cache key unchanged. `llm/extract.py` unchanged.
- Lines: `t2pw_slim/` +18 -4, `tests/` +18.

Literal request bodies (`bodies.out`), three calls with empty replies:
```
extract, empty from KT     : {order KT, fallbacks} x2, then {ignore [KT]}
extract, empty from Other  : {order KT, fallbacks} x2, then {ignore [Other], order KT, fallbacks}
gap, agent                 : none, none, then {ignore [KT]}   (as before)
```
Unit tests: 711 passed, 0 surviving processes.

## Before a merge
- Merge only if M1 to M4 pass and a review passes. The default `KT` is live on this branch.
- A merge changes which provider answers extraction, not the cache: old cached replies still answer.
- No ERRORS.md row: the brief gives no number.

## The draw (main session, 2026-12-27)
10 of 10 prompts complete, 100 calls, $0.1387, 0 cut. Differing pairs: 48 of 100 as now, 55 of 100 pinned; pinned worse in 3 prompts. M1 not met, so no. M4 met: asked for a provider that does not exist, another answered. M2 and M3 not labelled. Script: `C:/t/slimfetch/j249/m1.py`. No second reader.
