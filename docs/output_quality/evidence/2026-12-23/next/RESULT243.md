# Job 243: why two runs of the same pathway differ

Marks are not called here. No model call, no live run, no code change, no commit.

## Answer
In all 13 fair pairs the first difference is the model giving another reply to the same prompt.
No database answer differed, and no prompt differed before a reply had. Nothing of ours (set, time or thread order) was seen to cause a difference.
By pipeline stage no single stage is first in 60% of pairs. The cause (same prompt, other reply) is first in 13 of 13.
Whether something we send can change it is still open (no seed and no provider order are sent). `draw.py` is ready for that test; not run.

## Method (all free)
- `replay.py` runs each saved run again on its own tree, offline: LLM replies only from that run's reply cache, database answers only from its
  http cache, no socket, PathBank MySQL login blanked. A prompt that hits the cache is, by the key (model, temperature, prompt version, text), one that was sent.
- Check on the replay: all 26 replayed runs end with the same solid step set as the saved run. Prompt hits: all, but one call of one run
  (j233 one, g_18, call 33, extraction). That reply is not in the cache; I infer it was not accepted at the time, so never cached. Not shown.
- `compare.py`, `material.py`, `chance.py`. Outputs `compare.out`, `material.out`.

## Fair pairs
13: job 239 against 241 (BASE and GIVEN/ABSTRACT, r10 r11 r12 r26), job 233 one against two (dev24_124, fresh24_207, pb36_6, g_18, g_20). None left out.
- Same tree inside each pair: 7256024c (BASE), 3d6d216a (GIVEN), 4dac77a0 (j233). The j239/j241 trees are from the frozen worktrees and par logs.
- Saved settings, request and organism equal in all 13. Database states equal (hmdb left out).
- Same database question, other answer: 0 in all 13 (for scale: 58 to 785 shared questions a pair).
- The given paper and the search queries are equal in all pairs.
- 239 used the shared reply cache, so some of its replies may be older draws of the same prompt. Still two draws.

## What is sent
`llm/client.py` `_post` (lines 203-206): model google/gemma-4-31b-it, temperature 0.0, response_format json_object, messages.
No seed, no provider order. `provider.ignore` only on an empty-reply retry. Providers vary call by call.

## First difference per pair
"Raw" = the parsed reply differs at all. "Used" = the fields the code acts on differ (relevance: verdict, steps seen, organism; extraction: step set
of names; tool loop: tool, arguments, done, step set; names: the name set). No prompt differs before the call listed, in any pair.

| pair | first raw | first used | providers at first used | first other prompt |
|---|---|---|---|---|
| base r10 | 2 tool loop | 3 tool loop | ModelRun / Inworld | 4 |
| base r11 | 1 relevance | 4 tool loop | Inworld / Inworld | 5 tool loop |
| base r12 | 1 names | 1 names | CoreWeave / ModelRun | 8 tool loop |
| base r26 | 1 relevance | 37 tool loop | Inworld / ModelRun | 38 tool loop |
| given r10 | 3 tool loop | 3 tool loop | ModelRun / Inworld | 4 tool loop |
| given r11 | 1 relevance | 3 extraction | KT / NextBit | 4 |
| given r12 | 1 extraction | 1 extraction | Inworld / CoreWeave | 3 gap search |
| given r26 | 1 relevance | 37 tool loop | KT / CoreWeave | 38 tool loop |
| 233 dev24_124 | 1 relevance | 17 relevance | Inworld / Inferact vLLM | 34 |
| 233 fresh24_207 | 1 relevance | 33 extraction | NextBit / NextBit | 35 gap search |
| 233 pb36_6 | 1 relevance | 5 relevance | Inferact vLLM / ModelRun | 32 gap search |
| 233 g_18 | 5 relevance | 23 relevance | Inworld / Modal | 32 extraction |
| 233 g_20 | 1 relevance | 3 relevance | Inworld / KT | 32 gap search |

- Stage of the first used difference: search and paper choice 5 (relevance 4, names 1), tool loop 5, extraction 3. Most: 5 of 13 (38%).
- Providers differed at the first used difference in 11 of 13 pairs, equal in 2.
- A relevance difference need not reach the output: kept papers differ only in g_18.

## Same prompt on both sides, how often the used fields differ
| prompt | same provider | other provider |
|---|---|---|
| extraction | 2 of 5 | 7 of 9 |
| tool loop | 1 of 5 | 8 of 14 |
| names | 1 of 1 | 2 of 3 |
| relevance | 0 of 28 | 12 of 213 |
| other (gap, route, rhea pick) | 0 of 0 | 0 of 6 |
| all | 4 of 39 | 29 of 245 |

On raw replies the rates are far higher (wording differs): see `compare.out`. Counts are small. The prompts are not a random draw (only those both runs reached).
One provider does not give one answer either. So pinning cannot be expected to remove all of it.

## Solid steps that differ
Key: main compounds (KEGG, else ChEBI, else name), sides unordered. No step is labelled. 29 entries over 13 pairs; at least two are one step written two ways
(pb36_6 carbamoyl phosphate + aspartate, counted once a side).

| pairs | differ | written by tool loop | written by extraction | made by a database stage |
|---|---|---|---|---|
| base 239/241 | 6 (r11 4, r12 2) | 3 | 0 | 3 |
| given 239/241 | 8 (r11 5, r12 3) | 4 | 1 | 3 |
| job 233 | 15 (dev24 3, fresh24 4, pb36 7, g_20 1) | 8 | 4 | 3 |
| all | 29 | 15 | 5 | 9 |

- "Written by" = the first reply of that run whose step holds the same main compounds (name match, a heuristic).
- Of the 9 database-made: 6 (r11) are KEGG's three reductions of the one lumped GGPP step the tool loop proposed; 1 (pb36_6 r82) is a tool loop
  step (its note says so); 2 (pb36_6 r28, g_20 r31) come from KEGG frame or split, not traced further.
- So 22 of 29 (76%) go back to the tool loop, 5 (17%) to extraction, 2 (7%) not traced.
- Every one of the 29 lies after a same-prompt reply difference in its pair; none has a database or own-code difference before it.

## Against the two marks (for the reviewer)
- By stage: first in at most 38% of pairs (tool loop or paper choice); the tool loop explains 76% of steps. No stage passes both.
- By cause: "same prompt, other reply" is first in 100% and lies behind 100%.
- "Nothing we send can change it" is not settled: seed and provider order were never sent.

## Size of chance (one row, two-sided 5%, power 80%, normal approximation; rough, the gap moves in jumps of 0 or 2 to 3)
| measure | pairs | pairs that moved | sd of one draw | draws a side for change 1 | for change 2 |
|---|---|---|---|---|---|
| gap | 11 | 5 | 1.35 | 29 | 8 |
| gap, rows that move only | 5 | 5 | 2.00 | 63 | 16 |
| pieces | 13 | 5 | 0.44 | 4 | 1 |
| solid | 13 | 7 | 1.13 | 20 | 5 |
| solid, rows that move only | 7 | 7 | 1.54 | 37 | 10 |

r11 and r12 appear twice (BASE and GIVEN), so the pairs are not all independent. Averaging over k rows divides the draws a row by about k.

## Step 4, prepared and not run
`draw.py`: 8 saved prompts (5 extraction, 3 first tool-loop), 3 arms (as now; one provider pinned, no fallbacks; pin plus seed 243), 5 draws each,
120 calls. No cache, resumes from `draws.jsonl`, cost read before every prompt, cap $0.15. It counts different replies per prompt and arm.
The pinned provider is the one that served the prompt's first default draw. Cost estimate about $0.07 (from j233's tokens), time about 20 minutes.

    TMO=3000 bash C:/t/slimfetch/j243/run.sh draw C:/t/slimfetch/wt243 draw.py C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/slim/.env

Run in the background. Assumptions to watch: OpenRouter takes the provider's display name in `provider.order` (if not, pin and seed calls print
"not answered" and cost nothing); a provider may ignore `seed`.
To settle it, before running: pinned+seed gives different used fields in at most 1 of 10 draw pairs where the default gives 3 or more.
This bar is my proposal; the reviewer or main session should fix it first.

## Smallest general repair, if the test shows one (not built)
`slim/t2pw_slim/llm/client.py` `_post`, lines 203-206: add `seed` and `provider: {order: [...], allow_fallbacks: ...}` to the body, and keep
`order` when line 205-206 adds `ignore`. A setting for the provider name in `config.py` (next to the model name). About 4 to 6 lines.
Risk: a pinned provider that is down fails calls unless fallbacks stay on.
Cache key has no provider or seed, so cached replies would still answer.

## Unit tests
696 passed on the untouched worktree (cb5d9c7f), 0 surviving processes. No ERRORS.md row: the brief gives no number.

## Step 4, live draw, run by the main session (draw.py unchanged, marks written in JOB.md before it)
120 of 120 calls answered, $0.067, 0 survivors. Pairs of draws whose used fields differ: default 55 of 80 (69%), one provider pinned 36 of 80 (45%), pinned plus seed 33 of 80 (41%). Output: draws.jsonl, wrap/draw.json. Marks not called here.

## Corrections after the review (main session; `VERDICT243.md` holds the numbers)
- Outcome: no repair. Step 4 missed its bar (45% and 41%, bar 34%); no single stage reached 60% of the pairs and of the steps.
- 12 fair pairs, not 13: in g_18 a paper source failed in one run, so that run read a shorter text. The replay hid it.
- "No other database answer" could not fail here, because all runs shared one http cache. The noise measured is the model's only.
- Draws needed, with their range: one row, a gap change of 1 needs about 10 to 100 draws a side, a change of 2 about 3 to 26. Three draws a side on 8 rows judged together find a mean change of 2 in about 95% of cases and of 1 in about 55%.
