# Verdict, job 243: APPROVE WITH CONDITIONS (as a measurement; nothing to merge)

Outcome by the marks: **no repair**. Randomness stays, and the size of chance is the result. The conditions are three corrections to the text of RESULT.md.

## Marks, called as written
**First set (one stage or cause: first in at least 60% of fair pairs AND behind at least 60% of the differing steps).**
- By stage: not met. No stage passes both halves, however "first" is read.
  - Any difference in the parsed reply: relevance check first in 8 of 12 (67%), but it explains 0 of 29 steps. In nearly all of these only the free text reason differs.
  - Fields the code acts on (the coder's reading): paper choice (relevance and names) 4, tool loop 5, extraction 3 of 12.
  - The first reply that really changes a later prompt (mine): tool loop 6, extraction 6 of 12, 50% each.
  - The tool loop is behind 22 of 29 steps (76%, the coder's trace; I checked the notes of the steps, not every link).
- By cause: "the model answers the same prompt differently" is first in 12 of 12 and behind 29 of 29. The number is met, but the second mark says no repair
  if this is the only cause and nothing we send can change it. Step 4 tests that.

**Step 4 (120 of 120 calls, 8 prompts complete, $0.067).** My own count gives the same shares.

| prompt | default | pinned | pinned + seed |
|---|---|---|---|
| r10 extraction | 4/10 | 0/10 | 0/10 |
| r11 extraction | 9/10 | 0/10 | 0/10 |
| r12 extraction | 10/10 | 8/10 | 7/10 |
| dev24_124 extraction | 4/10 | 0/10 | 4/10 |
| pb36_6 extraction | 4/10 | 7/10 (worse) | 4/10 |
| r11 tool loop | 8/10 | 8/10 | 8/10 |
| r12 tool loop | 7/10 | 7/10 | 4/10 |
| g_20 tool loop | 9/10 | 6/10 | 6/10 |
| **all** | **55/80, 69%** | **36/80, 45%** | **33/80, 41%** |

- Default is over 20% and all 8 prompts are complete, so the test decides.
- The bar is half of the default: 34%. Pinned 45% fails, pinned plus seed 41% fails. "Worse on at most 2 prompts" is met by both (1 and 0).
- **Call: no build.** Together with the first set: no repair.

## 1. Are the pairs fair?
I walked all 13, not 5 (`walk.py`, `walk2.py`). For each recorded prompt I made the cache key again and looked the reply up in the run's own cache.
- First difference: same key, same prompt text, same requests in the same order before it, another reply. True in 13 of 13.
- Our code: 26 replays, and in all 26 `agent.jsonl` is equal line by line and every reaction has the same id, status and scope as in the saved run.
  Any dependence on order, time or set order would have broken a prompt key. The one thread in the code only bounds a request in time. So no fault of our own code hides here.

**Finding A (correct the report): g_18 is not a fair pair.** Its two runs did not read the same paper text.
- The report says the one reply missing from the cache (g_18, call 33) was "not accepted at the time". That is wrong. The saved run holds it: NextBit, first try, no problem, 3614 characters.
  It is in cache_one under another key (936416b4...), because run one sent another prompt (`miss.py`).
- Cause (`miss2.py`, `notes.py`): Europe PMC answered HTTP 500 four times in run one, so the text of PMID 39910050 came from NCBI, 315 words shorter
  (46334 against 48475 characters). Run two got the Europe PMC text. The replay got it too, so the replay hid the difference.
- The brief leaves unequal pairs out: 12 fair pairs, not 13. Effect on the calls: none. g_18 has 0 solid steps on both sides, no reference list, and its first difference came earlier (paper choice).

**Finding B (correct the report): "same database question, other answer: 0 in all 13" could not have come out otherwise.**
- The `http` folders of all four caches are links to one folder, `slim/.cache/http` (`notes.py`). Both sides of every pair were compared with the same stored file.
- What does hold it up: all prompts but one hit, all step statuses are equal in the replays, and failed requests and paper texts are the same on both sides in the other 12.
- Consequence: the noise measured here is that of the model with a shared database cache. Runs with their own cache, or on a day with failing hosts, can differ more. g_18 is one case.

**Limit: the pairs are not 12 separate draws.** BASE and GIVEN of one job share replies (r26 35, r10 3 to 5, r12 6, r11 3). There are 8 fair rows, 7 of them with a gap number.
239 also used the shared reply cache (r10 base: 4 of 4 replies cached, r26: 35 of 39). These are still separate draws from 241.

## 3. Is "used fields differ" a fair measure?
Mostly. I read all 33 kinds of reply.
- dev24_124: the three kinds hold the same 11 steps, one with abbreviations. The measure counts wording there, and against the seed arm.
- The other extraction prompts differ in content: another product, a missing or extra step, an empty side, once no step at all.
- Tool loop: other search words count as a difference. They bring other records, so that is fair, but strict.

| match | default | pinned | + seed | half of default | call |
|---|---|---|---|---|---|
| as written | 69% | 45% | 41% | 34% | no |
| abbreviations merged | 64% | 45% | 36% | 32% | no |
| also only the tool name in the tool loop | 46% | 34% | 29% | 23% | no |
| extraction prompts only, as written (after the fact) | 62% | 30% | 30% | 31% | 5 prompts, so not decided |
| extraction prompts only, merged (after the fact) | 54% | 30% | 22% | 27% | 5 prompts, so not decided |
| tool loop prompts only (after the fact) | 80% | 70% | 60% | 40% | no |

- The call does not change. Redrawing the 8 prompts by chance passes the bar in about 20% of cases (pinned 19%, seed 23%), so the no is likely, not certain.
- Pinning seems to steady extraction and hardly the tool loop, where 76% of the differing steps come from. Not a reason to build: chosen after the result, one provider a prompt.
- Limit: the pinned draws ran back to back. Two real runs lie hours apart, so real shares are more likely higher than lower.

## 4. Draws needed
The formula is right and I get the same numbers (sd 1.35, 29 and 8). As an estimate it is weak: 5 of 11 pairs moved, always by 2 or 3, and 4 of those 5 are r11 and r12 counted twice.

| reading | change of 1 | change of 2 |
|---|---|---|
| 11 pairs as if separate | 29 (15 to 83) | 8 (4 to 21) |
| 7 rows, each once | 25 (11 to 103) | 7 (3 to 26) |
| only rows that move (sd 2.0) | 63 | 16 |

Ranges are 95%, for one row, two-sided 5%, power 80%. Say "about 10 to 100" and "about 3 to 26", not 29 and 8.

**What 3 draws a side can show**
- One row: nothing below a gap change of about 3, or about 4.5 on a row that moves. By ranks alone, 3 against 3 can never be under p = 0.10. A 3 to 0 in one row is what two equal runs gave twice here.
- Several rows judged together (mean change over rows, one number, one test): about 3 rows for a mean change of 2 and 10 for 1, if the sd is 1.35. For rows that move: 6 and 21.
- With redraws from the gaps actually seen, 3 draws a side: 8 rows find a mean change of 1 in about 55% of cases and of 2 in about 95%; 12 rows find a 1 in about 75%.
- One draw a side: 12 rows find a mean change of 1 in about 25% to 35% of cases, of 2 in about 75% to 90%.
- So the next paper test: 8 to 12 rows, 3 draws a side, one mark on the mean over rows, no verdict per row. It can show a mean gap change of about 2 and not reliably 1.
- Take rows whose gap today is 2 or more. A row at 0 or 1 cannot improve and only dilutes the mean.
- Solid steps (sd 1.13): about 7 rows at 3 draws for a change of 1. Labelled right steps gained and lost say more a row than the gap, which jumps.

## 5. The 29 differing solid steps, all labelled
Same 29 by my own match (KEGG, ChEBI or name; sides unordered). KEGG records from cache only (`rec.py`); known list of the row (`why.py`).

| no. | row, side | step | record | label |
|---|---|---|---|---|
| 1, 8 | r11 B, twice | geranylgeranyl-PP -> phytyl-PP | R02063, "three-step reaction" of the next three | repeat (sum of 2 to 4) |
| 2, 9 | r11 B | geranylgeranyl-PP -> dihydro form | R08754; known step 0 | right |
| 3, 10 | r11 B | dihydro -> tetrahydro form | R08755; known step 1 | right |
| 4, 11 | r11 B | tetrahydro form -> phytyl-PP | R08756; known step 2 | right |
| 5, 14 | r12 B | ureidoglycolate + NAD+ -> oxalurate | R02935, RHEA:15329; known step 3 | right, dashed on the other side |
| 6 | r12 B | oxalurate + phosphate -> carbamoyl-P + oxamate | RHEA:22984; known step 5 | right |
| 7 | r11 A | phylloquinone + NADH -> phylloquinol | R03816, map 00130 | right, dashed on the other side |
| 12 | r12 A | ureidoglycolate -> urea + glyoxylate | R00776, RHEA:11304 | real, other branch (glyoxylate, not the anaerobic oxamate one) |
| 13 | r12 B | glyoxylate -> tartronate semialdehyde | R00013, map 00630 | real but another pathway |
| 15 | dev24 A | nicotinate adenine dinucleotide -> NAD+ | R00189, R00257, map 00760; known step 3 | right |
| 16 | dev24 A | nicotinamide riboside -> nicotinamide | R01273, map 00760; known step 13 | right, dashed on the other side |
| 17 | dev24 B | NAD+ -> NMN + AMP | R00103, map 00760 | right |
| 18 | fresh24 A | phosphatidate + CTP -> CDP-diacylglycerol | R01799, map 00564; known step 1 | right, dashed on the other side |
| 19 | fresh24 A | diacylglycerol + ATP -> phosphatidate | R02240, map 00564; known step 9 | right |
| 20 | fresh24 B | lysoPC + acyl-CoA -> PC | R01318, map 00564 | right |
| 21 | fresh24 B | lysoPE + acyl-CoA -> PE | RHEA:32995 as cited by the run, KEGG not checked | right |
| 22 | pb36_6 A | carbamoyl aspartate -> dihydroorotate | R01993 is solid in both runs | repeat |
| 23, 26 | pb36_6 A, B | carbamoyl-P + aspartate -> carbamoyl aspartate | R01397 solid in both runs | repeat, one step written two ways |
| 24, 25 | pb36_6 A | dihydroorotate + a quinone, + ubiquinone-10 | R01868 is solid in both runs | repeat |
| 27, 28 | pb36_6 B | aminoisobutyrate -> methylmalonate semialdehyde -> propanoyl-CoA | R02050, R00922, map 00280 only | real but another pathway |
| 29 | g_20 B | indoleacetonitrile -> indoleacetate | R03093, map 00380 (tryptophan metabolism, not its synthesis) | real but another pathway |

| label | of 29 | counted once a row (24) |
|---|---|---|
| right | 17 | 13 |
| - and not on the other side at all | 12 | 9 |
| - and dashed on the other side | 5 | 4 |
| repeat | 7 | 6 |
| real but another pathway or branch | 5 | 5 |
| wrong or unclear | 0 | 0 |

**Do runs differ mostly by right steps found once?** By right steps, yes: 17 of 29 (59%). Right steps the other run did not have at all: 12 of 29 (41%), or 9 of 24. Repeats and side pathways make 12 of 29. No wrong step.
This fits job 233. All labels are mine (AI-made).

## Findings by severity
Blocking a merge: none, no code changed.
1. RESULT.md, "Fair pairs" and "Check on the replay": g_18 is unfair and the reason given for the miss is wrong. Fix: 12 pairs, name the HTTP 500.
2. RESULT.md, "Same database question, other answer: 0": cannot fail, one shared folder. Fix: say so, and give the prompt keys and equal statuses as the evidence.
3. RESULT.md, "Size of chance": give the range beside 29 and 8.

## What the report left out
The one shared http folder; the HTTP 500 and the shorter text; that "first used" often changes nothing later (dev24_124, pb36_6 and g_20 keep the same papers); the range of the draw estimate; labels (it says so).

## Not proven
- Four of the five gap moves are 239 higher than 241 (r11 and r12, both arms). That can be chance (1 in 8 for one direction).
- Whether pinning would steady extraction alone.

## Not checked
- I did not rerun a replay. The step that would have set it up was refused by the permission check, and I did not go round it. I used the coder's 26 replays and tested them against the caches and the saved runs.
- The exact link of each step to the tool loop (22 of 29 is the coder's count). RHEA:32995 was not read. No live call, no KEGG request.

## Size and rules
Lines added and removed: 0 and 0, `t2pw_slim/` and `tests/`. Worktree at cb5d9c7f, untouched. Unit tests: 696 passed, 0 survivors. JOB.md with the step 4 marks was written before the draw (23:38:18, first call after that; draw.py 23:36, unchanged).

## For the product owner
Whether 8 to 12 rows times 3 draws times 2 sides (48 to 72 runs) is worth the money for the next paper test. At fewer runs it can only show a large effect.
