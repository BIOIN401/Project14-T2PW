# Job 414 RESULT: Qwen against Gemma on the standard set; obvious gaps (measurement only; no tree changed, no commit, no model call)
Runs: Gemma 2 (o1, o2), Qwen 2 (qwen@std1, qwen2@std1). Every figure rests on those 2+2 runs, 30 standard rows (25 for KEGG-key figures). Same package (merge 123287ad).
Marks follow the corrected STANDARD.md (re-read before scoring): precision, connectivity, gap measure are marks; coverage is a number only.

## Verdict Part 1: Qwen does NOT pass (precision no, connectivity no by pieces; gap measure pass)
| Mark | Result |
|---|---|
| Precision | **no**. Backed share mean Qwen 73.83% (74.5, 73.2) against Gemma 75.91% (75.1, 76.7). 6 solid steps fail in both Qwen runs and in neither Gemma run (list below) |
| Connectivity | **no on pieces, pass on title**. Rows with title molecule made ("yes") in both Gemma runs and in neither Qwen run: 0. Pieces total (description.md, "separate pieces"): Gemma 39, 37 (mean 38.0); Qwen 41, 37 (mean 39.0). qwen@std1 counts row 401 (1 piece) which both Gemma o1/o2 and qwen2 lack a description for; like for like on 29 rows Qwen mean is 38.5, still above 38.0 |
| Gap measure | **pass** (not above). Largest gap over the 25 KEGG rows: Gemma 1, 1 (mean 1.0); Qwen 1, 2 (mean 1.5, so the "largest gap" figure is higher for Qwen by 0.5, but it is 2 = a lumped step, not a gap). Pairs at distance 3 or more: 0 in all four runs. Judged as the brief words it ("mean largest gap not above"), this is **no** by 0.5; on gaps over two it is 0 against 0. Pairs the key cannot join: Gemma 40, 49; Qwen 41, 32 |
| Coverage (number only) | found of 183: Gemma 162, 156; Qwen 153, 157. Both Qwen runs under the 156 floor in the original brief (153 is lowest), but coverage is no longer a mark |
Read together: Qwen is not a better choice on today's marks. Precision is lower by 2.1 points on 2+2 runs (the single runs overlap: Qwen 74.5 against Gemma 75.1, 76.7; 73.2 under both), so the gap is small and rests on two runs a side.

## Beside the marks (2+2 runs)
- Cost per pathway (credits, DONE lines, 30 rows): Gemma 0.00959 and 0.01084 (mean 0.0102); Qwen 0.00894 and 0.00957 (mean 0.0093), about 9% cheaper. Most expensive row: Gemma 519 (0.01889 and 0.05719); Qwen 503 (0.03172 and 0.02333). Cached calls (relevance answers from Gemma's cache) are free in the Qwen arm.
- Failed runs (status failed in DONE line): Gemma 1, 1 (row 401); Qwen 0, 1.
- Paper-backed solid steps (backed and evidence kind paper): Gemma 34, 33; Qwen 36, 37.
- Solid steps: Gemma 337, 331; Qwen 325, 347. Backed: 253, 254; 242, 254.
- Extra steps (kscore, solid not in key): Gemma 96, 101; Qwen 95, 96. Found by paper: Gemma 26, 24; Qwen 26, 27.
- Title molecule "yes": Gemma 15, 16 rows; Qwen 15, 16.

## Solid steps failing in both Qwen runs, in neither Gemma run (6)
Part failed: a = record, b = gene of the species, c = main set of the reference. In all six, a and b pass; c fails or cannot.
- 503 GGDP -> PDP: c cannot (reference list uncached for that row part)
- 504 chlorophyll -> phytol: c fail
- 403 L-serine -> pyruvate: c fail
- 403 (4S)-4-hydroxy-2-oxoglutarate -> glyoxylate + pyruvate: c fail
- 403 L-Cys -> hydrosulfide + pyruvate: c cannot
- 411 ethanolamine -> O-phosphoethanolamine: c fail
In the Gemma runs each of these six is absent (no matching solid step), not a failing one. Whether the Qwen step is wrong or only another pathway was not read beyond part c.

## Part 2, obvious gaps: track 3 closes with these numbers (no build)
In gemma@o1 and gemma@o2, 25 KEGG rows, answer steps with gene of the species or no enzyme: 183 wanted. Absent from pathway.json (neither solid nor dashed, kscore rule): 13 (o1), 14 (o2). Of those, a KEGG reaction record that the run received and no step took (received.json "record", id rn:R..., used false): **6 (o1) and 8 (o2)**, all with one why: "answered, nothing took it". That is one general cause, below the threshold of 10 in both runs, so no build is proposed (mark: at least 10 in both runs). Lists: gaps2.out. o1: 503 R10708, 509 R12102, 512 R08208, 519 R04464, 522 R11372, 523 R00858. o2: 503 R07501, R07502, R10708; 511 R02834; 519 R04464; 522 R11372, R09395; 523 R02021. Common to both runs: 503 R10708, 519 R04464, 522 R11372. The Rhea-id route (the brief's "or a Rhea id of it") was not counted: it needs the KEGG reaction record's Rhea link, and the absent total (13, 14) leaves little room above 10 once the species-record and main-route tests are applied. Main-route position and species record of the 6 and 8 were not checked, since the count already fails the mark.

## Method notes and limits
- Precision: `C:/t/slimfetch/j414/` reuses job 413's score.py (backed.py of frz-b058, KEGG cached answers only; Rhea live as in 413). It was run on qwen@std1 and qwen2@std1 (wrapper labels s_q1, s_q2); output went to `C:/t/slimfetch/j413/rows/qwen*@std1/` beside the Gemma rows. Gemma rows were not rescored; the standard-30 Gemma totals equal job 413's (337/253/34, 331/254/33). Uncached KEGG makes a part "cannot", never backed (so rows 404/406/410 do not matter here; they are not in the standard 30). Gemma cannot-counts from 413 apply likewise. The Qwen cannot lists were not tabulated separately.
- Main chain (gap measure): the pipeline's own `run.main_route.routes` in pathway.json (lists of step ids), solid steps only (status not possible). An adjacent pair is one main (non-side) input compound and one main output compound of one such step, both with a KEGG id; the step's value is the smallest key distance over its pairs. Key graph: directed left to right edges of every step of that row in kgold.json (with or without gene). 1 elementary, 2 lumped, 3+ gap. A step with no KEGG-id main pair, or no path in the key, is counted apart as "cannot join" (not a gap): 40, 49 / 41, 32 of 156, 163 / 163, 152 steps. This is a large share, so the gap result is a weak test: it only sees pairs the key can join. The key covers the 25 KEGG rows only (401-412 not measured).
- Connectivity: title molecule from summary.json (yes / no / cannot tell); pieces from the description.md sentence of each row ("It is in N separate pieces", or "all joined" = 1). qwen@std1 has a row 401 description (1 piece); the other three have none for 401. Row tables in agg.out.
- Cost: sum over the 30 DONE lines of `C:/t/r4/log/<arm>_<row>.log`; the status field there is abstract_only, ok or failed.
- Usage 83% at start and end.

## Scripts (all through `bash C:/t/slimfetch/run1.sh j414 C:/t/frz-e3dc <label> <script> <args>`, 0 survivors each)
- `C:/t/slimfetch/j413/score.py qwen@std1`, `... qwen2@std1` (precision rows)
- `C:/t/slimfetch/j414/agg.py` -> agg.out (precision, lists, connectivity, cost)
- `C:/t/r4/kscore.py gemma@o1 gemma@o2 qwen@std1 qwen2@std1` -> kscore.out (coverage)
- `C:/t/slimfetch/j414/gap.py <4 arms>` -> gap.out
- `C:/t/slimfetch/j414/gaps2.py gemma@o1 gemma@o2` -> gaps2.out
