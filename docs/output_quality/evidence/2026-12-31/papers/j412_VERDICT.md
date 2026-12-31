# Review of job 412, 2026-12-31 (reviewer: Opus, read only)

## Part 1: S1
37 of 40 yes. Mark 32. **PASS.**
Read one by one with the full reaction from the saved pathway.json (show40.py, names40.py in this folder). Unclear counts as no.

| # | row | step | verdict | reason (own words) |
|---|---|---|---|---|
| 0 | 509 | r12 CBDA to CBD | yes | says heat turns acid forms neutral, and CBDA likely became CBD in vivo |
| 1 | 525 | r3 KDPG cleavage | yes | Eda cleaves KDPG to GAP and pyruvate |
| 2 | 503 | r3 GGDP to PDP | yes | GGR reduces GGDP to PDP |
| 3 | 506 | r11 indole + serine to Trp | **no** | short fragment, serine and Trp only, indole never named (one-substrate touch) |
| 4 | 508 | r8 | yes | DRR reduces dehydroreticuline to (R)-reticuline |
| 5 | 508 | r9 | yes | SalSyn turns (R)-reticuline into salutaridine |
| 6 | 511 | r5 | yes | HSD3B2 turns pregnenolone into progesterone |
| 7 | 508 | r7 | yes | DRS oxidises (S)-reticuline to dehydroreticuline |
| 8 | 516 | r16 | yes | EctD turns ectoine into hydroxyectoine (2-OG not named, main change stated) |
| 9 | 523 | r27 | yes | APS kinase phosphorylates APS to PAPS |
| 10 | 514 | r20 | yes | tripeptide cyclised to isopenicillin N |
| 11 | 514 | r26 | yes | DAOC then DAC by the expandase/hydroxylase |
| 12 | 403 | r4 | yes | MCS turns malonate into malonyl-CoA |
| 13 | 503 | r7 | yes | TAT transaminates tyrosine to HPP |
| 14 | 520 | r1 | yes | EgtD methylates histidine to hercynine |
| 15 | 508 | r25 | yes | NISO isomerises neomorphinone to morphinone |
| 16 | 514 | r5 | yes | DAOC synthase turns penicillin N into DAOC |
| 17 | 514 | r6 | yes | the same enzyme hydroxylates DAOC to DAC |
| 18 | 509 | r7 | yes | CBCAS turns CBGA into CBCA |
| 19 | 516 | r16 | yes | EctD, ectoine to hydroxyectoine |
| 20 | 509 | r12 | yes | short fragment, but it states CBDA into CBD |
| 21 | 525 | r8 | yes | GnuK phosphorylates gluconate to 6-PG |
| 22 | 514 | r18 | yes | ACVS joins the three amino acids into ACV (only valine named, conversion stated) |
| 23 | 514 | r20 | yes | IPNS cyclises ACV to IPN |
| 24 | 514 | r6 | yes | DAOC then DAC |
| 25 | 511 | r8 | yes | 11-hydroxylase turns 11-deoxycortisol into cortisol |
| 26 | 514 | r18 | **no** | names only the product tripeptide; the left match is the word valine inside the product name (one-substrate touch) |
| 27 | 508 | r11 | yes | oripavine formed by 3-O-demethylation of thebaine |
| 28 | 523 | r8 | yes | sulfite reductase reduces sulfite to sulfide |
| 29 | 522 | r22 | **no** | cysteine desulfurase and persulfide, not cysteine turned into sulfide (both names present, the model's yes is wrong) |
| 30 | 525 | r2 | yes | Edd turns 6-PG into KDPG |
| 31 | 518 | r10 | yes | PigC condenses MAP and MBC to prodigiosin |
| 32 | 514 | r7 | yes | DAC acetylated to cephalosporin C |
| 33 | 508 | r10 | yes | COR reduces codeinone to codeine |
| 34 | 511 | r6 | yes | CYP17A1 hydroxylates progesterone to 17-OHP |
| 35 | 514 | r4 | yes | IPN isomerised to penicillin N |
| 36 | 514 | r5 | yes | penicillin N to DAOC |
| 37 | 523 | r14 | yes | PAPS reduced to sulfite |
| 38 | 403 | r6 | yes | MCR, 3-oxopropanoate and malonyl-CoA both ways |
| 39 | 515 | r13 | yes | AflM turns versicolorin A into demethylsterigmatocystin |

Of the 3 no's: 2 from the coder's named cause (check.touched passes a multi-substrate step on one substrate name: #3, #26), 1 from the model's yes being wrong when the touch was fair (#29).
The coder's suggested stricter touch would cost more than it saves. 8 of the 40 are multi-input steps where only one input is named (#3, 8, 11, 13, 22, 25, 26, 31). 6 of those are right. Requiring every main input would drop 6 right steps to remove 2 wrong ones. Do not tighten.
Sample caveat: the 40 cluster on a few rich paragraphs. Row 514 gives 11 of 40, and PMID 32351700 alone gives 6. So the precision rests on few papers.

## Part 2: the diff
**APPROVE WITH CONDITIONS.**

Checked and holding:
- Rules: no names, ids or word lists added. The prompt is general. No mocks. Files: check.py 141, search.py 368, received.py 176, all under 400. No env read and no t2pw import (git grep). Only the brief's files changed. No scratch path in the package.
- The body query never names the pathway. Its form is the same as job 410 c.py (pair and enzyme forms, pageSize 25, lite), and by_ids matches common.py (EXT_ID batches of 100, core). Fetch cap 12 holds (order[:FETCH_CAP]). The limit of 3 stays. Species comes first in the pick. received.json records every fetch with its reason, the scores, accepted steps, fetches not made, extra judged and failed body searches.
- Paper choice is decided in one place for find_papers, select() calling check.pick. search_free (gap and kegg papers) is an older, separate search and is unchanged. No second decider was added.
- common.J pointing at j410: scratch only. The package is untouched (git grep finds no j410 or slimfetch path).
- Unit tests, my run: 809 passed, exit 0, FINAL SURVIVING COUNT 0.
- Lines (git diff --numstat a6dd053f..5292c52c): t2pw_slim +236/-16 (prompt included), tests +43/-0. The coder said 237/17, and the review brief's "43/4" means 43 lines and 4 tests. Removable: best_paragraphs (one line, could be inlined). Nothing else is spare.

Findings (none block):
1. Condition. check.py pick docstring against code, about line 125 (`keep = sorted(... -c.checked, -c.plain, rank ...)`). The docstring says a paper with no step stated keeps today's place. In the code, a full-text paper the model rejected (checked 0, plain > 0) still moves ahead of today's order. Saved case: row 522, where 30097104 (plain 2, checked 0) displaced today's first paper 23201473, which backed possible steps r1 and r2. The brief says both "checked, then plain" and "no step stated falls back to today's order". Smallest fix: sort key `-c.checked, -(c.plain if c.checked else 0)`, or fix the docstring. This is for the PO.
2. Condition. Silent model failure. check.py _ask returns [] on LLMError and on an unreadable reply, with no record. received.json then shows "checked score 0", which reads the same as "the model said no", and the choice falls back to plain order unseen. Fix: about 2 lines, add the PMID to rec["check_failed"] and print it in check_rows.
3. Note, the coder's question on the 4 rows (401, 408, 412, 510). Yes, it is a deviation: brief step 2 says "relevance passes first", which implies papers that did not pass may also be fetched. Only `passed` reaches pick. Fix, about 3 lines in select and pick: pool = passed + body-hit candidates with organism_score > 0, with `c not in passed` as the first fetch-order key. Open question for the PO: may a relevance-no paper be among the 3 read? Nothing is lost either way, since today those rows read nothing.
4. Note, method. Step 3 scored steps from the saved pathway.json, not the frame the code gets live. scout builds a fresh Pathway (reactome.py:345), and frame compounds take KEGG's first name (kegg.py, the part() names). Many sample touches matched through names the run's own paper extraction gave (CBDA, ACV, APS, PAPS, HPP, GGDP, KDPG). Live touches and S2 may therefore be lower than step 3 shows. The coder noted the pathway.json source, but not that the names partly come from today's papers. Step 4 measures the real path.
5. Note. Junk enzyme queries: when the enzyme name is "unknown" (row 509) or a phrase (row 514 r4), the enzyme query is still sent. That wastes one request and adds noisy hits to the fetch order. Optional fix: skip the enzyme form when the name has no letters beyond a stop word. This is not needed.
6. Note, failure paths (fail.py, run through the wrapper). An empty pathway gives no steps and today's path. An empty text gives (0, []). Names written another way miss: Greek beta for "beta", a U+2010 hyphen, "malonate-semialdehyde" against a space, and a sentence broken across PDF lines. All of these lose recall only, never add a wrong step.

## Losses first (today's search-kept papers the checker drops, traced in loss.py)
- Solid steps whose only paper is dropped: 411 r10 (CTP + phosphocholine to CDP-choline). Label right, from the PlantCyc AraCyc record in the run. It stays solid on PlantCyc, KEGG and Rhea, but loses its paper backing. That is -1 paper-backed and 0 solid.
- 508 r13, r14, r16 (their paper 29779229 dropped): the kept 34547292 states all three per the checker, so they are covered. 514 r17 (30092379 dropped): the kept 36011361 states it, so it is covered.
- Possible (dashed, not solid) steps whose only paper is dropped: 31 core and 3 neighbour, on rows 503, 506, 508, 512, 514, 520, 522. They are not in the solid set. Step 4 M3 should count them.

Gains, recounted from step3.jsonl: S2 today 11 of 30, new 16 of 30, matching the report. S3: at most 12 fetches, $0.0775, matching.

## What the report left out
The lost paper backing of 411 r10. The plain-over-today's-order case (row 522). The silent _ask failure. That the stricter touch it proposes would lose 6 right steps for 2 wrong. That pathway.json names partly come from the run's own papers. The 40 cluster on row 514.

## Not checked
No live row and no model call. The rule was not tried on saved runs outside the 30 standard rows (that needs live calls). Paper-text truth beyond the paragraphs shown. Organism of the accepted papers (the S1 question is any organism).

## For the PO
Finding 1: should a rejected full text outrank today's order? Finding 3: may a relevance-no body-search paper be read?
