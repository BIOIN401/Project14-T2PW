# Job 434: is our search the short fall? (count only, no slim edit, no model call, no KEGG)

## Answer
For the name search (set 1), ranking is not the short fall. Today, live, 0 of the 28 right papers are inside the judged 30; 25 of 28 are not returned by any of the saved queries at all, and the 3 that a
relevance sort brings back are 2 rows inside the cut (rows 29, 39), 1 outside (row 37, rank 118). No change reaches the mark of 5 more rows. The cause is the query: the pathway name (or the target and frame
names) has to be in the title or abstract, and the right paper uses other words, or the query matches 2,000 to 68,000 papers and the right one sits deeper than 500.
For the gap search (set 2), the best change is to stop asking the organism as a required term: run the species query and the any-species query together, species papers first (variant d). It puts a right paper
inside the judged 5 for 24 of 45 breaks against 14 today, and pushes none out. But today's fallback (any species, when the run's species gives no passing paper) already gets 23 of 45 alone, so d only gains
what the fallback gives when the model passes nothing in the first batch. I cannot tell that without a model call. Against "fallback always fires" d adds 0 breaks; against "never fires" it adds 10 (6 of 32 pairs).
Searching the body text (c, f) adds papers the abstract rule does not accept: 59 body-only papers enter the cut, and by their titles about 10 look like papers on the step, the rest look wrong or off the step (AI look). It pushes out right papers when it is merged and sorted (c: 8 breaks lose one).
Also 14 of 32 pairs (21 of 45 breaks) have no right paper in anything I collected, whatever the order: the molecule names are long IUPAC-like names, abbreviations or run-made names.
Search ordering moves right papers up by little: a (relevance) 0 breaks in set 2, 2 rows in set 1; b (source rank) loses right papers.

## What I ran
Live PubMed esearch and Europe PMC search through slim's `net.fetcher` and `config.load` (env file passed by path, not opened), private cache `C:/t/slimfetch/j434/cache`.
Requests made: 568 by my count of cache files (cap 600): set 2 collection 205, set 1 phase 1 (today's queries plus PubMed relevance) 207, set 1 phase 2 (same queries without the organism clause) 138, depth probe 18. No refusal.
PIDs: every script ran through bounded_run.py with `--cwd C:/t/slimfetch/j434`; each report says FINAL SURVIVING COUNT 0. No other process started.
Scripts (all in C:/t/slimfetch/j434/): enum_breaks.py, q434.py, collect2.py, analyze2.py, summ2.py, view2.py, collect1.py, analyze1.py, depth1.py, chk_order.py, gen_md.py, run.sh. Outputs: breaks.json, set2_raw.json, set2_table.json, set1_raw.json, set1_table.json, depth1.json, tables.md, set2_pairs.txt, logs/.

## Facts checked about today's code
- PubMed esearch sends no sort. Of 39 saved-and-live lists with more than 3 ids, 35 are in strictly descending PMID order (newest first); the default and relevance lists share on average 21 percent of ids.
- Europe PMC: today's request sends no sort parameter. I did not test another order; I take its default to be its relevance order (not verified here).
- The name search `find_papers` does not re-sort the candidates before the cut of 30 (dedupe order: Europe PMC, PubMed, target, frame; up to 8 reviews first when a frame is given). So change (b) does not apply to set 1 in the run; it applies to the loop's `pubmed_search` and to `search_free` (set 2). OpenAlex was not queried (the brief names PubMed and Europe PMC), so today's live lists lack its papers.

## Set 1: name search, job 237's 28 rows with a right paper (tables.md lists every row)
Right paper = job 237's list (PMIDs in its right.json). Rank = position of the best one in the candidate list under the variant. The hold rows were not touched (no row name matches the hold list).
| | right paper in the judged 30 | returned at all |
|---|---|---|
| today, live | 0 of 28 | 0 |
| saved run of job 237 | 0 | 1 (row 37, rank 92) |
| a: PubMed sort=relevance | 2 (rows 29 at 5, 39 at 30) | 3 (row 37 at 118) |
| d: organism not required (today's list, then the same queries without the clause) | 0 | 0 |
| a and d (relevance for today's part) | 2 | 3 |
| loop stand-in, cut 8: today, b, a, a+b | 0, 0, 0, 0 | 0 |
Rows with zero candidates today: 7 of 28; with zero even without the organism clause: 3. Rows lost by any change: 0.
Depth probe (PubMed query that job 237 says matches the right paper, first 500 ids): the query matches 220 to 68,332 papers (above 2,000 in 7 of 9 rows); the right paper is beyond 500 in both orders in 5 rows; in default order it is at 78 (row 9) and 295 (row 39), in relevance order at 28, 4, 183 and 18 (rows 9, 29, 37, 39). Order matters only where the query is narrow.
Wrong-looking papers let in: none to count, since d adds no candidate that is a right paper and the a lists hold only PMIDs in my run (no titles for PubMed-only ids). Not judged.

## Set 2: gap search, 45 dashed-step breaks of B2 (b1 9, b2 7, w1 15, w2 14) in 32 distinct molecule pairs
The one no_step break (w2) has no pair to search and is not counted. Breaks are from job 433's B2 outputs with the counting of count432.mol_breaks (same 45); the two molecules are the ones the dashed step joins across two pieces (enum_breaks.py).
Queries: exactly `gap_papers._queries(a, b, enzyme, organism)`, Europe PMC 25 and PubMed esearch 25, today's cut: sort by full text then number of sources, first 5. Run `known` papers were not excluded (not available).
Right paper, script rule R1 (independent of the variants): title plus abstract name both molecules (its name or first 6 synonyms, stereo prefixes dropped, whole tokens) and a general enzyme or conversion word. Body rule R2 = R1 or in the first 100 Europe PMC full-text hits for both names: this is circular for the body variants and is shown only as a second column. Both are script rules, not reading.
Right paper inside the judged 5 (R1); weighted = counting each break, unique = counting each molecule pair once:
| variant | weighted of 45 | unique of 32 | right paper pushed out of today's cut (breaks) |
|---|---|---|---|
| today, species query | 14 | 12 | |
| today, any-species query alone (the fallback) | 23 | 17 | 10 |
| upper baseline: species cut or any-species cut | 24 | 18 | |
| a: PubMed sort=relevance | 14 | 12 | 4 (no net change) |
| b: source rank, full text breaks ties | 13 | 11 | 8 |
| c: body-text query added and merged, today's sort | 12 | 10 | 8 |
| f: body hits added after all the title and abstract hits | 14 | 12 | 0 |
| d: organism as rank, not required (species first, then any species) | 24 | 18 | 0 |
| a+b 13, a+c 12, a+d 24, b+c 13, b+d 23, c+d 17 (weighted) | | | |
Under R2 (circular for c and f): today 15, c 29, f 29, d 25.
Not-right papers (not R2) inside the cut, summed over 45 breaks: today 13, a 13, b 18, c 7, d 33, f 13.
Causes behind the 21 of 45 breaks with no right paper anywhere: the species batch returns no candidate for 30 of 45 breaks (19 of 32 pairs), the any-species batch none for 19 (12 pairs); 14 pairs have no R1 paper in any list.
Titles of the 59 body-only papers that c puts in the cut (short AI look, in set2_pairs.txt with the per-pair ranks): about 10 look like papers on the step or the pathway's enzyme (violacein, F420, prodigiosin, phytosterol reviews), the rest are on another subject (signalling, engineering, genome papers, immunology). Wrong-looking papers are therefore most of what body search adds.

## Pass mark (fixed before): alone, at least 5 more rows of set 1 or 10 more breaks of set 2, and no right paper of today pushed out
- a (sort=relevance): set 1 +2 rows, set 2 +0. Fails.
- b: set 1 +0, set 2 -1 and pushes out right papers in 8 breaks. Fails.
- c (body text, merged): set 2 -2, pushes out 8. Fails. f (body text, appended): +0 under R1. Fails.
- d (organism as rank): set 2 +10 weighted (+6 unique) against today's species batch, pushes out none. Passes the mark as written, but the same 10 are what the existing any-species fallback gives (fallback alone 23, both 24), so the real gain is between 0 and 10 depending on how often the model passes nothing in the species batch. Not measurable without a model call. It also adds 20 not-right papers to the cuts (13 to 33).
Fewest lines for d (no code written): in `search.search_free`, take a list of (Europe PMC query, PubMed term) pairs in rank order and dedupe them in that order before the existing sort (about +6, -3); in `gap_papers._find`, replace the `for same_run in (True, False)` loop and its second search by one call with both pairs and drop the `MAX_BATCHES` count for it (about +4, -10). Roughly 10 added, 13 removed, two files. The `same` flag for a paper's species then comes from `organism_score` as today.
Nothing in set 1 passes; I would not build anything for the name search from this count.

## Dead ends and limits
- The Europe PMC verification query by EXT_ID and the local R1 rule miss names the paper writes in another way (BH4 for BH(4)). R1 is strict on names, so counts of right papers are low for abbreviation pairs. It is the same for every variant.
- Body hits cannot be judged without their text. I did not fetch full texts (requests were spent on the depth probe). A step-level check of body-only papers (names, enzyme word and both molecules in one passage) was not done.
- The LLM relevance gate of the gap search and the fallback trigger were not modelled. The cap of 3 gaps and 3 batches was not applied. Other species' batch for (c) was not run.
- Set 1 candidate lists are PMIDs for PubMed hits (no efetch), so the review-first step uses Europe PMC's review flag plus the PubMed review query hits; OpenAlex absent.
- Job 237's 28 rows and right papers are taken as given (PathBank, Reactome, UniProt, Rhea records by its reading, AI-made). Some right papers may not name the molecules; R1 was not applied to set 1.
- count432.py was imported from C:/t/slimfetch/j433 (read only; Python may have refreshed its __pycache__ there).
