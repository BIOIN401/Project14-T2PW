# Verdict on job 410 (measurement): APPROVE WITH CONDITIONS

Reviewer: Opus, read only, 2026-12-31. Own scripts: `C:/t/slimfetch/j410rev/rev.py`, `rev2.py`, `rev3.py`, each run through
`run1.sh` on `C:/t/frz-e3dc`, exit 0, 0 surviving processes. No model call, no request, no tree change. Usage 79%.

## Expected before reading RESULT.md
- A: pass rule must be `states_steps and organism_score > 0` (search.py line 283). Risk: a different set than the 1,182, or a changed prompt or model.
- B: risk that ChEBI ids in the file and in pathway.json are written in different forms (charge states), so exact matching undercounts. Risk of hub pairs inflating paper counts. Risk that "distinct" totals are per-row sums.
- C: risk of hub queries, of the pathway name in a query, of the two caps (25 steps per row, 25 hits per query).

## 1. Every number recomputed (own script, saved files only)
| Claim in RESULT.md | Mine | Note |
|---|---|---|
| 1,182 not judged, all answered | 1,182 lines, 1,182 distinct (row, pmid), same set as received.json "not judged" | ok |
| A pass 89, free 46, 17 rows | 89, 46, 17 | ok. 88 distinct PMIDs pass, 45 pass free (one PMID in two rows) |
| A states but other organism 37 | 37 | ok. 2 of the 89 pass on organism score 0.5 (unknown) |
| B 108 of 570 steps (18.9%) | 108 of 570 = 0.1895 | ok |
| B 1,904 PMIDs, 1,901 new, 615 new free, 26 species, 20 rows | same | these are per-row sums, see condition 2 |
| B score >= 0.5: 108 steps | 108 | ok; 174,211 of 175,726 records score >= 0.5 |
| C 354 of 570 steps (62%), 417 queried | 354, 0.6211 | ok |
| C 6,101 PMIDs, 5,945 new, 262 species, 30 rows | same | per-row sums |
| C 815 queries, 0 errors, 301 over 25 hits | 815 expected keys, all present, query text identical to my rebuild, 0 errors, 301 | ok |

Number I could not reproduce: none.

## 2. Definitions against the brief
- Database steps: KEGG or Rhea db evidence, scope not neighbour: matches the brief as written. 26 further non-neighbour steps carry only PlantCyc, Reactome or Plant Reactome db evidence and are left out. The coder says so. Literal reading; adding them would lower the B share further.
- Side compounds left out by the `side` flag. The package's `is_currency` flags 0 of the main molecules, so no water, ATP, CO2 or NAD got in.
- New to us: per row against that row's search.json candidates. ok.
- Non_conversion rows left out (358 rows), header row skipped. md5 matches the brief.
- BODY queries: 0 name the pathway, all carry OPEN_ACCESS:y. C new PMIDs whose Europe PMC record says not free: 0.
- A: `search.judge` imported from the frozen tree unchanged, prompt from the tree, model google/gemma-4-31b-it (same as the run's summary.json), temperature 0 (the config default). Saved abstracts are at most 6,914 chars and judge cuts at 6,000, as in the run. Pass rule is find_papers' rule.

## 3. Counting faults
- "Distinct PMIDs" in RESULT.md are sums of per-row distinct sets (the coder writes "per row summed", but the label says distinct). Distinct across rows: B 1,157 PMIDs, 1,157 new, 340 new free; C 5,343 PMIDs, 5,206 new. No mark changes (B fails on the step share; C and B paper parts clear 30 over 8 rows either way).
- C caps: 133 steps not queried (25 per row) stay in the 570 denominator, and only 25 of up to 137,619 hits are read per query. Both bias the counts down, not up. The C mark passes despite them.
- C used only the first main left and first main right name and the first enzyme name. The brief does not say which; noted.

## 4. The marks
- A: 46 free over 17 rows against 30 over 8: pass as written. Of the 46, 30 are isOpenAccess Y and 16 are inPMC or PMCID only. The package's own rank_key treats "in PMC" as not enough to read. Under OA Y only, A sits exactly on 30. Row 403 gives 10 of the 46.
- B: 18.9% against 20%, denominator 570 = all database steps as the brief defines them. Read correctly, no loosening. The 20.6% over steps with ids is shown beside it, not used for the mark. But see condition 1.
- C: 62% and 5,945 new over 30 rows: pass as written.

## Condition 1 (blocks using B's "no" as a drop decision)
The B "no" rests on exact ChEBI id matching, and the two sources write ids in different forms. Traced case: row 403 pathway.json has acetyl-CoA CHEBI:15351 and malonyl-CoA CHEBI:15531 (neutral forms); the BioREx file writes acetyl-CoA only as CHEBI:57288 (1,254 records) and malonyl-CoA only as CHEBI:57384 (392 records), the charged forms Rhea uses. `rev3.py`: beyond the 108 steps matched by id, 119 more steps match a BioREx record by the exact lower-case name pair (for example 403 r26 acetyl-CoA to malonyl-CoA, 132 PMIDs). That would be 227 of 570 = 39.8%. This is an indicator only: name pairs can include generic ones (403 r31 NDP / nucleoside triphosphate). RESULT.md states "no parent or tautomer mapping" but does not test what it costs, and the brief asked how ids were normalised.
Smallest fix: record B as "no under exact id matching; id forms differ"; before B is dropped, recount once with a ChEBI conjugate acid/base mapping (ChEBI's own relation, no word list). Whether that recount is allowed under the fixed mark is the product owner's call.

## Condition 2 (note, record only)
Write the cross-row distinct totals beside the per-row sums in any summary that carries these counts.

## 5. What the counts cannot say
- No A, B or C paper is shown to state its step. A pass is the abstract judge's yes; B is a sentence-level relation from an NLP model, not checked here; C is two names somewhere in a body.
- Common metabolites drive the paper counts, though none is a currency molecule by `is_currency`. B: the top 10 matched pairs (ethanol / acetaldehyde, oxaloacetate / pyruvate, glutamate / 2-oxoglutarate) give 52.7% of 2,325 PMID links. C: 84 of 815 queries have over 1,000 hits and fill 2,013 of 9,233 PMID slots; 19 of the 354 hit steps are hit only by such queries; 278 of 354 have at least one hit query with 100 hits or fewer.
- Species named: B 26 and C 262 are text matches of the binomial in title or abstract, not organism checks.

## What RESULT.md left out
Cross-row distinct counts; the cost of exact id matching (the 119 name-pair steps); the A split of 30 OA Y and 16 in-PMC-only; how much of B and C comes from a few common pairs (it says so for B in one line, not measured); the 26 other-database steps by count (it names the rule, not the number).

## Not checked
Europe PMC flags were read from flags.jsonl, not re-fetched. BioREx sentences not read. No ChEBI ontology lookup was made, so the 39.8% is not a count.

## Product owner
Whether B may be recounted with a conjugate acid/base id mapping after the result is seen, or stays "no" under the mark as written.
