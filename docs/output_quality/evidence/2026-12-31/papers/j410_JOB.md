# Job 410: how many more good papers could a run find? Three counts, written 2026-12-31 before any run
Measure only. No change to the package, no commit, no merge. Angad's words: "a better way to find and check papers. Count first".
Question (NOW: why are reactions not extracted): the 30 standard rows found 2,028 papers and read 59 (count in C:/t/slimfetch/j410/count0.txt below).
Saved case: gemma@std1 row 503 Tocopherol (Arabidopsis), 4 of 13 KEGG steps found, 0 by a paper; 4 papers read, all abstract only.

Count 0, already done by the main session on `C:/t/r4/out/gemma@std1/runs` (30 received.json, merged code e3dc2e32's parent tree):
read 59 (33 abstract only, 25 PMC, 1 PDF); 56 cited by a step, 31 by a solid step. Not read: 1182 not judged (over the cap of 30 judged),
692 relevance no, 48 relevance yes but another organism, 43 over the limit of 3, 4 no abstract.

## Read first, so nothing refused is rebuilt
- `slim/ERRORS.md` row A217 (grep -n '^| A217 '), `C:/t/slimfetch/j237/RESULT.md` (top 20 lines), `C:/t/slimfetch/j239rev/VERDICT.md` (top 30): the right paper is mostly matched by no query; handing the right paper over, abstract only, changed 3 rows of 10.
- `docs/output_quality/evidence/2026-12-29/FIX_PLAN.md` job 286: 6 papers kept against 3 was a no. The limit stays 3.
- `docs/output_quality/LEDGER.md` row F28: a search by the pathway name in full text picked papers that only mention it. Never search BODY by the pathway name.
- Job 401 of this round (branch slim/fetch-j401, unmerged, dropped): relevance "about" and the name searched by its words. Do not reuse either.
- `slim/t2pw_slim/inputs/search.py` (judge, find_papers, europepmc, rank_key), `prompts/relevance.txt`, `lookup/net.py` (the fetcher).

## Data
Tree: `C:/t/frz-e3dc` (slim/loop e3dc2e32, frozen, read only). Runs: `C:/t/r4/out/gemma@std1/runs/<row>/` for the 30 rows of `C:/t/r4/well.txt` plus 401 403 408 411 412.
Each has search.json (candidates with pmid, title, abstract, full_text, why), received.json, pathway.json.
A row's **database steps**: reactions of pathway.json with any evidence of kind "db" (KEGG or Rhea), confirmed or faded, scope not neighbour. Their molecules are the compounds' ChEBI ids, side compounds left out.
"Free full text": Europe PMC says isOpenAccess Y or inPMC Y, or has a PMCID (one Europe PMC search per PMID batch, `ext_id:` OR-joined, at most 100 per call).
"New to us": PMID not among that row's search.json candidates.

## A. Judge everything
Run today's relevance call (`search.judge`, prompt relevance as it is, Gemma, the package's own llm client from config) on the 1,182 candidates whose why is "not judged: over the cap of papers judged". Their title and abstract are in search.json: no search request.
Count: pass (states steps and right organism, as judge() decides), and of those, free full text. Per row and total. Money stop $0.60 for A.
Mark, fixed now: A is worth taking to D if at least 30 pass with free full text, over at least 8 rows. Otherwise A is "no".

## B. Step index (EnzChemRED / BioREx)
File: BioREx_EnzChemRED_PubMed.tsv, from https://ftp.expasy.org/databases/rhea/nlp/ or https://zenodo.org/records/11067998. The main session checks the licence and writes it below before you start B; if the line says STOP, skip B.
Licence: CC BY 4.0 (Zenodo record 11067998, "Rights"); cite Lai P.-T. et al. 2024, doi 10.1038/s41597-024-03835-7. GO. The FTP site timed out today: use https://zenodo.org/records/11067998/files/BioREx_EnzChemRED_PubMed.tsv?download=1 (56.4 MB, md5 e6e7ab9d612527059d8c2d89c2658f62; check it).
Columns per the README, no header row stated: ChEBI ID 1, name 1, ChEBI ID 2, name 2, relation (Indirect_conversion, Conversion, Non_conversion), BioREx score, PMID, sentence. No Rhea id.
Download once to `C:/t/slimfetch/j410/data/` (not into the repo). Use only Conversion and Indirect_conversion rows, any score (also give the count at score 0.5 or more). Match a row's database step when one record pairs a left and a right main molecule of the step by ChEBI id, either order. Say how the ids are written in the file and how you normalised them.
Count: database steps with at least one paper; distinct PMIDs; new to us; new with free full text; and of the new ones with free full text, how many name the row's species in title or abstract (Europe PMC record). Per row and total.
Mark, fixed now: B is worth taking to D if at least 20% of all database steps get a paper AND at least 30 new papers with free full text over at least 8 rows.

## C. Europe PMC full-text search by step
For each database step (at most 25 per row, the first by reaction order): one query `(BODY:"<left name>" AND BODY:"<right name>") AND OPEN_ACCESS:y` with the step's main molecule names as pathway.json writes them; if the step has an enzyme name, a second query `BODY:"<enzyme>" AND BODY:"<right name>" AND OPEN_ACCESS:y`. Never the pathway name. pageSize 25, sorted by relevance as Europe PMC gives.
Through the package's fetcher (cache on, its own interval). At most 1,500 requests in all; stop there and say so.
Count: steps with at least one hit; distinct PMIDs; new to us; (all are open access) and how many name the row's species in title or abstract. Per row and total.
Mark, fixed now: as B (20% of database steps, 30 new over 8 rows).

## Rules
- Scripts in `C:/t/slimfetch/j410/`, resumable (append to a jsonl), split so each run ends under 570 s: `TMO=570 bash C:/t/slimfetch/run1.sh j410 C:/t/frz-e3dc <label> C:/t/slimfetch/j410/<script>.py [args]`.
- No `&`, no `python -`, no heredoc into python, never read `.env`, no glob over C:/t/fast or C:/t/slimfetch other than j410 and the runs folder above. No KEGG call. No change to any tree.
- Labels are the script's. No judgement of yours on whether a paper is right.
- RESULT.md in C:/t/slimfetch/j410/: count 0, then A, B, C, each with its mark and pass or no, a per-row table, money spent, requests made, and the commands. Reply in six lines at most.
