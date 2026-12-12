# OQ-F4 input map: what the public web form accepts today

Tree read: `C:/t/oq/F4` (branch oq/F4-input-types). Read-only. No run, no LLM call, no network, no `.env`.
Line numbers are from the files as they stand in that tree.

## 1. The five inputs

| # | Input | Form accepts it? | Reaches the pipeline? | Limits (constant, file:line) |
|---|---|---|---|---|
| 1 | Pathway name alone | **Partly.** `/submit`: yes, but the **organism is required** too (`name_1` submit.html:8, `organism_1` submit.html:11, required at app.py:282-284). Search box `/search`: a short phrase becomes a PATHWAY route (search_routes.py:186-190, pathway_answer 98-137), which shows a PathBank page first; queue_one also requires an organism (search_routes.py:244-246). | **Yes.** run_pathway (pathway.py:526) -> `driver_bridge._paper` name branch (driver_bridge.py:151-170) -> `inputs.resolve_name` (inputs.py:95) -> `batch.fetch.fetch_papers` (fetch.py:536) -> one paper -> `run_paper` (pathway.py:500) -> `_drive` (pathway.py:216) -> `run_extraction` (pathway.py:268). | 1 paper (`NAME_MODE_COUNT = 1`, driver_bridge.py:74); name <=200 (app.py:270, inputs.py:51); up to 5 pathway rows per submission (jobs.py:39). |
| 2 | Pasted text | **/submit: no** (no text field in submit.html or app.py). **/search: yes**, only if >=400 chars with >=2 sentence ends (smart_search.py:27, 113-115) -> run form kind=text (search_routes.py:184-185; search.html:63-64) -> `/search/run` (search_routes.py:213-231) -> queue_one (260-264, 276). | **Yes**, from the search box only: `PathwayRequest(texts=(text,))` (search_routes.py:276) -> driver_bridge.py:172-211 (texts joined with `\n\n`, APP_JOIN driver_bridge.py:72) -> `run_paper`. | 200 000 chars (limits.py:74). **Silent cut:** `/search` POST truncates to 200 000 before classifying (search_routes.py:203), so the check at search_routes.py:263-264 can never refuse. Pasted text under 400 chars is searched as a pathway name, not read as text (smart_search.py:109-125). Name and organism required (search_routes.py:239-246). |
| 3 | PubMed IDs / PMIDs / PMCIDs | **/submit: PMIDs yes** (mode `pmids`, submit.html:50; textarea `pmids_N`, submit.html:17; parse app.py:294-302 via views.py:78-95, digits only). **PMCID/DOI: no** on /submit (rejected as "not PubMed IDs", app.py:302). **/search: PMIDs, PMCIDs and DOIs yes**; PMCID/DOI converted by NCBI ID converter (smart_search.py:32-33, 176-206; search_routes.py:143-157). | **Yes.** `PathwayRequest(pmids=...)` -> driver_bridge.py:175-190 -> `inputs.resolve_pmids` (inputs.py:197) -> `_idconv` PMID->PMCID (inputs.py:156; URL inputs.py:41) -> `fetch_full_text(use_cache=False)` (driver_bridge.py:176-181; acquire.py:994) -> text. | 20 PMIDs per submission (limits.py:73, checked app.py:323); pmids textarea 2000 chars (app.py:271); /search PMCID/DOI lookups 30/day (search_routes.py:41). Open access full text only. |
| 4 | Uploaded papers (PDF; text files) | **PDF: yes** (mode `pdfs`, submit.html:22 `pdfs_N`, accept `application/pdf,.pdf`; app.py:272, 303-313). **Text files: no.** The magic check is `%PDF-` only (limits.py:249-256). | **Yes.** Saved under `work_root/uploads/<uuid>/` (app.py:344-346), `PathwayRequest(pdf_paths=...)` (app.py:354-356) -> worker writes request.json (worker.py:264-267) -> child -> driver_bridge.py:191-200 -> `inputs.read_pdfs` (inputs.py:279) -> `parse_pdf(enable_ocr_fallback=False)` (driver_bridge.py:192; signature extraction/pdf_parser.py:349-355). | 10 PDFs total (limits.py:65); 20 MB each (limits.py:67); 60 MB total (limits.py:69); 80 pages each (limits.py:71, checked limits.py:294-301); page count in a child with 10 s timeout (limits.py:77); body cap 61 MB (app.py:57). OCR off, so a scanned PDF fails with "no text" (inputs.py:319; driver_bridge.py:192). |
| 5 | A mix of these | **No.** /submit has one `mode` radio for the whole submission (submit.html:50; app.py:257-258). Inputs of the other kinds are **silently dropped**: PMIDs are parsed only in pmids mode (app.py:294-303), files only in pdfs mode (app.py:315). /search runs one kind per form (search_routes.py:159, 184-190); a query with PMIDs becomes a PAPER route with no pathway name (smart_search.py:121-122). | **No mixed job.** Each row of /submit is its own PathwayRequest of one kind (app.py:351-358). | up to 5 rows of the same kind (jobs.py:39; check app.py:320-321). |

### Broken or missing (by input)

- **1. Name only:** organism is mandatory on every path (app.py:282-284, search_routes.py:244-246). Name-only is therefore "name + organism". The worker never runs a name without an organism (driver_bridge.py:108-110 refuses an organism without a name, but nothing refuses a name without one because the form requires one).
- **2. Pasted text:** not on the full form; only the search box. The 200 000-char limit is silently enforced by truncation (search_routes.py:203), not a visible error.
- **3. PMIDs:** one PMID with no PMC record or no open-access text **refuses the whole job, with no run** (driver_bridge.py:182-190, then `_worst` and return at 201-203). PMCID/DOI typed on the full form are refused (app.py:302); on the search box they are converted.
- **4. PDFs:** a scanned PDF fails the job (OCR off, driver_bridge.py:192). Text files are not accepted anywhere (limits.py:249-256).
- **5. Mix:** not supported. **Silent drops:** on /submit, PMIDs typed in name or pdfs mode and PDFs attached in name or pmids mode are ignored without any message (app.py:290, 294-315). The hidden fields are still posted, so this can happen after a radio change.
- **Deployed limits differ from the code defaults:** `T2PW_RATE_LIMIT` default 2 per 24 h (t2pw_deploy.py:37, code default 5 at limits.py:62) and `T2PW_MAX_QUEUED` default 5 (t2pw_deploy.py:38, code 20 at jobs.py:44). The deploy glue sets these before `create_app` (t2pw_deploy.py:34-42).

## 2. Pathway name alone: what the code does

**Search services.** Europe PMC REST search (`_EUROPEPMC_SEARCH`, rag/acquire.py:60; `_fetch_europepmc` acquire.py:453) and NCBI PubMed esearch/efetch (`_fetch_ncbi` acquire.py:562, `_ncbi_esearch_pmids` acquire.py:500). Default sources are `("europepmc", "ncbi")` (acquire.py:69). `crossref`, `semanticscholar`, `biorxiv` are optional and not passed (acquire.py:70; fetch.py:720-721 only when `sources` is given). Full text: Europe PMC `fullTextXML` (`fetch_full_text`, acquire.py:994; cache under `acquire_cache/fulltext/`, acquire.py:1001-1004).

**How many papers.** Exactly one: `NAME_MODE_COUNT = 1` (driver_bridge.py:74), passed as `count=` to `resolve_name` (driver_bridge.py:159-160; inputs.py:95-122). If it fails, the job fails; there is no second paper.

**How chosen.** `fetch_papers` (batch/fetch.py:536) builds the topic query from the pathway name and organism (`_context_for`, fetch.py:484-492; `build_query` acquire.py:388: OR of terms, then `AND "<organism>"`). Per topic it:
1. asks `search_candidates` for `request_size` = min(ceiling, max(3*want, want+2)) = 3 for want=1 (fetch.py:705-706; call at fetch.py:727);
2. takes candidates in order (Europe PMC first, then NCBI; sources loop acquire.py:885-900, dedupe then cap at acquire.py:914);
3. for each unseen candidate: keyword screen first (`screen_candidate`, fetch.py:788; no download on a reject), then full-text download (fetch.py:808), and keeps the **first** one with non-empty text (fetch.py:835-846);
4. if nothing filled, doubles the request size 3 -> 6 -> 12 -> 24 -> 48 -> 60 (fetch.py:860), stopping at the candidate ceiling (fetch.py:854-858).

**Constants.** Candidate ceiling 60 (config.py:191; env `RAG_ELIGIBILITY_CANDIDATE_CEILING`, config.py:126). Eligibility screen on (config.py:164). `acquire_max_papers` 20 (config.py:152), used only when no `max_papers` is passed, which fetch never does.

**Time-outs.** HTTP client: 15 s per request, 3 attempts, backoff 0.6 s x attempt (`HttpClient`, mapping/map_ids.py:771-773; used at acquire.py:885). NCBI calls also pass `_ncbi_throttle` (acquire.py:570-572, 3 req/s). No timeout on the search phase itself. It runs inside the child before `run_pathway`'s own deadline is computed (pathway.py:543-555), so only the worker's kill at the job deadline bounds it (worker.py:276-282; `RUN_TIMEOUT_S = 90*60`, retry.py:42; per-item cap retry.py:48).

**Where the papers are written.** Search results: `PROJECT_ROOT/data/rag_index/acquire_cache/` (acquire.py:252-254), written only when non-empty (acquire.py:916-924). Full text: `acquire_cache/fulltext/` (acquire.py:1001-1004). Both are in the checkout, not the job folder. The job's own output list has no source-text key (pathway.py:113-131).

**What the web worker calls.** `worker.py:328-345` (`_child_main`) imports `DEFAULT_RUN_FN = "t2pw.service.pathway:run_pathway"` (worker.py:70) and calls it with one argument: `req = request_from_dict(json.loads(request.json))` (worker.py:331-333). The argument is a `PathwayRequest` (pathway.py:67-89): `texts`, `pdf_paths`, `pmids`, `scope` (`RequestedScope(requested_pathway=<name>, requested_organism=<org.scope>)`, app.py:357-358), `extraction_focus`, `export_mode` (default `strict`), `out_dir`, `deadline`. The run function is `pathway.run_pathway` (pathway.py:526).

**Production glue (the one that actually runs on 8800).** `t2pw_deploy:run_pathway` (C:/t/t2pw-server/deploy/local/t2pw_deploy.py:69-98) sets `REAL_RUN_FN` (line 27) and launches it as a child under `bounded_run.py --heavy-lock` (lines 83-89), retrying on lock code 95 every 30 s (lines 29, 91-93). The deadline margin is 120 s (line 30), minimum run 600 s (line 31).

**Run a request as the web worker would, from a script (not run by me; it calls the LLM and the network, so it needs the queue).**
```python
# scratch script, run as a file: <venv python> -I <file>, with PYTHONPATH=<tree>/src
from pathlib import Path
from t2pw.rag.eligibility import RequestedScope
from t2pw.service import organisms
from t2pw.service.pathway import PathwayRequest, run_pathway
org = organisms.get_by_label("Homo sapiens")  # data/webserver/organisms.json
req = PathwayRequest(scope=RequestedScope(requested_pathway="<name>", requested_organism=org.scope),
                     out_dir=Path("<scratch>/out"))
print(run_pathway(req).status)
```
Wrap it in `queue.sh` or `bounded_run.py` per the rules. Do not run it bare.

**Time and memory reporting.**
- Time: `outcome.seconds` (pathway.py:522) goes into `run_outcome.json` (driver_bridge.py:265-269; `to_dict` driver.py:1023) and into `attempt_log` (driver_bridge.py:272-273). The job store keeps `started_at` (worker.py:261).
- Memory: **none.** The only mention is an unused ctypes struct (worker.py:105-106). `bounded_run.py` writes `duration_seconds`, `started_at`, `finished_at` (bounded_run.py:1264-1265; fields 621-622), not peak memory.

**Job output files** (per attempt, `item-<id>/attempt-<n>/`, worker.py:262-267):
- `request.json`, `result.json`, `child.log` (worker.py:266-273).
- `out/` (worker.py:265, `out_dir`):
  - `pathway.pwml` or `pathway.review_required.pwml` (driver_bridge.py:246-253; names in driver).
  - `pathway.png` (pathway.py:583), `pathway.svg` (pathway.py:588), marker `pathway.png.pathbank` (pathway.py:590-592).
  - `run_outcome.json` (driver_bridge.py:77, 268).
  - report JSONs (driver_bridge.py:243-245; list pathway.py:113-131), e.g. `stage1_payload.json`, `merged_payload.json`, `final_mapped.json`.
- **SBML: not produced for the web.** The SBML writer exists (postpipeline.py:312-321) but the artifact collectors do not carry SBML (driver.py:1769-1812; no sbml key in pathway.py or driver_bridge.py). Verified by reading, not by running a job.
- Downloads: `views.resolve_download` (views.py:378-420) serves `pwml`, `image`, `svg`, `report/<name>`, only from `item-<id>/attempt-<n>/out/`; routes app.py:506-516.

## 3. Starting the server on 8811 from a worktree

Found in use: `C:/t/t2pw-server/deploy/local/start.sh` (branch `deploy/local`), with `stop.sh` alongside, and wrappers `C:/t/t2pw-server-data/start.sh` and `stop.sh`. Port 8800 is set at start.sh line 12 (`PORT=${PORT:-8800}`); the tree is hard-coded at line 8 (`R=C:/t/t2pw-server`); the data dir is `T2PW_DATA` or `C:/t/t2pw-server-data` (line 9). Launch: uvicorn at line 45 (`-m uvicorn --factory t2pw_deploy:create_app --host 0.0.0.0 --port $PORT`), worker at line 50 (`-m t2pw.web.worker --db ... --work-root ... --run-fn t2pw_deploy:run_pathway --poll 5`). Python: `C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe` (line 10).

**To use 8811 from a worktree** (I did not start anything):
1. start.sh hard-codes its tree, and `t2pw_deploy.py` takes its ROOT from its own location (t2pw_deploy.py:25). The worktree therefore needs `deploy/local/t2pw_deploy.py` and `docs/pwml_recovery_sprint/evidence/bounded_run.py` (copy or check out `deploy/local`). Give it a **new** data dir, never `C:/t/t2pw-server-data` (the worker lock is `<db>.worker.lock`, so a separate DB avoids collisions).
2. Environment, by name only: `PYTHONPATH` (`<tree>/src` plus `<tree>/deploy/local`), `PYTHONUTF8`, `T2PW_DB`, `T2PW_WORK_ROOT`, `T2PW_RATE_KEY_SECRET` (optional; read from the data dir's key file, never printed), `T2PW_RATE_LIMIT`, `T2PW_MAX_QUEUED`, `T2PW_RESULT_RENDER`, `T2PW_STRUCTURE_CACHE`, `T2PW_PATHBANK_INDEX`, `T2PW_PATHBANK_FILES`, `T2PW_REACTION_VERIFIER`, `T2PW_EXTRACTION_DRAWS`, `T2PW_LLM_MODEL`, `T2PW_KEEP_RAW_LLM`. Leave `T2PW_BASE_URL` unset: its default in start.sh is a LAN address and must not be copied.
3. Command shape: `<venv python> -m uvicorn --factory t2pw_deploy:create_app --host 127.0.0.1 --port 8811`, plus `<venv python> -m t2pw.web.worker --db <db> --work-root <work> --run-fn t2pw_deploy:run_pathway --poll 5`, both inside `bounded_run.py --timeout <s> --label <l> --json <file> --`. Start them with Bash `run_in_background`, not `&` (the wrapper is detached by `&`).
4. Verify `uvicorn` is installed in that venv before starting (not checked).

## 4. Two proposed pathway names for name-only tests

The 13 study pathways are the four in `oqkit/runs-study.tsv` (biotin, irinotecan, urea_cycle, artemisinin) and the nine showcase folders in `C:/t/vis-pw12-work/show/d1203/` (ceramide-sphingolipid, chlorophyll, coenzyme-a, enterobactin, furochromone, lipid-a, menaquinone, sour-taste) plus `item6/d1203/ent-item6`. RULES.md section 4 names the nine as the regression set.

Grep of `C:/t/oq/F4` (repo, tests, src, data, docs) for the candidates: **zero hits** for "alcoholic fermentation", "ethanol fermentation", "yeast fermentation", "kynurenine", "tryptophan catabolism", "purine biosynthesis", "de novo purine". Caveat: the same words do occur as free text in DB enrichment caches of study runs under `C:/t/vis-runs` (e.g. `show1209-out/legs/*/cache_snapshot/enrichment_cache.json`), so the data path has seen the words as compound text, not as pathway names. Not verified for every vis-runs file (search timed out).

1. **Alcoholic fermentation, *Saccharomyces cerevisiae*** (organism label "Saccharomyces cerevisiae", data/webserver/organisms.json). Why it is fair: a classic, well-studied pathway with many open-access reviews and research papers in PMC; the organism is unambiguous; chemistry is sugar to ethanol with NAD redox (no vitamin cofactor, drug, terpenoid, nucleic acid or amino acid); cytosolic only, no organelle transport. It is unlike the study set in chemistry and compartment.

2. **Purine biosynthesis, *Homo sapiens*** (label "Homo sapiens"). Why it is fair: a textbook pathway with many open-access papers; human is unambiguous; chemistry is nucleotide ring assembly from PRPP and glycine/glutamine/folate-derived one-carbon units, which none of the 13 covers; cytosolic, with no transporter-heavy or organelle steps. Caveat: "purine" appears in some tests as a chemistry keyword (src/t2pw/batch/scope_compat.py, src/t2pw/service/reaction_verifier.py) but the phrase "purine biosynthesis" does not.

## 5. Other things noticed (not fixed; read-only)

- `/submit` silently ignores inputs of the wrong mode (app.py:290, 294-315). Low severity; a user can post hidden fields.
- `/search` truncates pasted text at 200 000 characters with no message (search_routes.py:203).
- One bad PMID or PDF refuses the whole job, with no partial run (driver_bridge.py:201-203). That may be intended ("never a dropped input"), but it is a product choice.
- Name-only needs an organism (app.py:282-284). If the product owner wants name-only, this is the change to make, not a pipeline change.
- RAG (a second literature search during the run, rag_orchestration.py:184, 279) runs only if `RAG_ENABLED` is on (config.py:140 default False). The deployed value is in `.env`, which I did not read, so I cannot say whether it is on.
- Not verified: whether port 8811 is free; whether the venv has `uvicorn`; the live job queue state.
