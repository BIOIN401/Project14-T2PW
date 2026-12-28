# T2PW slim

Pathway papers in, one checked pathway model out, then SBML, our own drawing and (as a separate
layer) PathWhiz PWML, all from that one model.

This folder is a fresh, small package. It imports nothing from `src/t2pw`. Pieces worth keeping were
copied in, each with a comment naming its source file and lines at commit `7d6d9dce`. The old repo is
the parts bin. Read `RULES.md` before changing anything here.

## What a run does

1. **Papers.** PubMed ids, a PDF, a pasted text file, or only a pathway name. With only a name it
   searches PubMed and Europe PMC, keeps the papers whose abstracts are about the pathway (one LLM
   relevance check), and fetches full text from PMC, Europe PMC or the PDF.
2. **Steps.** One LLM call per paper (long papers are split, or narrowed by RAG when `SLIM_RAG=on`)
   returns reactions, transports and regulations as JSON, each with the sentence it came from.
3. **One model.** Steps from all papers merge into `pathway.json`: compounds, proteins, places,
   reactions, transports, regulations, papers, evidence, checks and notes.
4. **Lookups.** ChEBI, PubChem, HMDB, KEGG ids by cross-reference, UniProt, NCBI Gene, GO places,
   Rhea reactions, the local PathBank lists and (optional) the PathBank database. Every lookup that
   finds something adds an id and an evidence entry. Every lookup that fails adds a note.
5. **Checks.** Name in the paper's text, paper supports the step and the place, ChEBI agreement,
   class terms, shared ids, id kinds, UniProt organism, Rhea fit, balance, direction and enzyme,
   gaps, and the optional LLM step verifier. **Checks record a verdict. They never drop anything.**
6. **Files.** `pathway.json`, `pathway.sbml`, `pathway.svg` and `pathway.html` (the drawing; under it a list of the dashed steps that join no confirmed step), `description.md` (the pathway told in words; on `pathway.html` its glance and main route stand above the pictures, and the branches, where it stops, the enzyme lists and the details stand under the map), `overview.svg` (from 2 confirmed steps: every confirmed step as plain chains, the main route first, also on `pathway.html`),
   `checks.md`, `notes.md`, `summary.json`, plus `papers/` and `llm/` with what was read and asked.

`python -m t2pw_slim pwml <run folder>` then applies the PWML rules to a **copy** and writes
`pathway.pwml`. See "PWML" below.

**Papers alone do not make a step solid** (job 126). Last of all, after the scope rule, a reaction or transport with no database
record and no Rhea match becomes `possible`, with a note: it stays in `pathway.json` and the drawing (dashed, also above 40
steps) and leaves the SBML. A summary step a database backs is shown again when a step it sums up is dashed this way.

## The search loop (job 26)

After the paper extraction, the second look, the gap search and the database frame, and before the lookups, the model
looks at the pathway (steps, loose-end compounds, papers read) and asks for searches itself, one JSON reply per turn:
`{"tool": ..., "args": ..., "why": ..., "steps": [...]}` or `{"done": true, "steps": [...]}` (`llm/agent.py`, prompt
`llm/prompts/agent.txt`; no native tool calling). The fixed tools (`llm/agent_tools.py`) wrap existing code: `pubmed_search`
(Europe PMC and PubMed), `read_paper` (every full-text source of `inputs/pubmed.py`, shown as the passages that match a
focus), `kegg`, `rhea`, `reactome` (human only). At most `SLIM_AGENT_CALLS` calls per pathway. Each proposed step carries a
source, and code checks it (`llm/agent_ground.py`): a quote found in one passage a tool showed (running text, never a table row of EC numbers or locus tags;
naming two of the step's compounds, or a compound and its enzyme) gives `stated` and cites the paper; a KEGG R, Rhea or Reactome
id that a tool returned (on a line naming one of the step's compounds, for a reaction that is not only currency compounds, and
only when the run's organism has a KEGG gene for its EC number, the KEGG frame's check; Reactome is human only) gives `filled`; anything else is `possible` (dashed, not in SBML). Nothing is
dropped; steps join through the Merger, so a duplicate gains evidence and an existing step keeps its status. A step the pathway already has gains only evidence and a note. The loop stops at 1200 s of wall clock, at its call cap (40), or after 6 searches in a row that add no step and raise no status (tool errors, repeated calls and finder calls that list something new are not counted). A run with no steps (a name-only run with no paper and no database step, or a paper that gave none) no longer stops before the loop has had its turn. Every call is one line of `<run>/agent.jsonl`
(turn, tool, args, ok/error, size, ids, ms) and every proposed step one line with its verdict; `pathway.json` has
`run.agent` (`calls`, `cap`, `stated`, `filled`, `possible`, `joined`). `checks_live/pathways.py` prints `agent_calls`.

## The database backbone (job 29)

After the paper steps, every run with a name takes the whole pathway from the databases (`lookup/backbone.py`): KEGG (the
module, then the map as well), Reactome (human; Plant Reactome for plants) and AraCyc for Arabidopsis rows. Only a KEGG map
reaction with a gene in the organism can be solid. It is `filled` when it lies on a route to the target, when the map is named
for a class that is no single compound (carotenoid, porphyrin), or when a stated or filled step reaches it within two hops
through a shared compound; the last two keep KEGG's written direction (a reaction that would need turning stays `possible`).
Reactions with no EC or no gene stay `possible` (dashed, not in SBML). Above 40 steps the drawing shows only stated and filled steps, and those with no database record (dashed). A step the paper also gives stays `stated` and gains the database as a
second source; a database step whose reverse the paper states is `possible` with a note; a different EC is a note. Nothing is
deleted. `pathway.json` `run.backbone` counts steps per source (steps, stated, filled, possible). AraCyc is read from the open
PMN data dump (the PMN web site and web services need a bot challenge and an account, see ERRORS.md B7).

## Setup on Windows

Python 3.12 or newer (the copied drawing code uses 3.12 syntax).

```bat
cd slim
python -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]
copy .env.example .env
notepad .env
.venv\Scripts\python -m t2pw_slim config
```

Optional extras: `.[pdf]` for better PDF text (pdfplumber), `.[pathbank]` for the PathBank MySQL check
(pymysql). `config` prints every setting and where it came from. It never prints a secret.

## Settings

These settings replace the 51 `T2PW_` flags. A setting can change a model, a limit or a path. It
never changes which rules apply.

| setting | default | what it does |
|---|---|---|
| `OPENROUTER_API_KEY` | | LLM key, needed for runs |
| `SLIM_MODEL` | `google/gemma-4-31b-it` | model for extraction and the relevance check |
| `SLIM_TEMPERATURE` | `0` | sampling temperature |
| `SLIM_CHUNK_WORDS` | `12000` | papers longer than this are split |
| `SLIM_SEARCH_PAPERS` | `3` | papers a name-only run keeps |
| `NCBI_EMAIL`, `NCBI_API_KEY` | | sent to NCBI; the key raises the rate limit |
| `CORE_API_KEY` | | key for CORE (core.ac.uk), one more full-text source after Semantic Scholar; without it CORE is skipped (one note per run) |
| `UNPAYWALL_EMAIL` | | email Unpaywall asks for in each request (never printed or written); without it Unpaywall is skipped with a note. Unpaywall and OpenAlex locations are tried as a PMC id first, then a PDF; HTML pages are not read |
| `SLIM_HTTP_INTERVAL` | `0.34` | seconds between two requests to one host, per run; raise it when several runs share the machine |
| `SLIM_CACHE_DIR`, `SLIM_OUT_DIR` | `slim/.cache`, `slim/runs` | cache and run folders |
| `SLIM_RAG` | `off` | `on` picks chunks of long papers by embedding (LM Studio, nomic) |
| `RAG_EMBEDDING_BASE_URL`, `RAG_EMBEDDING_MODEL` | LM Studio on 127.0.0.1:1234 | only with `SLIM_RAG=on` |
| `SLIM_VERIFY` | `off` | `on` adds the LLM step verifier as one more check |
| `SLIM_EXTEND` | `off` | `on` asks Reactome for possible extra steps (drawn dashed, never in SBML) |
| `SLIM_AGENT_CALLS` | `40` | most tool calls of the search loop per pathway; `0` = the loop makes none (a limit, not a rule) |
| `PATHBANK_DB_*` | | optional read-only PathBank MySQL check (SELECT only) |

With `SLIM_RAG=on`, if the embedding server cannot be reached the run uses the whole paper and says so in
`notes.md`. It does not fall back silently.

## Commands

```bat
rem one run by PubMed id
.venv\Scripts\python -m t2pw_slim run --pmid 38170905 --organism "Arabidopsis thaliana" --name "Shikimate pathway"

rem by name only (searches for papers)
.venv\Scripts\python -m t2pw_slim run --name "Carnitine synthesis" --organism "Homo sapiens"

rem from a PDF or a text file
.venv\Scripts\python -m t2pw_slim run --pdf paper.pdf --organism "Homo sapiens" --name "Urea cycle"

rem before a batch (n|pmid|pathway|organism per line): text source per row, PDFs to download, wrong-paper warnings; no LLM
.venv\Scripts\python -m t2pw_slim preflight batch.txt

rem PWML from a finished run
.venv\Scripts\python -m t2pw_slim pwml runs\<run folder>

rem local web page on http://127.0.0.1:8820
.venv\Scripts\python -m t2pw_slim serve
```

Add `--fresh` to a run to skip the LLM reply cache. Identical runs can still differ at temperature 0.

## Tests

Unit tests use recorded fixtures and never call a live service. From `slim/`, through the repo's
bounded wrapper:

```bat
mkdir C:\t\slim
.venv\Scripts\python ..\docs\pwml_recovery_sprint\evidence\bounded_run.py --label slim-unit --timeout 120 --json C:/t/slim/unit.json -- .venv\Scripts\python -m pytest -q --basetemp=C:/t/slim/pt tests/unit
```

### The 12-run test set

`tests/set/set.csv` lists 12 fixed runs: seven by PubMed id that passed before (shikimate, caffeine,
spermidine, ABA, catecholamines, carotenoid, and heme with the demo13 paper, PMID 32121449) and five by
name (carnitine, taurine, histamine, creatine, urea cycle). **These call OpenRouter and NCBI, so they use credit.** They run one at a time.

1. Make the gold files once. Download each pathway's SBML from its PathBank page, then:
   ```bat
   .venv\Scripts\python tests\set\make_gold.py "PW012867.sbml" --pw PW012867 --out tests\gold\PW012867.json
   ```
   Do this for PW012867, PW000015, PW000037, PW012879, PW123846, PW000016, PW000038, PW000043, PW000017
   (catecholamines), PW000162 (urea cycle), PW000158 (heme) and PW000010 (creatine). All 12 rows have an id
   and a gold file in `tests/gold/`. PathBank has no SBML for its creatine pathway (PW124632), so the creatine
   gold is PW000010 (Arginine and Proline Metabolism) trimmed by hand to the steps naming creatine or
   guanidoacetic acid; its `note` field says so. The SBML link is
   `https://pathbank.org/view/<SMP id>/download?type=sbml_markup` (the SMP id, not the PW id; a browser is needed).
2. Run the set, or some of it:
   ```bat
   .venv\Scripts\python tests\set\run_set.py
   .venv\Scripts\python tests\set\run_set.py shikimate aba
   .venv\Scripts\python tests\set\run_set.py --score-only
   ```
   Results go to `runs\set-RESULTS.md`. A gold step counts as found when one reaction has one of its
   main inputs and one of its main outputs (currency molecules ignored). A run passes at half or more.
   Currency is matched by name and by id (`CURRENCY`, `CURRENCY_IDS` in `tests/set/score.py`). It holds the usual
   cofactors and also the group carriers that many steps share: S-adenosylmethionine / -homocysteine, PAPS / PAP,
   UDP, FAD / FADH2, FMN / FMNH2, CTP / CMP, plastoquinone / -ol, quinone / hydroquinone, ubiquinone / -ol and
   reduced / oxidized ferredoxin. Without them one run step covered several gold steps (sulfate 4 of 8, choline 3 of 6).
   A side made only of currency is still scored on all its molecules (SAM decarboxylase, methionine adenosyltransferase).
   The gold files keep the carrier ids; the scorer drops them at score time when the side has a main molecule, so no
   gold file needs rebuilding. `make_gold.py` imports the same `CURRENCY`, so new gold files already leave them out.
3. Write the first results into `tests/BASELINE.md`, so later changes can be compared against them.

**Rows 13 to 32 (20 more).** Ten human and ten *Arabidopsis thaliana* pathways: ten with a PMID, ten by name
only. Their gold comes from the PathBank database, not SBML (the SBML downloads are blocked for scripts):
```bat
.venv\Scripts\python tests\set\gold_from_db.py PW000004 --env-file .env --organism "Homo sapiens" --out tests\gold\PW000004.json
```
It writes the same JSON as `make_gold.py` (same currency rule, transports skipped) and reads only `PATHBANK_DB_*`
from the env file. The accession `PWxxxxxx` is `super_pathway_visualizations.pw_id`; its `named_for_id` is
`pathways.id`. Differences from the SBML gold, checked on PW000017, PW000162 and PW000016: the same steps and
ids; the gold `name` is filled in; a step whose inputs and outputs repeat an earlier step is merged into it (enzymes joined); the step and molecule order can differ; a reaction with two enzymes lists both
(SBML kept one). The PMIDs come from each pathway's PathBank reference list (`references`, `element_type='Pathway'`),
so a paper may cover only part of the pathway's steps; the gold is still the whole PathBank pathway. A few PathBank
names are damaged in the database (betaine appears as "βine"), which is why those pathways are not in the set.

## PWML

`pwml` reads `pathway.json` once and never writes it (it checks the bytes afterwards). It applies the
rules in `t2pw_slim/pwml/rules.py` to a deep copy, in five phases: ids, names, vocabulary, structure,
closure. Each rule names the old code it came from. It writes:

| file | what |
|---|---|
| `pwml_ready.json` | the changed copy plus a `pwml` section (species, places, states, interaction types) |
| `changes.json`, `changes.md` | one record per change: rule, element, action, field, before, after, reason |
| `pathway.pwml` | PathBank's export layout: root, context, 36 sections in PathBank's order |
| `pwml_problems.txt` | only if the written file fails its own check (dangling ids, order, missing tags) |
| `pwml_stopped.txt` | only if the profile stopped: no taxon and no lineage, or broken references |

Actions are `strip_id`, `rename`, `fill`, `wrap`, `add`, `split` and `leave_out`. Nothing is left out
without a record. Examples: a protein with no UniProt id used as an enzyme becomes a complex of PathBank's
Unknown protein with its own name; a transport of more than three cargoes is split; possible steps are
left out; a PathBank id matched only by short name is stripped unless the local lists confirm it.

## Where this differs from the old repo

- The web page uses the standard library's `http.server`, not Streamlit or FastAPI.
- `SLIM_EXTEND` asks Reactome only. The old WikiPathways and PathBank candidate code is not ported yet.
- KEGG is used throughout through its REST API (`rest.kegg.jp`, cached): modules and maps for the database
  frame, reactions, compounds and the organism's genes (`lookup/kegg*.py`), and the search loop's `kegg` tool.
  KEGG ids also come in by ChEBI cross-reference. MetaCyc is not used; AraCyc is read from the PMN data dump.
- Many old files became one file each (lookups, checks, writer sections). No file is over 400 lines,
  except `t2pw_slim/vendor/`, which is the drawing code copied from t2pw (changes noted in `vendor/__init__.py`).
- `data/` files (PathBank short names, the PW_C skip list) are read from the repo's `data/` folder, or
  from `t2pw_slim/data/` if you copy them there for a stand-alone install. Missing lists fail closed: the
  PWML layer then leaves those ids out and warns.
- The vendored renderer is imported only when a drawing is made.
- PWML simplifications: one place per reaction, so wildcard places become a warning and coupled
  transport reactions are not needed; a place that is a tissue or cell type gets its own state and is not
  combined with a compartment; the writer lays steps out in plain rows (PathWhiz can re-lay them out); visible-state and enzyme-visualization rules are done by the
  writer rather than as rules.
- Nucleic-acid locations in the PWML writer use template 81 by guess. They are untested against PathWhiz.
- `pathway.pwml` has not been imported into PathWhiz yet. Do that once with a passing run before
  relying on it.

## What is not built

- Step 25 (optional): side-by-side comparison of slim's PWML against the old writer's on the same run.
- No PathWhiz import test. The unit tests are offline; live services are checked by hand with `checks_live/` (below).

## Live checks (no mocks)

Two plain scripts in `checks_live/` replace mocked tests. Run them from `slim/` with the main checkout's venv
(`C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW\slim\.venv\Scripts\python`) and its settings file. Both print one
line per row and never print a key or the email.

```bat
set PYTHONPATH=%CD%
set PY=C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW\slim\.venv\Scripts\python
set ENV=C:\Users\Angad\Desktop\SummerBIOIN\Project14-T2PW\slim\.env
rem every full-text source and KEGG, real calls, no AI, cache bypassed. --baseline is required and lives outside the
rem checkout. First run: add --init. Exit 1 = a source that worked before fails now (after one retry), 2 = metadata
rem could not be fetched (nothing judged), 3 = baseline missing (or --init on an existing file).
%PY% checks_live\sources.py --env-file %ENV% --baseline C:/t/live-checks/sources-baseline.json --init
%PY% checks_live\sources.py --env-file %ENV% --baseline C:/t/live-checks/sources-baseline.json

rem the full pipeline per row (OpenRouter credit). Default rows: all 12 of set.csv, so the whole set costs credit.
%PY% checks_live\pathways.py --env-file %ENV%
%PY% checks_live\pathways.py --env-file %ENV% --csv other.csv --keys histidine
```

`pathways.py` takes a CSV with the columns of `tests/set/set.csv`. Each run goes to `runs/set-<key>-<time>`, and
afterwards it calls `tests/set/run_set.py --score-only <keys>` and prints that table. `run_set.py` reads only
`tests/set/set.csv`, so rows from a `--csv` file are run but not scored (the table shows only keys that are in set.csv).
