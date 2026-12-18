# Slim live checks: first run (jobs 11 and 12)

These are runs of the scripts in `slim/checks_live/` on head `5bc42d00` (branch `slim/build-kdfkfd`), made on 2026-12-17 in the
evening (MST) for the 2026-12-18 report. Both went through `bounded_run.py`, and both ended with 0 surviving processes.
The raw output lives outside the repo: `C:/t/live-checks/sources.out`, `C:/t/live-checks/pathways.out`, and the
baseline at `C:/t/live-checks/sources-baseline.json`.

## Job 11 checks

- **KEGG organism code.** I expected `ath, ARATH, 3702; Arabidopsis thaliana`. Instead, `rest.kegg.jp/find/genome/Arabidopsis+thaliana` answers
  `T00041	ath; Arabidopsis thaliana (thale cress)` (no commas). `organism_code` already returns `ath`, so no code
  change was made. The live histidine run below lists 11 Arabidopsis genes (AT1G09795, AT4G14910 and more).
- **Wrong-paper check on Unpaywall, OpenAlex and Semantic Scholar PDFs** (`8c524e6d`, review fix `ca172e2d`). The check reuses
  `crossref.title_in_text`. A record with no PubMed title keeps its PDF, with a note saying it was not checked.
  The reviewer probed every free PDF that these three sources served for the 37 slim-50 PMIDs: 12 PDFs, 12 accepted, 0 wrongly
  rejected.
- **ERRORS.md A8** (open): the KEGG frame runs only when every paper is abstract-only (`66d099e6`).

## sources.py (no AI calls, cache bypassed)

Exit code 0, no regressions, 221 s. Papers: 16415206 glycerol (open PDF), 22303266 histidine (blocked) and 38170905 shikimate
(PMC).

| source | 16415206 | 22303266 | 38170905 |
|---|---|---|---|
| fetch (the real chain) | yes, 76,773 chars, pdf_unpaywall, right paper (DOI) | no, abstract_only, publisher_blocks | yes, 103,030 chars, ncbi_pmc, right paper (PMID) |
| Europe PMC full text | DOWN (HTTP 500) | DOWN (HTTP 500) | DOWN (HTTP 500) |
| NCBI PMC | publisher blocks XML | publisher blocks XML | yes, 103,030 chars, right paper (PMID) |
| Unpaywall | yes, 76,773 chars, right paper (DOI) | blocked (bioone 403) | blocked (web page) |
| OpenAlex | yes, 76,773 chars, right paper (DOI) | blocked (bioone 403) | blocked (web page) |
| Semantic Scholar | DOWN (academic.oup.com no answer) | blocked (bioone 403) | blocked (web page) |
| CORE | skipped (no CORE_API_KEY) | skipped | skipped |
| Crossref | DOWN (academic.oup.com no answer) | no free link | no free link |

KEGG: for histidine in Arabidopsis thaliana, organism `ath`, module M00026, 10 steps, 11 genes, ok.

The Europe PMC full-text endpoint failed with HTTP 500 throughout the evening, so the baseline has it as "no" and it will
upgrade by itself when the service is back. The fetch chain still found the shikimate paper through NCBI PMC.

## pathways.py (full pipeline, AI calls)

Exit code 0, 1,892 s for 5 rows.

| row | text source | steps | filled | possible | status | KEGG genes | run folder (slim/runs/) |
|---|---|---|---|---|---|---|---|
| shikimate (PW012867) | ncbi_pmc | 46 | 0 | 3 | ok | - | 20261217-224928-shikimate-pathway |
| caffeine (PW000015) | ncbi_pmc | 6 | 0 | 1 | ok | - | 20261217-230502-caffeine-metabolism |
| spermidine (PW000037) | ncbi_pmc | 11 | 0 | 0 | ok | - | 20261217-230705-spermidine-and-spermine-biosynthesis |
| aba (PW012879) | europepmc_fulltext | 14 | 0 | 0 | ok | - | 20261217-230843-abscisic-acid-biosynthesis |
| histidine (slim-50 row 12) | abstract_only | 0 | 10 | 0 | abstract_only | 11 | 20261217-231652-histidine-biosynthesis |

Shikimate has 46 steps here, against 42 in the coder's single-row run earlier the same evening. Stage 1 varies between
identical runs. The 10 histidine steps are the KEGG M00026 frame, which counts as `filled`. Gold scoring is a stub
(`score()` returns None). `tests/set/run_set.py --score-only` already scores against the PathBank gold, so the stub should
call that when it is built.
