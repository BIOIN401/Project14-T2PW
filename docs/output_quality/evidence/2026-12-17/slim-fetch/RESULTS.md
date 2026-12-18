# slim fetch rerun, 2026-12-17

Code: slim/build-kdfkfd at 412e4727 (jobs 1 and 2: Unpaywall, OpenAlex and Semantic Scholar PDF lookup with a failure
reason; PDF tied to a PMID; `abstract_only` run status). Pre-flight from job 3 (`python -m t2pw_slim preflight`).

## Pre-flight on C:/t/vis-runs/slim-50/batch.txt (43 rows)

- 23 rows have full text (Europe PMC, NCBI PMC, or now one PDF from Unpaywall).
- 20 rows are abstract only, and every one is `publisher_blocks`: PMC holds a copy, but the publisher does not allow
  a program to download it, and no free PDF host answered with a PDF.
- 19 PDFs are needed (rows 38 and 44 share PMID 16698923). The pre-flight prints the list with DOI and PMC links.

## The 21 rows that read only an abstract on 2026-12-15

Only row 23 changed text source. The other 20 still get the same abstract, so rerunning them would give the same
steps; they were not rerun, to stay within the usage limit. Row 12 was rerun once to show the new status.
They need the PDFs listed by the pre-flight (`--pdf <pmid>=<path>`).

| row | PMID | pathway | old text | new text | steps before | steps after | run result |
|---|---|---|---|---|---|---|---|
| 12 | 22303266 | Histidine biosynthesis | abstract_only | abstract_only | 0 | 0 | failed: no steps in the abstract; summary lists needs_pdf 22303266 publisher_blocks |
| 13 | 27681170 | Palmitoleic acid biosynthesis | abstract_only | abstract_only (publisher_blocks) | 1 | not rerun | same abstract as before; needs PDF |
| 15 | 12805625 | Acetaldehyde biosynthesis | abstract_only | abstract_only (publisher_blocks) | 1 | not rerun | same abstract as before; needs PDF |
| 20 | 22303258 | Tryptophan biosynthesis | abstract_only | abstract_only (publisher_blocks) | 0 | not rerun | same abstract as before; needs PDF |
| 21 | 7846154 | Asparagine biosynthesis | abstract_only | abstract_only (publisher_blocks) | 1 | not rerun | same abstract as before; needs PDF |
| 22 | 16361515 | Lysine biosynthesis | abstract_only | abstract_only (publisher_blocks) | 1 | not rerun | same abstract as before; needs PDF |
| 23 | 16415206 | Glycerol biosynthesis | abstract_only | pdf_unpaywall (76,773 chars) | 0 | 3 | ok |
| 26 | 22025724 | 1H-Indole-3-acetic acid biosynthesis | abstract_only | abstract_only (publisher_blocks) | 2 | not rerun | same abstract as before; needs PDF |
| 31 | 20194922 | Oxalic acid biosynthesis | abstract_only | abstract_only (publisher_blocks) | 4 | not rerun | same abstract as before; needs PDF |
| 32 | 16766535 | Phenylacetaldehyde biosynthesis | abstract_only | abstract_only (publisher_blocks) | 1 | not rerun | same abstract as before; needs PDF |
| 35 | 29277428 | (4-Hydroxyphenyl)ethanol biosynthesis | abstract_only | abstract_only (publisher_blocks) | 3 | not rerun | same abstract as before; needs PDF |
| 36 | 14675432 | Pantothenate biosynthesis | abstract_only | abstract_only (publisher_blocks) | 0 | not rerun | same abstract as before; needs PDF |
| 38 | 16698923 | Phenylethanol biosynthesis | abstract_only | abstract_only (publisher_blocks) | 2 | not rerun | same abstract as before; needs PDF |
| 39 | 16698895 | Nicotinic acid biosynthesis | abstract_only | abstract_only (publisher_blocks) | 2 | not rerun | same abstract as before; needs PDF |
| 40 | 16157873 | Pyridoxine biosynthesis | abstract_only | abstract_only (publisher_blocks) | 0 | not rerun | same abstract as before; needs PDF |
| 41 | 15955071 | Butyl acetate biosynthesis | abstract_only | abstract_only (publisher_blocks) | 2 | not rerun | same abstract as before; needs PDF |
| 42 | 11106389 | Indole biosynthesis | abstract_only | abstract_only (publisher_blocks) | 1 | not rerun | same abstract as before; needs PDF |
| 43 | 22303267 | Glutathione biosynthesis | abstract_only | abstract_only (publisher_blocks) | 0 | not rerun | same abstract as before; needs PDF |
| 44 | 16698923 | Phenylethylamine biosynthesis | abstract_only | abstract_only (publisher_blocks) | 2 | not rerun | same abstract as before; needs PDF |
| 47 | 22303196 | Adenosine biosynthesis | abstract_only | abstract_only (publisher_blocks) | 0 | not rerun | same abstract as before; needs PDF |
| 50 | 22303270 | Aminolevulinic acid biosynthesis | abstract_only | abstract_only (publisher_blocks) | 0 | not rerun | same abstract as before; needs PDF |

Steps = stated reactions (not `possible`) in pathway.json. Old runs: C:/t/vis-runs/slim-50 run folders. New runs:
slim/runs/20261217-180816-glycerol-biosynthesis and slim/runs/20261217-180922-histidine-biosynthesis.

## Job 8: KEGG frame when the paper is blocked (cfc82401)

When every paper is abstract only, the run now builds the steps from the matching KEGG module (an ordered route with
direction), marked source KEGG with module and reaction ids. The paper or abstract wins over KEGG, and the status stays
`abstract_only` (needs PDF). Open full-text papers on the same pathway add exact sentences as evidence where they name
the step's compounds.

| row | PMID | pathway | steps before | steps after | from KEGG | with an open-paper sentence | run folder |
|---|---|---|---|---|---|---|---|
| 12 | 22303266 | Histidine biosynthesis | 0 (failed) | 10 | 10 (M00026) | 0 | C:/t/slimfetch/j8k/run-his3 |
| 20 | 22303258 | Tryptophan biosynthesis | 0 | 5 | 5 (M00023) | 1 (PMID:37659723) | C:/t/slimfetch/j8k/run-trp3 |

Histidine was checked step by step against the textbook route by the reviewer. Tryptophan r1 is
`Chorismate + L-glutamine -> Anthranilate + Pyruvate + L-glutamate + H+` (the glutamine form; KEGG lists the ammonia
form as an alternative and only the shared compounds are taken). The histidine run predates that alternatives fix;
M00026 has no line with alternatives that changes its steps.

## Publishers of the 19 blocked PMIDs (Crossref)

| rows | PMID | DOI | publisher | journal |
|---|---|---|---|---|
| 12 | 22303266 | 10.1199/tab.0141 | BioOne | The Arabidopsis Book |
| 13 | 27681170 | 10.1105/tpc.16.00612 | Oxford University Press (OUP) | The Plant Cell |
| 15 | 12805625 | 10.1104/pp.102.016907 | Oxford University Press (OUP) | Plant Physiology |
| 20 | 22303258 | 10.1199/tab.0132 | BioOne | The Arabidopsis Book |
| 21 | 7846154 | 10.1104/pp.106.4.1347 | Oxford University Press (OUP) | Plant Physiology |
| 22 | 16361515 | 10.1104/pp.105.072629 | Oxford University Press (OUP) | Plant Physiology |
| 26 | 22025724 | 10.1073/pnas.1108434108 | National Academy of Sciences | Proceedings of the National Academy of Sciences |
| 31 | 20194922 | 10.1093/jxb/erq028 | Oxford University Press (OUP) | Journal of Experimental Botany |
| 32 | 16766535 | 10.1074/jbc.M602708200 | Elsevier BV | Journal of Biological Chemistry |
| 35 | 29277428 | 10.1016/j.molp.2017.12.007 | Elsevier BV | Molecular Plant |
| 36 | 14675432 | 10.1046/j.1365-313x.2003.01940.x | Wiley | The Plant Journal |
| 38, 44 | 16698923 | 10.1073/pnas.0602469103 | National Academy of Sciences | Proceedings of the National Academy of Sciences |
| 39 | 16698895 | 10.1104/pp.106.081091 | Oxford University Press (OUP) | Plant Physiology |
| 40 | 16157873 | 10.1073/pnas.0506228102 | National Academy of Sciences | Proceedings of the National Academy of Sciences |
| 41 | 15955071 | 10.1111/j.1742-4658.2005.04732.x | Wiley | The FEBS Journal |
| 42 | 11106389 | 10.1073/pnas.260499897 | National Academy of Sciences | Proceedings of the National Academy of Sciences |
| 43 | 22303267 | 10.1199/tab.0142 | BioOne | The Arabidopsis Book |
| 47 | 22303196 | 10.1199/tab.0018 | BioOne | The Arabidopsis Book |
| 50 | 22303270 | 10.1199/tab.0145 | BioOne | The Arabidopsis Book |

OUP 6, BioOne 5, National Academy of Sciences 4, Elsevier 2, Wiley 2, Springer 0. A university text-mining key for
Elsevier and Wiley would reach at most 4 of 19. The Journal of Biological Chemistry paper (16766535) is normally free to
read, so it may not need a key at all. No publisher API was built.

## Jobs 9 and 10: CORE and Crossref free links (pre-flight on the 20 blocked rows, no AI calls)

| source added | commit | before | after | why |
|---|---|---|---|---|
| CORE API v3 (`pdf_core`) | 8d621cc8 | 19 PMIDs blocked | 19 blocked, 0 `pdf_core` | `CORE_API_KEY` is not set in slim/.env, so CORE was skipped. Rerun the pre-flight once the key is added |
| Crossref free links (`pdf_crossref`) | 4c1a28aa | 19 PMIDs blocked | 19 blocked, 0 `pdf_crossref` | 11 DOIs list no free link (Plant Physiology, PNAS, The Arabidopsis Book, JXB). OUP syndication PDFs answer 403 (Cloudflare). Elsevier text-mining links give XML with no body without a key; Wiley text-mining links give 400 and its PDFs 403 |

Job 10 also ranks Europe PMC open-access-subset papers ahead of others when relevance is close (name-only searches);
fixed PMIDs are not affected. The 19 PDFs listed by the pre-flight are still needed.
