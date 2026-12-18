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
