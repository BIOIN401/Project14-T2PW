# Job 91: BACKED and COVERED

Branch slim/fetch-j91, head 4f3a40c0. Not pushed, not merged into slim/loop.
Commits: 85ae0fe5, e398c6be (first round), 0bf2edc2 (merge), 333d6781 (four review conditions), f1d3791e (incomplete runs),
90ee8eab (merge of slim/loop with job 95), 4f3a40c0 (A76, docs only).
Lines against slim/loop: t2pw_slim/ +0 -0. tests/ +543 -0 (set/backed.py 359, set/backed_records.py 85, unit/test_backed.py 99).
docs: ERRORS.md +1. No model call. Unit tests on the head: 452 passed, 0 surviving processes.
The brief asked for one script. The database reading now sits in a second file, backed_records.py, to keep both small.

## Definition used
BACKED = solid reactions that pass a, b and c / all solid reactions. Solid = status not "possible" and not a hidden summary step.
Transports are not scored. Each part is pass, fail or cannot. "Cannot tell" (no fail, at least one cannot) is never backed.
The status only picks which steps are scored.

- a. A record or quote on the step is that reaction.
  - Record (KEGG, Rhea, Reactome, Plant Reactome: read again by its id; PlantCyc: the equation in the evidence note): every main
    compound of the inputs on one side and every main compound of the outputs on the other, either direction.
  - Quote: names a main input and a main output. A name inside a longer compound or enzyme name does not count. One side is cannot.
  - A record that does not match a step with a main compound that has no KEGG or ChEBI id is cannot.
  - A side compound is currency (score.py and vendor lists) or a bracketed carrier protein.
- b. Species: a record of that species (Reactome R-HSA, R-ATH, AraCyc), or a quote that states the reaction and names it (or whose
  paper title does), or a KEGG gene for an EC of the matching record, or a spontaneous KEGG reaction. With no EC, or an EC only the
  step claims: a gene for a KEGG reaction of the step's compounds. With no EC at all, else a UniProt enzyme of the species.
  An EC with no gene is fail.
- c. A main input and a main output are reference compounds of the named subject (an all-currency side is not asked).
  Reference: the row's PathBank or set gold steps; KEGG maps and modules whose title is about the name (none: the combined maps
  that name it); Reactome, Plant Reactome and AraCyc pathways about the name. A compound outside it counts when the run's own steps
  that pass a join it to a second reference compound (a skipped intermediate; this decides 41 of 1551 c passes, reviewer's count).
  A compound outside it with no KEGG or ChEBI id is cannot. No reference is cannot. No scope label and no hub count is used.
- COVERED = gold steps found by score.match (the PathBank rules) / gold steps. "Dashed" counts possible steps too.
  Gold: slim/tests/gold for set rows, C:/t/fast/pbgold for numbered rows. No new gold. Equals fastscore/pbscore "found".

Rules of the run: a database that does not answer stops the run with a message and a non-zero exit. A run with agent.jsonl and
no summary.json, or with "status": "incomplete", is not scored and is listed apart. The four saved sets hold no run of either
kind. Hold rows (p_ folders too) are scored only with --hold, totals only, no row named.

## Baseline (saved runs, final code)
| set | rows | BACKED | fail a | fail b | fail c | cannot | COVERED solid | COVERED with dashed |
|---|---|---|---|---|---|---|---|---|
| set32 (ck72) | 32 | 362/506 (72%) | 7 | 4 | 46 | 89 | 215/289 (74%) | 239/289 (83%) |
| pb36 tune (ck72) | 26 | 666/826 (81%) | 23 | 4 | 34 | 100 | 448/672 (67%) | 518/672 (77%) |
| fresh24 (ck72) | 24 | 159/314 (51%) | 10 | 24 | 72 | 57 | 96/277 (35%) | 115/277 (42%) |
| dev24 (dev/ck69) | 24 | 260/369 (70%) | 11 | 2 | 47 | 52 | 110/300 (37%) | 127/300 (42%) |
| four sets | 106 | 1447/2015 (72%) | 51 | 34 | 199 | 298 | 869/1538 (57%) | 999/1538 (65%) |
| pb36 hold, totals only | 10 | 85/126 (67%) | 1 | 0 | 18 | 22 | 50/135 (37%) | 91/135 (67%) |

A step can fail more than one part. Condition 1 moved c fails to cannot; no BACKED or COVERED count changed.
21 of the 34 b fails are one reason in one fresh24 row (an enzyme E. coli has no gene for).

## Smallest change worth trusting
| set | BACKED points | about this many steps |
|---|---|---|
| set32 | 2 | 10 of 506 |
| pb36 | 2 | 17 of 826 |
| fresh24 | 3 | 9 of 314 |
| dev24 | 3 | 11 of 369 |
| four sets | 1 | 20 of 2015 |
Always report counts. The percent rises when steps are only dashed, so a higher percent with a lower backed count is not a gain.
These limits are about noise in comparing two batches. The absolute figure is good to about 5 points (reviewer).

## How much of BACKED rests on the PathBank gold (nogold.py)
Part c takes the row's PathBank gold as proof that a compound belongs. Without any gold in the reference:
| set | with | without |
|---|---|---|
| set32 | 362 | 313 |
| pb36 (23 of 26 rows have gold) | 666 | 649 |
| fresh24 | 159 | 82 |
| dev24 | 260 | 227 |
| four sets | 1447/2015 (72%) | 1271/2015 (63%) |
Half of fresh24's backed count depends on it. A pathway with no PathBank gold will score lower for this reason alone.
Open question for the product owner: may BACKED use the PathBank gold as proof that a step belongs?

## Hand check (first round, before the review)
Raw KEGG, Reactome, Rhea and gene-link pages (raw.py, raw2.py); my verdicts were written before reading the script's.

| round | steps | a | b | c | backed verdict | script / hand backed |
|---|---|---|---|---|---|---|
| 1, first version (seed 91) | 40 | 37/40 | 36/40 | 31/40 | 30/40 | 28 / 36 |
| 2, 20 new after the round 1 fixes (seed 912) | 20 | 20/20 | 18/20 | 15/20 | 16/20 | 11 / 15 |
| round 1 steps, later script (seen) | 40 | 37/40 | 37/40 | 36/40 | 35/40 | 33 / 36 |
| round 2 steps, later script | 20 | 20/20 | 18/20 | 15/20 | 16/20 | 11 / 15 |

Of 44 steps it backed in those 60, I backed 43. It backed 43 of the 51 I backed. So BACKED reads low more than high.
The c column and "6 of 11 c fails were right" were measured before condition 1, which turns some fails into cannot.
Reviewer, 24 other unseen steps: a 24/24, b 24/24, c 22/24, backed 23/24. With my 20 unseen: 39 of 44. 16 of 24 c-only fails
were right. BACKED reads about 3.5 points low.

A third sample of 20 steps failed on a or b (seed 7) found 7 of 10 a fails wrong before fixes (coefficients in names, two-letter
names, shared names, bracketed carriers, compounds with no id). a fails fell from 84 to 51. Those steps are seen.

## What it cannot tell
- Whether a step is in the named pathway when databases have no pathway of that name or draw it differently. Weakest part.
- Direction and stereochemistry (L/D and cis/trans names are joined).
- Whether a quote that names both compounds says one becomes the other.
- Whether the organism in a quote does this natively (an engineered yeast passed b).
- KEGG gene gaps and EC choices decide b.
- Repeats: 101 of the 2015 solid steps repeat another step of their row and count twice (reviewer).
- COVERED knows only the gold steps; two pb36 gold steps are held only by hidden summary steps (reviewer).
- Script noise is about 3 steps; two model runs of the same code were not compared.

## Run it
    M=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW; PY=$M/slim/.venv/Scripts/python.exe; WT=<tree with backed.py>
    PYTHONPATH=$WT/slim PYTHONUTF8=1 SLIM_CACHE_DIR=$M/slim/.cache $PY $M/docs/pwml_recovery_sprint/evidence/bounded_run.py \
      --label backed --timeout 570 --cwd $WT/slim --json C:/t/x.json -- $PY $WT/slim/tests/set/backed.py \
      C:/t/fast/ck72/set32 [more batches] [--detail steps.json] [--hold]
A batch is a folder with runs/<row>/pathway.json. Maps default to fresh24 and dev24 in C:/t/fast; pb36_map.csv is always read.
Cached, a set takes well under a minute. A new batch fetches from KEGG, Rhea and Reactome and takes minutes. Rhea often returns
HTTP 522 and takes about 39 s when it answers. On a stop, run it again (retry.sh does this): answered batches are cached.

## Dead ends
- First reference for c (gold plus exact-title KEGG only) failed 140 of 506 set32 steps, many of them good.
- 30 s request timeout: hold totals failed until the timeout was raised to 90 s.

## Scripts (this folder)
run.sh, retry.sh, py.sh (wrapper), nogold.py, sample.py, raw.py, raw2.py, agree.py, agreefail.py, holdcov.py, hand40.txt,
hand20.txt, handfail.txt, s40.json, s20.json, sfail.json, d_*.json (every step's verdicts), out_*.txt.
