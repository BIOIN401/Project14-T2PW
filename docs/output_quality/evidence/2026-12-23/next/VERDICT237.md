# Job 237 review: where is the right paper lost?

**Verdict: APPROVE WITH CONDITIONS.** The measurement is honest and repeatable, and "build none for stage a" stands.
Two of my ten rows sit in the wrong stage. The stage b total is 11 of 28, not 9, one row below the brief's mark.
Correct the counts and the closing sentence before anything goes into NOW.md or ERRORS.md. No code, so nothing can break.

## The ten rows (seed 90210 over the 28 rows with a right paper)
Every saved query was asked again with the PMID first (a new request form, so not the coder's cached answers), each with a control.
Each control came back 1, so a "no" is a real no.

| row | paper | cited by the named record | names two steps | coder | mine |
|---|---|---|---|---|---|
| 1 Phytanic acid | 11341778 | yes, Reactome | yes | a | a |
| 6 Cholesterol, Bloch and K-R | 38297130 | yes, UniProt O75845 | yes, though its subject is ferroptosis | a | a |
| 8 O-Antigen blocks | 7559340, 8083170 | yes, UniProt and Rhea | yes | a | a |
| 10 Anhydro-MurNAc | 15901686 | yes, UniProt and Rhea | yes | a | a |
| 21 LPS III | 2203778, 10092655 | yes, UniProt and Rhea | yes | a | a |
| 23 Acylcarnitine synthesis | 11257506 | yes, Reactome | yes, weakly | a | **b**: another cited paper is matched |
| 25 Epoxysqualene | 8631820 | yes, UniProt | yes, one enzyme with two condensations | a | a |
| 28 LPS biosynthesis | 7543480 | yes, UniProt | yes | b25 | b, but **b30** by the coder's own "furthest" rule |
| 33 Selenoamino acid | 6456763 | yes, Rhea and Reactome | yes, but a rat study | a | **b**: another cited paper is matched |
| 37 Tryptophan | 7773017, 7890741 | yes, UniProt | yes | b | b |

- Papers: all 14 are cited by the record named, and all 14 stages repeat.
- Rows by stage letter: 8 of 10 agree. The mark (at least 8) is met with nothing to spare.
- PathBank reference lists were not read again. The four PathBank papers in my ten are also cited by UniProt.

## Findings

### 1. Rows 23 and 33 are stage b, not a (RESULT.md table; score.py `terms`, other.py)
The report says that among the other cited papers of stage a rows, only row 35 had matches.
That is true only of the 184 papers that passed the name screen. I asked for every cited paper with an abstract, with no screen.
- Row 23: 10856709, a review cited by Reactome R-HSA-200425. It names CPT I, the translocase and CPT II. The saved `pubmed_target` query matches it. Not among the 73 candidates.
- Row 33: 38159853, human, cited by Reactome R-HSA-2408541. It names the TPMT and INMT steps, both solid steps of the run. The saved `pubmed_frame` query matches it at rank 46 of 198. Not among the 58 candidates.
- Why the screen missed them: it drops short compound names and needs UniProt accessions, which many saved runs do not hold.

Corrected: **a 17 of 28 (61%), b 11 of 28 (39.3%)**. Stage a still passes the mark. Stage b misses 40% by one row.
Row 2 could be that row: 24757212 and 19222573 are cited by PathBank and matched by `pubmed_target`, but they describe gut bacteria. I left row 2 in a.
Smallest fix: correct the two rows and the totals, and say b is at the edge of the mark, not plainly below it.

### 2. The two groups fail in different ways, and the report does not say so
| group | rows with a right paper | a | b |
|---|---|---|---|
| N, no paper kept | 20 | 15 | 5 |
| O, only off-topic papers kept | 8 | 2 (34, 35) | 6 (28, 29, 31, 33, 37, 39) |

No paper kept: mostly no query matches. Off-topic paper kept: mostly the right paper is matched but buried. Six rows is under the 8-row mark, so this is a lead only.

### 3. "b25 in all 9" hides papers already in hand and never judged
overlap.py printed this and RESULT.md leaves it out. In row 28, eleven cited papers were saved candidates at places 34 to 135, after the 30 judged.
18776015 (place 34, cited by UniProt) names two steps of the pathway in E. coli. Most of the 30 judged were general microbiology papers.
So rows 28 and 37 were lost at the cap of 30, not at the 25 per source.

### 4. "Organism clause fails in 11 of the 19" holds for Europe PMC only (trace.py `parts`)
PubMed's organism clause matches the right paper in 8 of those 11 rows. It fails for rows 0 and 33 and for one of the two papers of row 35.
Do not build on the organism clause from this table.

### 5. The sentence offered for NOW.md does not follow from the job's own test
It says a search that starts from the pathway's name cannot find these papers. That points to a search by step names.
The job tried that: 1 of 19 rows in Europe PMC. I added PubMed: rows 1 (rank 14) and 22 (rank 12). So 2 of 19.
The word query in PubMed puts rows 10 and 12 in the first 25, the same two rows as Europe PMC.
Say instead: neither the pathway's name nor its step names bring back most cited papers. For off-topic rows the right paper is matched but buried.

### Notes
- Row 23's saved target query also searched "AdoMet" and "SAMe", taken from ChEBI as names of acylcarnitine. PubMed reads "SAMe" as the word "same": 884,872 papers against 1,856 for acylcarnitine.
  Most of the 30 judged there were unrelated. Taking the two names out does not by itself bring 10856709 into the first 25 (rank 42 among reviews by relevance).
- Several target names are not molecules: "of acylcarnitines", "ido metabolic", "drug - acetaminophen", "lipopolysaccharide iii", "cholesterol with bloch and kandutsch-russell pathways". Real faults in inputs/target.py.
  The word query replaces such names and still reached only rows 10 and 12, so no evidence that a fix finds the cited papers.
- The brief's saved case, PMID 26443361, is not mentioned in RESULT.md. No saved query of row 22 matches it (a), and no record read by the job cites it.
- Row 33's chosen paper is a rat study. The brief asked for the right organism. 38159853 is the better one.

## Runs left out: fair
| left out | files | effect |
|---|---|---|
| replays that skipped requests | 2,127 | no row lost; one row moved from N to kept (Selenocompound); one other row's kept papers changed |
| unmerged word search | 13 | no row lost |
| hold names and hold folders | 282 and 75 | required |
| job 226 folders and plant100 | 72 | required; skipped by path, not opened by me |
| plant rows under 3 solid steps | 43 rows | required; not looked into |

My own count gives the same 220 rows, then 177, with N 43 and O 21.

## Rows moved or replaced: fair
- Seed 237 repeats the first draw, the one replacement (Selenocompound to Trehalose) and the 20 good rows exactly.
- Only one place changed. No row moved between N and O. All 40 rows point at their newest live run.
- The filter came after a first trace had been run (first trace 20:04, filter 20:05, final trace 20:06, by file times). The report says it came after the draw, not after a trace.
  It has a stated reason and changed one row, so I see no sign of picking, but it should be said.
- The replacement has no right paper, so it did not raise stage a.

## Counts that repeat
- count.py repeats every total in the report, including the 1,380 and 855 new candidates.
- KEGG answers missing from the cache in the reach test: 0 for all 60 rows. The report does not say this, and it supports the "before" count.
- Unit tests on wt237 at 7256024c: 696 passed, 0 survivors. Worktree clean.
- Lines added and removed: t2pw_slim/ 0 and 0, tests/ 0 and 0.

## Steps gained and lost
None. No code changed.

## Not proven
- Group O may be short by a few rows: by title, Glycolysis, Starch and Sucrose (E. coli) and Uridine also keep papers off the subject. Abstracts not read.
- PubMed's relevance order may help stage b. The coder found 3 of 9 rows (9, 29, 39). For my two added rows it does not reach the first 25 of the plain queries.

## Not checked
- The other 18 traced rows, apart from the unscreened match over all stage a and "none found" rows.
- PathBank reference lists, the organism of every cited paper, and whether the relevance call would pass any of them (needs a model).
- The unscreened match was read by title, then abstract for the likely ones. A further paper could move one more row to b.

## How this was run
No model call, no KEGG request, no closed folder opened. 26 bounded runs, 0 survivors.
Two scripts took longer than the minute asked (about 4 minutes together), and a few of my free requests overlapped with them.

## For the product owner
Nothing must be decided now. If a next job is wanted, stage b in the off-topic rows is the better lead: the right papers are matched, and some were already candidates.
