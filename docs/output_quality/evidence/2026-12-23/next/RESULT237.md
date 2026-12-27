# Job 237: where is the right paper lost?

## Answer
Mostly before ranking: no saved query can return it at all.
Of 40 traced rows, 28 have a right paper. Stage a (no query matches): 19 of 28 (68%). Stage b (matched, but deep in the answer or past 30 judged): 9 of 28 (32%).
Stages c (refused), d (ranked out), e (unreadable), f (source failed): 0 rows. 12 rows have no curated paper that names two steps.
Stage a passes the fixed mark (at least 40% and 8 rows). I found no change that gets most of those papers back, and I do not recommend building one.

## Rows counted
177 rows (newest live run of each name and organism): N (no paper kept) 43, O (papers kept, none on the subject) 21.
Left out: hold rows, job 226 folders, plant100, 43 plant rows under 3 solid steps.
Two departures, both needed:
- 2,127 search.json files come from replays or dry runs that skipped requests (reasons say "in a replay" or "no live request"). They are not our search, so the newest live run is used.
  13 runs with the unmerged word search of jobs 162 and 229 are left out too.
- The first sample of 40 (seed 237) was drawn before that filter. One sampled row (Selenocompound) turned out to keep papers on the subject in its live run; it was replaced by
  Trehalose biosynthesis (seed 237 over the unsampled N rows). Sample: 27 N, 13 O.

## What "right paper" means here
Cited by the PathBank pathway reference list, the Reactome literature of the same pathway, a UniProt or Rhea record of an enzyme of the known steps, or a KEGG reference in cache,
and its title and abstract name at least two steps. My reading. I took up to 3 per row from a screen by enzyme and compound names, so a row may have more.
The row's stage is the furthest any of its right papers got. For stage a rows I also asked every saved query for 184 other cited papers the screen marked:
only row 35 had matches (10), and by title none names two steps.
Where PathBank has no pathway of that name, "known steps" are the run's own solid steps (rows 3, 9, 13, 14, 15, 23, 24, 30, 32, 34, 36, 37, 38).
Where the run's exact Reactome name match found nothing, I picked the Reactome pathway by hand (more.py, list RX). Row 17's pick (carnitine shuttle) is not the same pathway and is not counted.

## Table
Stage letters in brackets are per right paper, in order. b25 = a saved query matches it but it is not among the candidates; b30 = candidate past the 30 judged.
"Paper says instead" is from title and abstract; "organism no" = the query's organism clause does not match the paper's record.
"Reach" = the PMID is in the run's own database answers: before the search (KEGG frame, Reactome, enzyme names) or later (UniProt entries of the run's proteins).

| row | pathway | group | right paper (PMID, record) | stage | paper says instead | reach | proof |
|---|---|---|---|---|---|---|---|
| 0 | Threonine and 2-Oxobutanoate Degradation (human) | N | 728468, 6414460 (Reactome) | a (a, a) | catabolism of threonine, enzyme names; organism no (guinea pig, rat) | no | trace/00.json |
| 1 | Phytanic acid peroxisomal oxidation (human) | N | 11341778 (Reactome) | a | pristanal dehydrogenase, alpha-oxidation; organism no | no | trace/01.json |
| 2 | Butyrate Metabolism (human) | N | 9380443 (UniProt) | a | ketone body utilisation enzymes; organism no | no | trace/02.json |
| 3 | Enterocyte cholesterol metabolism | N | none found | | | | refs/03.json |
| 4 | N-Acetylneuraminate, ManNAc and GlcNAc Degradation (E. coli) | N | 9864311 (PathBank, UniProt), 15007099 (PathBank) | a (a, a) | "utilization of amino sugars", "sialic acid metabolism" | no | trace/04.json |
| 5 | Adenosine Nucleotides Degradation (E. coli) | N | none found | | | | refs/05.json |
| 6 | Cholesterol metabolism with Bloch and Kandutsch-Russell (human) | N | 38297130 (UniProt) | a | 7-dehydrocholesterol and ferroptosis, "distal cholesterol biosynthesis"; organism no | later | trace/06.json |
| 7 | Retinol metabolism (human) | N | 16116091 (Rhea, UniProt), 10681376 (UniProt), 9767084 (Rhea) | b (b25, b25, a) | | before | trace/07.json |
| 8 | O-Antigen Building Blocks Biosynthesis (E. coli) | N | 7559340, 8083170 (Rhea, UniProt) | a (a, a) | dTDP-rhamnose biosynthesis, GlmU activities | no | trace/08.json |
| 9 | Spermidine biosynthesis (Arabidopsis) | N | 28716421 (UniProt) | b (b25) | | later | trace/09.json |
| 10 | 1,6-Anhydro-N-acetylmuramic Acid Recycling (E. coli) | N | 15901686 (PathBank, Rhea, UniProt) | a | "recycling of the anhydro-... acid derived from cell wall murein" (name in other words) | no | trace/10.json |
| 11 | Phylloquinol biosynthesis (Arabidopsis) | N | 26023160 (PathBank, Rhea, UniProt) | a | "vitamin K1 biosynthesis" (other name) | later | trace/11.json |
| 12 | Allantoin Degradation (Anaerobic) (E. coli) | N | 10601204 (PathBank, UniProt) | a | "assimilation of allantoin" (name in parts) | later | trace/12.json |
| 13 | IDO metabolic pathway | N | none found | | | | refs/13.json |
| 14 | Fatty acid degradation | N | none found | | | | refs/14.json |
| 15 | Synthesis of acylcarnitines (human) | N | 11257506 (Reactome) | a | carnitine transfer and transport; organism no | no | trace/15.json |
| 16 | Oxidation of Branched-Chain Fatty Acids (human) | N | 11341778 (Reactome) | a | alpha-oxidation of phytanic acid; organism no | no | trace/16.json |
| 17 | Transfer of Acetyl Groups into Mitochondria | N | none found | | | | refs/17.json |
| 18 | Beta Oxidation of Very Long Chain Fatty Acids (human) | N | 10407780 (PathBank) | a | disorders of mitochondrial beta-oxidation; organism no | no | trace/18.json |
| 19 | Taurine and hypotaurine metabolism (human) | N | 20162368 (Reactome) | b (b25) | | no | trace/19.json |
| 20 | Valine, leucine and isoleucine degradation | N | none found | | | | refs/20.json |
| 21 | Lipopolysaccharide Biosynthesis III (E. coli) | N | 2203778, 10092655 (PathBank, Rhea, UniProt) | a (a, a) | "biosynthesis of lipid A" (part of the pathway) | no | trace/21.json |
| 22 | D-Glucarate and D-Galactarate Degradation (E. coli) | N | 9772162 (PathBank, Rhea, UniProt) | a | "(D)-glucarate/galactarate catabolic pathway" (same subject, other words) | no | trace/22.json |
| 23 | Acylcarnitine synthesis (human) | N | 11257506 (Reactome) | a | as row 15 | no | trace/23.json |
| 24 | Trehalose biosynthesis (yeast) | N | none found | | | | refs/24.json |
| 25 | Epoxysqualene biosynthesis (Arabidopsis) | N | 8631820 (PathBank, UniProt) | a | farnesyl-diphosphate synthase genes, "isoprenoid biosynthesis" | no | trace/25.json |
| 26 | Fatty acid biosynthesis (human) | N | 8962082 (Rhea, UniProt) | b (b25) | | no | trace/26.json |
| 27 | Lactose Synthesis | O | none found (806951 has no abstract) | | | | refs/27.json |
| 28 | Lipopolysaccharide biosynthesis (E. coli) | O | 7543480 (UniProt) | b (b25) | | no | trace/28.json |
| 29 | Clomipramine Pathway (human) | O | 2044329 (PathBank) | b (b25) | | no | trace/29.json |
| 30 | Glycerol biosynthesis (Arabidopsis) | O | none found | | | | refs/30.json |
| 31 | Glutamate Metabolism (human) | O | 10037775 (Reactome) | b (b25) | | no | trace/31.json |
| 32 | Octadecanoic acid biosynthesis | O | none found | | | | refs/32.json |
| 33 | Selenoamino Acid Metabolism (human) | O | 6456763 (Reactome, Rhea) | a | "enzymatic synthesis of selenocysteine in rat liver"; organism no | before | trace/33.json |
| 34 | Drug metabolism - acetaminophen (human) | O | 23462933 (Reactome) | a | "metabolism and disposition of acetaminophen"; organism no | no | trace/34.json |
| 35 | Citric acid cycle (human) | O | 9792662, 15987702 (Reactome) | a (a, a) | citrate synthase and malate dehydrogenase (pig), "Krebs cycle intermediates" | before | trace/35.json |
| 36 | Hexadecanoic acid biosynthesis | O | none found | | | | refs/36.json |
| 37 | Tryptophan biosynthesis (Arabidopsis) | O | 7773017, 7890741 (UniProt) | b (b25, b30) | | later | trace/37.json |
| 38 | Oxalic acid biosynthesis (rice) | O | none found | | | | refs/38.json |
| 39 | Pterine Biosynthesis (human) | O | 10727395 (PathBank, Reactome) | b (b25) | | no | trace/39.json |

## Counts
- Right paper found: N 20 of 27, O 8 of 13. Total 28. No curated paper: 12 rows (3, 5, 13, 14, 17, 20, 24, 27, 30, 32, 36, 38).
- Stage: a 19, b 9 (b25 in all 9; row 37 also has a b30), c 0, d 0, e 0, f 0.

## Stage a: what was tried on the 19 rows (alt.json, no model)
| way to reach the paper | result |
|---|---|
| the word query of jobs 162/229, organism kept (Europe PMC) | in the first 25 for 2 rows (10, 12); row 4 at position 50; the rest do not match |
| bare target names without the organism | matches 1 right paper (9792662, row 35) |
| names from the run's own solid steps (frame_names), organism kept | in the first 25 for 1 row (22, position 17) |
| PMIDs cited by the run's own records, before the search | 2 rows (33, 35) |
| the same, with UniProt entries of the run's proteins | 5 rows (6, 11, 12, 33, 35) |
The paper names the steps, a part, or another name; organism clause fails in 11 of the 19.

## Stage b (below the mark, 32%; no build proposed)
The bare target and frame queries answer thousands of papers (4,000 to 68,000 for rows 26, 28, 31), so 25 is a thin slice.
PubMed's default order differs from its relevance order (alt.json): with sort=relevance the right paper would be in the first 25 for rows 9 (23), 29 (6) and 39 (16).
3 of 9 rows. It would change candidates on every row, so it needs its own measurement.

## Was a curated list within reach of the run?
8 of 28 rows: before the search 3 (row 7 from KEGG enzyme records, rows 33 and 35 from Reactome literature), only after extraction 5 (rows 6, 9, 11, 12, 37, UniProt).
Lower bound for "later": many newest runs hold no UniProt accession. Rhea answers were not checked. The run asks for no KEGG map record, so no map REFERENCE is in its answers.

## Smallest general change for stage a, and why not to build it
Change: keep the PMIDs that the frame's records cite (lookup/reactome.py, the Reactome reaction records and the KEGG enzyme records) and hand them through inputs/name_search.py to
inputs/search.py find_papers as candidates, judged by the same relevance call. About 30 lines.
Gain measured: 2 of 19 stage a rows (plus row 7 in b). Below what the cause would need.
Cost: at most 30 extra relevance calls a row if they get their own cap (396 over the 40 sampled rows, 210 over 20 good rows); none if they share the cap of 30, but then they push other papers out.
New candidates it would bring (the possible wrong ones): 1,380 over the 40 rows (15 rows), 855 over 20 rows that keep a good paper today (7 rows).
With UniProt after extraction: 2,042 and 2,295, and it needs a second search pass in run.py.
How many the relevance call would pass is not known (no model call). Good rows: good.json.

## Verdict against the marks
One cause reaches the mark (stage a, 19 of 28). It is one stage with several wordings. No tested change recovers more than 5 of its 19 rows. Build: none.
For NOW.md, one sentence to test next: the cited papers name steps, not the pathway, so a search that starts from the pathway's name cannot find them.

## ERRORS row (text only, not committed; the brief gave no number)
| Axxx | The paper a curated record cites is not returned by any query | job 237: 19 of 28 rows with such a paper, no saved query matches it; 9 deeper than 25; none refused | queries ask the name or bare target as a phrase plus the organism; the paper names steps or another name | measured only, no build |

## Not checked
- KEGG map REFERENCE lines: only 9 cached KEGG map answers carry any; no sampled row matched one by name. So KEGG map literature is effectively not measured.
- Right papers are not exhaustive (up to 3 a row, screened by names). A cited paper the screen missed could move a row from a to b.
- "No curated paper" rows: reviews of the pathway with no two steps named in the abstract exist for rows 14 (11826276) and 20 (30485760).
- Europe PMC and PubMed were asked today, not on the run's day. OpenAlex queries are rebuilt from search.py, not saved in search.json.
- Kept papers were judged on or off the subject mostly by title (abstract for 8 rows). Saved queries were not rebuilt with today's code.
- Rule note: inv.py opens every search.json to read its name, so hold-named files outside hold folders were parsed (282) and dropped unprinted.

## Scripts (C:/t/slimfetch/j237, each through bounded_run.py, 0 survivors; run.sh)
inv.py (rows), resample.py and sample_v1.json (sample), titles.py and abs.py (off-subject reading), refs.py and more.py (curated PMIDs, refs/), abstracts.py, score.py and t.py and ab.py (screen and reading),
right.json (my picks), trace.py (trace/), other.py, overlap.py, alt.py (alt.json), reach.py and via.py (reach/), good.py (good.json), count.py (count.txt).
No code changed, no commit. tests/unit on 7256024c in wt237: 696 passed, 0 survivors. No model call, no KEGG request.
