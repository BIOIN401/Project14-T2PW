# The standard set, written 2026-12-31 before any run of it

30 well-known pathways whose curated answer exists for the species given. The species is written beside each name as input. Nothing is ever tuned on them.

- **25 from KEGG**: `standard_kegg.txt` (501 to 525), 16 species. The answer is the KEGG module of the pathway, `kegg_answer.json`: its reactions, and whether KEGG lists a gene of the species for each.
- **5 from PathBank**: 401 Ammonia Recycling (human), 403 Pyruvate Metabolism (human), 408 Chorismate Biosynthesis (E. coli), 411 Phosphatidylcholine Biosynthesis and 412 Flavone and Flavonol Biosynthesis (Arabidopsis).
  These five were already run once on `f8af531a` for the model comparison. No code was changed after looking at them.

The names were picked by the main session (AI). Names whose words clash with an earlier test or tuning set were dropped, so the most famous ones (glycolysis, citric acid cycle, cholesterol) are not here: earlier code was tuned on them.
Not checked against the closed list new30: an overlap is possible.

**Read this before using the KEGG score.** The pipeline reads KEGG itself. A high KEGG score shows that it finds and keeps the right record, not that it reads papers well. So each found step is also counted by what backs it: a paper, a database only, or both. PathBank is switched off in these runs, so the PathBank rows are the independent check.

## Marks
- **Found**: a confirmed step of the run with the same KEGG reaction, or the same main compounds in the same direction, as the answer's step. Faded steps are counted apart. Only steps with a gene in the species, or no enzyme, count.
- **Nearly whole**: at least 80% of the answer's steps found. **Half**: 50 to 79%. **Not**: under 50%.
- **Extra**: confirmed steps not in the answer. They are not wrong by that alone: a module is only the main line. They are counted, not judged.
- Expected before the run: at least 15 of 25 KEGG rows nearly whole; no failed run; a paper read in at least 20 of 25.
- Old code against new code: the new one is better when more answer steps are found, no more than 2 rows fall, and extras do not grow by more than 25%.
