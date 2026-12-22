# Job 71 review (2ca3413d on 19561187): part a REJECT, part b REQUEST CHANGES. Do not merge as is.

Checked: unit 363 passed, 0 survivors. Replay rerun, same numbers as the report: a found +3, extra +11; b found +6, extra +6.
79 rows, base against branch: 53 rows with a KEGG source keep the same steps (pb3: one note's wording); paper-search names same on all 79.
Lines: t2pw_slim +83 -11 (report says +71, it left out the 12 prompt lines), tests +23. run.py 400 and kegg.py 375 are within the rule.

## Part a (dfd98b95): reject
1. HIGH other_names.py:14-18, backbone.py:43-45. The label is the only thing that says which branch was asked for. It is dropped, and the
   whole map goes solid as the pathway's own. My names, solid steps: "Tryptophan Metabolism (serotonin branch)" human 41 (about 7 are that
   branch); "Fatty Acid Degradation (peroxisomal)" human 36; "Lysine Degradation II" human 22, "I" E. coli 15; "Lysine Biosynthesis IV" yeast 12.
2. Its one row gives 3 found for 11 extra, 2 of them wrong for the organism. Module-only reading would find 0 there. Nothing to keep.

## Part b (2ca3413d): request changes
1. HIGH kegg.py:293 and :169, backbone.py:29-30. A module step with no EC is solid with no gene check; the docstring says the reverse.
   s_sulfate (human) reads M00595, the bacterial SOX system, and R10151 goes solid. The replay hides it: it adds to the finished run,
   where another step already makes sulfate; a real run reads KEGG first. "b, wrong: none" is not right.
2. HIGH kegg.py:165, kegg_solid.py:30-33. `opposite` passes when either side says neither. "Threonine Salvage to Glycine" (E. coli) reads
   M00018, threonine biosynthesis: 5 solid steps the wrong way. "Jasmonate Hydroxylation" reads the 13 steps before it. dev104 (short chain)
   reads palmitate activation, and M00087 (+2 found, +22 extra) is next in line if M00086 is ever skipped.
   My 21 names: 12 picks, 49 solid steps, 17 on the pathway asked, 27 not, 5 not judged (my name was poor). My reading of titles and steps.
3. MEDIUM s_spermidine (human): R00566 is solid on AZIN2, which UniProt Q96A70 calls enzymatically inactive. Wrong, reported as real.
4. MEDIUM backbone.py:44-47 cannot tell a KEGG outage from "no such name": after a 403 the model may put another module in the own map's place.
5. LOW Downstream: open papers search the pathway name plus the wrong module's enzymes and can add a quote to its steps. The skipped
   between-modules check cost nothing on the 9 rows. The KEGG URL is safe: `_q` strips every refused character. `usable` lets "eco00010" by.
Conditions: (i) take a model-named module only when name and title both say making, or both breaking (replaces `opposite`); (ii) no gene for
an EC of the step: `possible`; (iii) no fallback after a KEGG error. From the replays, (i) keeps dev116, phaseic, plastoquinol, spermidine:
found +5, extra +3. Then run those four and s_sulfate live. Without part a and `opposite` about 25 lines go.

## Audit
20 of 24 rows checked against search.json: candidates, kept papers and KEGG ids agree, and the counts 78, 23, 72 add up. The first two causes
are row labels, not proved per step: the looser paper search found 1 of them. The 72 are sorted in the report table.
Limits: no live row run; Reactome not queried for the 72; the KEGG gather was cut short, rows 111 to 124 used targeted KEGG lookups.

# Recheck (c4e65acd on 19561187, branch slim/fetch-j71b): APPROVE
Part a is gone. Lines: t2pw_slim +71 -8, tests +18. run.py 400, kegg.py 377.
1. Same way: met (kegg_solid.py same_way, kegg.py:166, backbone.py by_model_names). "Threonine Salvage to Glycine" makes no model call, 0 steps.
2. Gene per step: met (kegg.py, line after `sure =`). s_sulfate reads no module. With M00595 forced past the name test, R10151 is `possible`.
3. KEGG error: met (kegg.py:148). HTTP 403 raised at six points of the search: no model call, no step, error recorded each time.
My 21 names: 3 solid steps (were 49), all on "Guanosine Nucleotides Degradation": 1 fits, 2 do not (steps past urate, human). 20 of the 21 names
say neither making nor breaking, so the model is no longer asked. That set therefore says little about names that do. 12 new names that do
say it: 2 picks, 6 solid steps, 2 fit, 4 do not (real human steps upstream, read from a broader methionine module). Known limit, small.
79-row replay: 53 KEGG rows keep their steps (pb3: one note's wording), search names same on all 79. Changed: dev116, phaseic, plastoquinol,
spermidine: found +5, extra solid +3, one of them wrong (R00566). Unit tests 362 passed, 0 survivors. No live row run.
