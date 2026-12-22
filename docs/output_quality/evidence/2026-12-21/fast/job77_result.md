# Job 77 result: the KEGG id a compound lacks, from its ChEBI relatives

Commits on `slim/fetch-j77`, not pushed, head `0b3b071d`: `f9edee1e` (code and test), `fe8f87a3` (ERRORS A58),
`1bc34b25` (merge of `slim/build-kdfkfd` 7c5f89a6, only ERRORS.md conflicted), `566fd292` (review fixes), `0b3b071d` (A58 numbers).
Lines against 7c5f89a6: `t2pw_slim/` +35 -5, `tests/` +37. `tests/unit` 398 passed, 0 survivors. No file over 400.

## After review (APPROVE WITH CONDITIONS, `C:/t/slimfetch/j77rev/VERDICT.md`)
- `kegg_link.py` and `kegg_cpd.py` now read the KEGG id in `is_currency`, so "ATP(4-)" or "ADP(3-)" with a new id is not
  a main compound. One literal test. "hydrogenphosphate" still passes as a main compound.
- `family_kegg` counts a KEGG id on the compound's own entry with its relatives' (`| {n}`).
- No new full replay. The reviewer ran the first fix on the 10 rows concerned: exactly the 3 nucleotide joins go
  (dev24/112 R00122, R00183, R00188) and no other pick changes. The numbers below take that off the replay.

## Built
`chebi_pick.family_kegg`, run last in `annotate`. A compound with a ChEBI id and no KEGG id takes the one its conjugate
acids, bases and tautomers hold, two links out (the radius the pipeline already merges at), when there is exactly one.
Never over an id, never an id another compound has or two would take. Evidence names the ChEBI record it came from.
Placed after PathBank so no other lookup changes. `compounds.py` is not touched.
`look_up_added` does not call it: the compounds a KEGG stage adds already carry a KEGG id.

## Sulfite, the general reason
Sulfite -> hydrogensulfite (C11481) -> sulfurous acid (C00094): two KEGG entries in one charge family. Direct relatives
show one id, two links show two, so nothing is taken. No KEGG call is needed.
"KEGG's entry lists another ChEBI id" cannot be the test: none of the 84 candidates' KEGG entries lists our own id.

## Replay
Full `run()` on 106 rows, base d28f029f against the change, HTTP and LLM replies from cache (`full.py`, `compare.py`).
It runs every later stage, the between-check included, which a replay on finished output would miss.

| set | solid found/extra | dashed found/extra |
|---|---|---|
| fresh24 (23 rows) | 83/197 -> 83/197 | 53/226 -> 53/231 |
| dev24 | 117/257 -> 118/257 | 31/344 -> 32/347 |
| pb36 tuning (23) | 448/333 -> 448/333 | 157/505 -> 158/505 |
| set32 | 215/235 -> 215/235 | 60/430 -> 61/430 |

## Every solid step that changed (2)
- Added, dev24/104: (2E)-butenoyl-CoA + H2O -> (S)-3-hydroxybutanoyl-CoA, R03026 (KEGG module, crotonoyl-CoA now matched).
  Right biology (beta-oxidation hydration, S form). The scorer calls it extra: PathBank writes the step the other way.
- Extra to found, dev24/112: ATP + SeMet + water -> AdoSeMet (Reactome, Rhea). Right; it was already solid.
No solid step lost or turned.

## Dashed steps that changed
- Right, found by the scorer: dev24/104 R01975; dev24/112 R09365; set32 kdo R03351; pb36/1 R01660 (a real step; the
  scorer matches it to 1,3-bisphosphoglycerate -> 3-phosphoglycerate).
- Real, not in PathBank or not matched: fresh24/207 R02239 (PathBank has it under lipid names), R03361, R03332, R10952
  (last two are phospholipase C, off route); dev24/112 R00258, R04931, R04941 (off route or doubtful in human);
  pb36/17 R01117. The 3 nucleotide joins on dev24/112 are gone since the review.
- Wrong: fresh24/217 R03596, written H2Se -> selenite, against the pathway (KEGG's written direction, possible only).
- pb36/17: a duplicate `CMP-N-acetylneuraminate` that a KEGG stage had added is gone; R04630 now uses `CMP-Neu5Ac`.
  R04647 (dashed, not in PathBank) falls past KEGG connect's cap of 10, because R01117 sorts before it.

## New ids: 70, all right by KEGG's own names, 0 wrong
Full list (name, ChEBI, KEGG, source record, rows) at the end of `compare.out`; KEGG names from `names.py`.
Sulfite and DMAPP get none. No id a later stage used to set differs, and no new shared id (`kdiff.py`).
Note: `aspartate` with no stereo gets C16433 (KEGG "Aspartate"), not C00049. Right identity, and few reactions use it.

## Verdict
Pays, but small: 1 wrong dashed step against 1 right solid step added and 3 more dashed found. Scorer solid extras flat.
The main gain is ids, joins and gene checks, not the score.

## Limits
- No model call. A cache miss fails that call in base and variant alike: `agent-2` (search loop) 6 rows, `names-1` 5,
  `rhea-pick-2` 2, `relevance-1` 1. fresh24/224 fails in both and is not compared. Such rows differ from their saved run.
- OpenAlex and HMDB were not asked and no PDF downloaded, both sides. KEGG and ChEBI at most 1 a second, no 403 from them.
- Hold rows and `.env` were not opened by me; the replay loads `.env` for CORE and Unpaywall, with the model key blanked.
- Live rows not run. If run: dev24 104, 112; fresh24 207; pb36 13, 17; set32 urea, ketone.

## Scripts (this folder)
`run.sh` bounded wrapper, `chain.sh`, `full.py`, `common.py`, `compare.py`, `kdiff.py`, `names.py`, `cand.py`, `fam.py`,
`apply.py`, `errors.py`. Replay output in `C:/t/j77/full/{base,var}`.
Dead end: a replay on finished output only; it hides the between-check and sees KEGG-added duplicates as taken ids.
