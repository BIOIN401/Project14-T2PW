# Job 279: a molecule's name is its name (H10 built, H11 not built). Labels and judgments are AI-made.

Cause: `CAUSE.md`. Commits on slim/fetch-j279: 73d0da46 (code, test), a78e9923 (ERRORS rows H10, H11). Not pushed.

## H10, built
`reactome.molecule_names`: a `phys-ent-participantNNN` entry is skipped for the name, and written as the name in the synonyms (positions kept,
so the joins that read the first few synonyms see the same list length). No list, no new request.
Lines: `t2pw_slim/` +11 -2, `tests/` +9 -1.

| Mark | Result |
|---|---|
| M1 | pass. Cache-only replay of the three database frames on an empty pathway: s_aba and s_phaseic get `(+)-abscisate` (record R-ALL-1130649, ChEBI:37569). Oxygen (R-ALL-1250412, ChEBI:15379): the record now yields `dioxygen`; the replay already named that box from an earlier step, so oxygen is shown by the function on the record |
| M2 | pass. 217 pool rows: 167 strings match (2 names, 165 synonyms, 16 rows), all `phys-ent-participant` plus digits; 0 other `phys-ent` strings. 15 cached records change name, all placeholder to a real name (`marks.out`) |
| M3 | pass on the replay: apart from synonyms and the two names (also inside evidence notes), the two dumps are equal |
| M4 | pass: no request added; 0 cache misses in either replay |
| M5 | pass: 741 unit tests, 0 surviving processes |

Count before and after: the saved rows are not rewritten (2 names before). By replay of the two rows: 2 placeholder names before (participant82641, in each), 0 after.

## H11, not built (a no at M3, and the restore is not safe)
Tried as scratch only (`h11_mend.py`, `h11_try.py`, `h11_try.out`): read each control character back from the text the model was given,
one reading or nothing.
- It mends most: g_82 8 of 8 names get a letter, s_cysteine 6 of 7.
- **One of them is likely wrong.** g_82 steps 3 and 4: the model's quote ends "carotenes like X-carotene", the paper says
  "like alpha-carotene and beta-carotene". The read-back gives alpha. The same reply uses the same code for beta elsewhere.
- M3 fails in any version that works: in saved g_82 one box (`c5`) stands for zeta- and beta-carotene (reactions r3, r4, r5, r7; r4 is c5 to c5).
  Restoring splits it, which changes steps. Restored enzyme names (gamma-lyase) would also change which ids are looked up (not run).
So U+FFFD stays. It says honestly that a letter is lost. A possible other route, not tried: ask the model again when a reply holds control
characters (costs a model call).

## Scripts
`scan.py` (pool strings), `rec.py`, `fffd.py`, `car.py`, `q.py`, `raw.py`, `cys.py`, `ph.py` (cause), `replay.py` + `cmp.py` + `marks.py`
(marks; `before.json`, `after.json`), `edit.py`, `errors.py`.
