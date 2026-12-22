# Job 70 repair: fix 2 dropped, fix 1 cut (review `C:/t/slimfetch/j70rev/VERDICT.md`)

Branch `slim/fetch-j70b` from 1a23b689. Final sha **ff3b42d3** (ef10271d the fix, ff3b42d3 brings `compounds.py` back to
400 lines). Two commits, not one: my `git commit --amend` was denied, so I did not rewrite history. Squash at merge.
The old branch `slim/fetch-j70` (167dc760) is superseded. Not merged, not pushed.
Lines: t2pw_slim +64 -15 (rejoin.py +52 -3, compounds.py +12 -12), tests +49 -0. About 40 added was the target.

## What is built
`build/rejoin.py join_compounds`, before the step joins:
- the same KEGG id; or, one of them with no KEGG id, the same InChIKey skeleton and a stereo block that agrees or states none;
- a compound whose partners hold two stated stereo blocks or two KEGG ids joins neither, in any list order;
- never the two sides of one step, never a class;
- chebi, formula, charge, InChIKey and SMILES come from one record; another ChEBI id becomes a suggestion;
- the merge itself is `absorb`, taken out of `remerge_same_ids` and used by both.

## Dropped and why
- Fix 2 (steps run backwards): it wrote every joined step reversible (pb14's thioesterase went to the SBML as
  reversible), and gave a step with no EC the other's enzyme. No `_backwards` code remains.
- Coefficient rule: "5 aminolevulinic acid" got coefficient 5.
- Name joins, altogether. The asked rule (both display names equal, case and spacing aside) joins 0 pairs on 234 runs
  (`namerule.py`), because such names are already one compound at merge time. So no name code; "Ala" and "ALA" cannot
  join. **Cost:** L-Ser and l-serine (pb12) stay two, the brief's own example, as do alpha-ketoglutarate,
  5,10-methyleneTHF, 5-aminolevulinic acid (heme) and the bracketed reductase names.

## Replay, 55 rows (`replay_b.py`, `replay_b2.txt`)
"live" undoes what Rhea and UniProt write later, the reviewer's way (approximate).
| view | set | found | extra | solid steps |
|---|---|---|---|---|
| live | pb tuning | 443 to 443 | 324 to 320 | 788 to 779 |
| live | 32 scored | 211 to 211 | 233 to 232 | 500 to 494 |
| finished files | pb tuning | 443 to 443 | 324 to 320 | 791 to 782 |
| finished files | 32 scored | 211 to 211 | 234 to 233 | 503 to 496 |
No found step lost. Live: 5 fewer extras, 15 fewer repeated solid steps. SBML check: 0 problems, both views.
A second rejoin changes nothing. `pw.check()` notices about missing compounds show on 6 live rows for base and new
alike (the undo removes compounds that have checks); none on finished files.
The reviewer expected about 9 fewer extras; the rest came from name joins, which the new name rule removes.
Added steps 0, made solid 0, demoted 0. Removed: only second copies of a step under a second compound record.
Drawing not redone.

## Every compound pair joined
All are in `replay_b2.txt` (`PAIR` lines): the 55 rows and 91 pairs on the reviewer's 179 saved runs. I read them; each
is one molecule. Plant 11's ACP pair is gone. Charge forms (NADH(2-), GDP(3-), ADP(3-)), KEGG duplicates (H+, water,
CO2) and flat-to-stereo records (ureidoglycolate, dihydroorotate, glycerate, retinal with all-trans-retinal only).

## Tests
`tests/unit` 363 passed, 0 survivors. `test_j70.py`: same KEGG id with one record; D, flat, L alanine and flat with two
KEGG ids in every order join nothing; ACP by shared synonym, Ala/ALA and the two sides of a step join nothing.

## Still open
Backwards copies (all of them), split compounds with only a name in common, enzyme complex part reactions.

## Live rows to run
pb36 1, 2, 5, 13, 32; scored aba, ketone, urea, carnitine, catecholamine.

## ERRORS.md row A51 (text only)
| A51 | One step drawn twice: a compound stored as two, or a database step also written backwards | Job 70 replay of 55 rows: split compounds repeat steps | compounds added after the ChEBI join never re-joined; step keys are directed | `rejoin.join_compounds`: KEGG id or InChIKey, never two stereo forms or KEGG ids | Fixed in part: extras 557 to 552 live, found 654 both. Left: name-only splits (L-Ser, l-serine), backwards copies, enzyme parts | part |
