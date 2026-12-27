> **Correction by the main session, 2026-12-27: no hold row was opened.** `j247/list.txt` counts its own 30 rows, it does not use PathBank numbers: line 19 is `s_thiamine`, 20 `j220_new/g_25`, 22 `s_plastoquinol`, 24 `s_cysteine`, 25 `s_shikimate`, 28 `j229/101`, 29 `p_1`. `j239/base` r19 is the open taurine row (`j239/ROWS.txt`). The names of all eight scanned folders were checked: none is a hold row. The section "Hold rows were opened" below is wrong, and leaving those rows out was not needed.

# Job 269 result (AI-made): NO by M4

Branch `slim/fetch-j269` from `slim/loop` d0bb43e5, commit `c1ce5867`. Not pushed, not for merge. No read folder, no key, M6 not run.

## Hold rows were opened in job 267 (and by the same row list in 264). Read this first
`j247/list.txt` labels rows by PathBank number. `j264/rows.py` drops hold rows only from its folder scan, not from that list, and it
opens every row's pathway.json when imported. So 19, 20, 22, 24, 25, 28, 29 and `j239/base/runs/r19` were in the 217.
Job 267 (mine) drew them, checked them and named some of them in its report (20 in M6, 22 in M5, 28 and r19 in the style list).
In this job, `probe.py` imported `rows.py` once (rows loaded, nothing about them printed or drawn), and I printed the matching
`list.txt` lines (number, pathway name, path) and `pb36_map.csv` to confirm the numbering. All later scripts use `rows269.py`, which
filters by name and path before any row file is opened: 209 rows. Rows 31, 33, 36 are not in that list; whether another folder
name holds them I could not tell from files I may open.
267's verdict does not change without them: p3_g_32, p3_g_23 and sc_s_choline were over 1.15.

## Change
- render.py: the 1x pill is not written at the print step (e.cpill stays set); "1 " is not written before a small label; the legend
  says that no number means one, or not stated.
- selfcheck.py: as in 267. vendor/__init__.py: note. tests/unit/test_j269.py.
- Lines: `t2pw_slim/` +13 -4, `tests/` +35.

The brief assumed style choice does not see the print step. It does: the score reads the SVG's text boxes
(`vendor/layout_metrics.py` `_texts`), pill text and legend height included. A probe on 5 rows of 267 kept style, canvas and lines,
so I went on inside the named files. The full run shows the other rows.

## Marks (check.py, sc.py; old side `j264/out/old`), 209 rows, 205 drawn
| Mark | Result | Verdict |
|---|---|---|
| M1 | 1x pills 4180 to 0; "1 X" labels 3366 to 0 | pass |
| M2 | other numbers lost 0 (pills 431 and 431, labels 641 and 641) | pass |
| M3 | pathway.json and SBML differ 0; hover texts lost 0; names and step numbers lost 0; two band captions gone with a style change | pass |
| M4 | 15 rows differ outside the legend group; see below | **no** |
| M5 | selfcheck messages 3453 and 3453, no row with more; removed 2x found in 53 of 54, row 16 as in 267 | pass |
| M6 | not run | - |
| M7 | 728 passed, 0 survivors | pass |

## M4 rows (why.py, cause.py, g58.py)
- 10 rows: only a taller legend (the canvas or legend background height; boxes and lines equal): p3_g_50, p3_g_71, p3_g_88, p3_g_9,
  sc_p_14, sc_p_35, sc_s_glutathione, j221_w10, j224_a_fresh24_208, j224_a_fresh24_219. Where the viewBox changed it is +24.
- 5 rows where something moved: p3_g_58, sc_s_farnesene (cell to bands), sc_s_phylloquinol (3385x1044 to 1868x1751),
  j221_w07 (cell to spine), j224_a_dev24_104 (cell to bands). None grew in area.
  - With the pill printed again (scratch tree `C/`), p3_g_58, j221_w07 and j224_a_dev24_104 match the old drawing but for the
    labels. So leaving the pill text out moved them.
  - sc_s_farnesene and sc_s_phylloquinol still differ then. So the legend line or the label change moves them; not separated.
- Not tried: taking the pills out after the style is chosen (`vendor/diagram/__init__.py`, not a named file). By the last bullet it
  would not be enough alone.

## Pictures looked at (shot.py, reduced to fit)
sc_s_aba.png, p3_g_9.png (dense), p3_g_32.png (small). No gap or stray mark seen where a pill was. In p3_g_32 the legend line with
no symbol sits indented in an empty symbol slot, and small boxes keep the width they had for "1 O2".

## Also
Solid steps gained or lost: 0 (drawing only). Known steps unchanged. No `slim/ERRORS.md` row: the brief names none.
