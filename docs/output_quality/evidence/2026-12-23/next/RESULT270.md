# Job 270 result (AI-made): NO by M4, 2 rows

Branch `slim/fetch-j270` from `slim/loop` fd4d0614, one commit (git log). Not pushed, not for merge. No read folder, no key, M6 not run.
All 217 rows (none is a hold row, per the note on RESULT269), 213 drawn. Old side `j264/out/old`.

## Change
- `vendor/diagram/__init__.py` `_draw`: the chosen drawing is drawn once more with `no_ones` when it has any number (+3 lines). Rows that
  already take the second drawing of 257 use that one.
- render.py: with `no_ones`, no 1x pill, no "1 " before a small label, one legend line added last; routing and stub moves keep the
  height the drawing was chosen with (`lay["more"]`). The empty symbol slot before the new line is mended.
- selfcheck.py as in 269, but the legend line is asked for only where no 1x pill is printed (a kept first drawing still passes).
- Lines: `t2pw_slim/` +34 -15 (render.py +27 -14, over the brief's "about 15": the legend packing became a helper). `tests/` +35.

`m.whole()` alone could not do it: it is cached and the first view's SVG is already made inside render().

## Marks (check.py, sc.py, time.py, why.py)
| Mark | Result | Verdict |
|---|---|---|
| M1 | 1x pills 4357 to 0; "1 X" labels 3493 to 0 | pass |
| M2 | other numbers lost 0 (pills 435 and 435, labels 644 and 644) | pass |
| M3 | pathway.json and SBML differ 0; hover texts, names, step numbers, band captions lost 0 | pass |
| M4 | style, tiers, order equal in all rows; 211 rows equal outside the legend (canvas height apart); rows 12 and sc_p_30 differ | **no** |
| M4b | canvas height: 196 rows 0, 17 rows +24, none over | pass |
| M5 | selfcheck messages 3819 and 3819, no row with more; removed 2x found 54 of 55, row 16 as in 267 | pass |
| M6 | not run | - |
| M7 | 728 passed, 0 survivors | pass |
| M8 | five biggest: old 561.0, 119.8, 54.4, 53.7, 78.3 s; new 565.0, 118.7, 55.0, 54.1, 77.6 s; total 1.004 | pass |

## The 2 M4 rows (why.txt)
Both carry the panel "Dashed steps on this map that join no confirmed step" (`out/apart.py`), placed under the canvas after the render.
The legend grew one line, so the whole panel sits exactly 24 px lower. Nothing else differs in them, and nothing moved sideways.
The mark says every box and line outside the legend, so this is a no by its letter. No repair was tried.

## Also
Solid steps gained or lost: 0 (drawing only). Known steps unchanged. No picture was looked at by eye. The reading list
`j267/list.txt` is still unread. No `slim/ERRORS.md` row: the brief names none.
