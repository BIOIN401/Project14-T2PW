# Job 261: run a pathway twice and keep the fuller run

9 rows. M1 is a no: the largest gap is the same in both draws on 9 of 9 rows, so keeping either run cannot move it.
No code, no commit, no `slim/ERRORS.md` row (the brief gives no number). Live cost $0.088, cap $0.15.

## History
First version of the rows could not be decided (no free pairs, no known list for new names). Stopped before any run. The rows were amended before any run.

## Rows and draws
- Pool (34 rows): largest gap 2 or more, not one of 248's 7, not hold. The brief names `shape/baseline_j165.csv`; that file has no gap column. I used `shape/gap_baseline_j242.csv`, the gap of the same job 165 outputs under the job 242 ruler.
- No single batch had 8 pool rows (most: 6). Two batches: `C:/t/fast/j229/after` on `C:/t/frz-229a` (77417799), 6 rows, and `C:/t/fast/j224` on `C:/t/frz-220m` (1bb231c9), 3 rows that j229 lacks. 9 rows, so seed 261 only ordered them (`list.txt`). 9 and not 10: a tenth needs a third batch.
- Left out `j165/live12` (6 rows, both sides): the pool values of those rows come from its new side, and its base side ran from that side's cached replies.
- The 9 chosen rows all have pool values from "replay j165".
- `scan.py` opened wrapper reports only. No saved pathway was opened and no saved gap computed before `list.txt` was written.
- Second draw: same tree, same name and organism, no paper handed in, new empty model cache per row, database cache shared (`live.sh`, not `par2.sh`, which cannot set a new model cache or stop on cost). One row at a time, interval 0.68. Trees clean after.
- Same input, checked (`check.py`, `check2.py`): same model, same paper files, same search PMIDs, same cited papers, 9 of 9. No KEGG refusal seen in the run files. PDF hosts refused some downloads in both draws; fresh24_213 live also had one PMC HTTP 500. HMDB refused in both.
- The saved draws are mostly older replies: live calls / cached calls were dev24_120 0/45, dev24_119 0/17, fresh24_210 1/46, fresh24_213 1/47, pb36_27 10/37, fresh24_208 19/3, fresh24_219 10/2, dev24_104 12/21, dev24_101 15/24.

## Per row (gap and pieces by `C:/t/slimfetch/j248/measure.py`, functions unchanged; ruler of wt248, `shape/gap.py`, `shape/pieces2.py`)
No join of 248 exists for these rows. Both piece counts were equal. M6 is the live draw.

| row | gap saved/live/kept | pieces | confirmed | known | kept, why | M6 cost, time |
|---|---|---|---|---|---|---|
| dev24_120 | 10/10/10 | 1/1/1 | 12/10/12 | 7/7/7 | saved, steps | $0.0055, 54 s |
| pb36_27 | 2/2/2 | 1/2/2 | 1/5/5 | 0/0/0 | live, steps | $0.0091, 54 s |
| fresh24_210 | 4/4/4 | 1/1/1 | 2/2/2 | 1/1/1 | saved, first | $0.0119, 76 s |
| dev24_119 | 2/2/2 | 1/1/1 | 6/5/6 | 5/4/5 | saved, steps | $0.0067, 24 s |
| fresh24_208 | 2/2/2 | 1/1/1 | 14/17/17 | 6/6/6 | live, steps | $0.0132, 89 s |
| fresh24_219 | 7/7/7 | 2/1/2 | 4/3/4 | 3/3/3 | saved, steps | $0.0027, 21 s |
| dev24_104 | 6/6/6 | 1/0/1 | 1/0/1 | 0/0/0 | saved, steps | $0.0149, 156 s |
| dev24_101 | 2/2/2 | 0/1/1 | 0/1/1 | 0/0/0 | live, steps | $0.0153, 85 s |
| fresh24_213 | 6/6/6 | 1/1/1 | 6/6/6 | 3/3/3 | saved, first | $0.0087, 158 s |

Totals: confirmed saved 46, live 49, kept 54. Known saved 25, live 24, kept 25 (single mean 24.5). The second runs cost $0.088 and 716 s.

## Marks
| mark | numbers | call |
|---|---|---|
| M1 | mean gap single 4.556, kept 4.556 | No (under 0.1) |
| M2 | 0 of 9 | Pass |
| M3 | pieces single 1.000, kept 1.222 (+0.222) | Between, not decided |
| M4 | 16 confirmed steps only the kept run has | Not labelled |
| M5 | 3 only the dropped run has | Not labelled |
| M6 | above | stated |

- M3: half of the +0.222 comes from the two rows where one draw is empty (0 pieces), dev24_104 and dev24_101.
- The gap tie break never decided a row.

## Sheet
- `sheet.tsv`: 19 entries, run A or B, with record and an empty label. `key.tsv` apart. `read/<row>_<A|B>.txt`: every confirmed step of each run, for the repeat label.
- Entries differ by main molecules as the script matches them, so one step written two ways shows on both sides (see 8 and 11).
- Summary steps are left out of the sheet.

## Scripts
`scan.py`, `scan2.py`, `from.py`, `list.py`, `live.sh`, `measure.py`, `check.py`, `check2.py`, `sj.py`. Outputs `table.txt`, `rows.json`, `meta.json`. Live runs `C:/t/fast/j261`, model caches `cache/<row>`.
The KEGG and unit rules: KEGG only inside the pipeline runs. Unit tests not run (no code changed).
