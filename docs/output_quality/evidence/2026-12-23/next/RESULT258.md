# Job 258: the chain picture says nothing false

Branch slim/fetch-j258 from aa2e0585, commit 7ff9e09c. Not pushed. Merges with slim/loop without conflict. No model call, no live run.
Labels are AI-made. Rows: the 77 pool rows and the reviewer's others (his `rows.py`), 144 with a picture (`rows.txt`).

## Repairs
- B1: `meets()` counts a molecule that stands in this chain's own box, carrier or not, read from all participants.
- N1: a transport makes and uses nothing. It reads "moved at Tn".
- B2: no mark and no line for a D- form the title does not name. No mark or line for a compound that is just the title. No "makes or
  uses" line when the name's words stand in the name or a synonym of a molecule at a confirmed step. One mark: "named in the title".
  - An L- form the title does not name keeps its box mark and gets no line. A bare title means the L form, so the mark is true.
  - The "makes no" line is silent only when a product IS the molecule (same name or synonym, or with a prefix such as L-, D-, alpha-).
    Silent on any name that merely holds the words would lose a true line: "uridine" stands in "uridine 5'-monophosphate" (g_87).
- B3: `organic` is folded into `ends`. `description.md` calls `ends`.
- Cuts: `overview.py` is 392 lines (limit 393).

## Marks
| Mark | Result |
|---|---|
| M1 | 0 false notes on 144 pictures (`m1.py`, imports nothing from t2pw_slim). The same check finds 25 on aa2e0585. **5 doubtful, see below** |
| M2 | 0 of 144 pictures differ in boxes, arrows, step order, side texts or headings (`m2.py`) |
| M3 | 18 rows change a start or end sentence against slim/loop. Every change only takes names out. 0 name a cofactor, water or an ion in place of a main molecule |
| M4 | 1 true line lost (g_90). Limit 3 |
| M5 | 0 changed bytes: pathway.sbml, pathway.svg, pathway.json, 15 rows of job 255's list, aa2e0585 tree against this one (45 files) |
| M6 | 714 passed, 0 surviving processes |

### M1, the 5 doubtful
"Shares no main molecule" stands on pieces of pb36_6 (1), p_6 (1) and p_5 (3) where ADP, ATP or diphosphate is a side molecule, and
the same molecule stood in a box higher up. They are not main molecules at these steps, and B1 is about the chain's own box, so I count
the notes as true. **If they count as false, M1 is a no.** aa2e0585 has 10 such.

### M4, every line that went
| Row | Line said no confirmed step ... | Judged |
|---|---|---|
| g_90 | makes or uses D-Galactose | true, lost (title does not say D-) |
| g_77 (two rows) | makes or uses allantoin | false, S-allantoin is there |
| s_kdo | makes or uses CMP-Kdo | false, a synonym is there |
| s_galactose | makes or uses galactose | false, D-Galactose is in boxes |
| s_cysteine, g_6, p_10 | makes or uses D-Cysteine, D-Proline, D-Lysine | wrong, the title does not name it |
| p_2 | makes or uses gluconeogenesis | meaningless |

One box mark went: D-Serine under "Serine biosynthesis" (g_9), wrong. No true "shares no" note went: the 19 that went are the 19 that
`m1.py` finds false on aa2e0585. No new title line appeared.

### M3
Taken out: H2O, H+, H(+), H2O2, water, diphosphate, ATP, Orthophosphate, dihydrogen, and in s_aba one participant with no usable name
(phys-ent-participant85083). The list with each step's equation is in `m3.txt`, from `d_loop.json` and `d_new.json`. No other text of
description.md changes. s_sulfate is as on slim/loop.

## Other
- The reviewer's two scans, copied here with their output moved: no lone note with its box above. Their "FALSE CLAIM" lines are names
  wrapped at a hyphen, as he said.
- Notes are longer on big rows: pieces that now meet through ADP or ATP list many steps (p_5, pb36_6). Not changed.

## Lines
This job: t2pw_slim +54 -55, tests +39 -4. Against slim/loop: t2pw_slim +190 -65, tests +99 -14, README +1 -1.

## Scripts
`edit.py` to `edit5.py`, `rows.py`, `svgs.py`, `read_svg.py`, `m1.py`, `m2.py`, `m2d.py`, `m3.py`, `m3d.py`, `lostd.py`, `rv_scan.py`,
`rv_scan_other.py`, `unit.sh`. M5 used `../j255/draw.py`.
