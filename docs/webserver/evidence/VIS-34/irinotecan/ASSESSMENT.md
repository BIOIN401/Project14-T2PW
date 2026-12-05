# V34-A assessment: irinotecan (PMC13246723)

Assessor: V34-A (opus), 2026-12-04. Code b434b767 (tree C:/t/vis34-sbml). Run dir:
`C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict`.
Judged: the four drawings and the served SBML. Biology and extraction taken as given.

## Data in brief (pwml_ir.json)

- 8 reactions, 6 transports, 8 inhibitions (ketoconazole, sorafenib, lopinavir, ritonavir on CYP3A4/3A5/UGT1A1).
- 6 biological states. All share the subcellular location `cell`; they differ only by **tissue**:
  liver, Bile, Gut lumen (plus two unused blood states).
- Reactions R1-R4, R6-R8 are in liver. R5 (SN-38G to SN-38 by beta-glucuronidase) is in **Gut lumen**.
- Transports: T1-T3 move irinotecan, SN-38, SN-38G from liver to **Bile**; T4-T6 move the same three from liver
  to **Gut lumen**.
- Restated steps: rxn_1 and rxn_8 (irinotecan to SN-38), rxn_3 and rxn_4 (irinotecan to APC). Known (D8).

## 1. Does anything drawn contradict the IR/payload?

Every IR reaction and transport is in every SVG (`data-k`: R1 = rxn_1+rxn_8, R3 = rxn_3+rxn_4, the rest 1:1;
T1-T6 = tr_1-tr_6). Substrates, products, arrow directions and enzymes all match. The merged R1 and R3 carry the
union of their enzymes, which is right. The 8 inhibitions are hidden behind the toggle and counted correctly
("8 inhibit ... 4 molecules appear only in them").

Contradictions found: **2** (both from one cause: tissue is dropped).

| # | what is drawn | what the IR says | styles |
|---|---|---|---|
| C1 | T1-T6 drawn as self-loops on the molecule, chipped "same place on both sides"; spine labels each "cell → cell" | each moves a drug from liver to Bile or to Gut lumen | all 4 |
| C2 | R5 drawn in the one "cell" area with the liver reactions; nothing says it happens in the gut lumen | R5 is in Gut lumen | all 4 |

Related, known (D3): "T4 same as T1", "T5 same as T2", "T6 same as T3". The moves differ (Bile vs Gut lumen), so
the chips are false. Here they are false *because of* C1.

## 2. Can a reader see what turns into what, where, by which enzyme?

| style | verdict |
|---|---|
| bands (= auto) | What and which enzyme: yes, clearly; one row irinotecan → SN-38 → SN-38G, side branches to M4, APC, NPC. Where: no. One "cell" band; excretion to bile/gut is invisible. |
| cell | Same as bands inside one big cell outline. Adds nothing; more empty space; caption "cell" printed twice. |
| spine | Main chain clear, but 8 crossings and a long loop round the top; T1/T4 pills sit 400 px above their loops. |

## 3. Best style

**bands**: fewest crossings (4), least empty space (47.2%), enzymes next to their steps. It is what auto drew.
Note: `metrics.json` reports `auto_pick_style: spine` (from `pick_style(metrics(ir))`), yet `auto.svg` is
byte-identical to `bands.svg`. The pre-pick and the actual auto render disagree. Harmless here (bands is better),
but the reported pick is wrong.

## 4. What reads well / what does not

Reads well:
- The main chain irinotecan → SN-38 → SN-38G is one straight row, left to right.
- Each oxidation branch (M4, APC, NPC) has its two CYPs stacked under it; no ambiguity about which enzyme acts.
- "×2 in data" on R1 and R3 explains the merged restatements honestly.
- No overlaps, no truncated labels, no jargon, selfcheck ok.

Does not read well:
- The six excretion steps are the point of a PBPK paper and they are drawn as tiny loops that say "nothing moves".
- T# pills float in empty grid cells, unconnected to their loops (T4 at the top of the canvas, T5 and T6 at the
  bottom right). A reader cannot tell what T4 is.
- UGT1A1 sits directly above R2, but its catalysis line goes right 370 px, down, and back under R2 (bands, cell).
- The "T1 · same place on both sides" chip has the loop drawn through its text (2 edges through labels).
- R5 (gut, back to SN-38) is the one backward arrow; it runs under the main row and crosses the UGT lines.
- Cytochrome P450 3A4 and 3A5 are each drawn three times (once per step). Known pattern (enzyme per step).

## 5. SBML (served.sbml)

| check | value |
|---|---|
| errors | 0 |
| warnings excl. 80601 | 2 (80501 ×2: compartment size not set) |
| 80601 | 13 (known S6) |
| unconfirmed ids under `bqbiol:is` | 0 |
| model name = title | yes |
| species / reactions / compartments | 13 / 14 / 2 (`cell`, `unspecified location`) |

Contradictions with the payload:
- **t_1-t_6 have the same species as reactant and product** (`s_2_cell → s_2_cell` etc.). The payload says liver →
  Bile / Gut lumen. In SBML these six transports are no-ops; Bile and Gut lumen do not exist as compartments.
  Same cause as C1.
- r_5 sits in `c_cell` with the liver reactions (same cause as C2).

Not contradictions, but untidy:
- Compounds and beta-glucuronidase are in `c_cell`; the other six enzymes are in `c_unspecified_location`.
- r_1 notes repeat each enzyme's evidence line twice.
- The 8 inhibitions are not SBML modifiers (known S6: interactions only in custom annotation).
- No stoichiometry or stated direction (known S3).

## 6. New defects (candidate tasks)

| id | title | styles | defect | evidence | proposed fix (drawing/export only) | size |
|---|---|---|---|---|---|---|
| N1 | Tissue-only moves drawn and exported as "same place" | all + SBML | States that share a subcellular location but differ by tissue (liver / Bile / Gut lumen) are merged. 6 real transports become "same place on both sides" loops and SBML no-op reactions; R5's gut location is lost. | `crops/bands_transport_loops_and_detached_pills.png`; spine "cell → cell"; served.sbml `t_1`-`t_6` | Key the compartment on (tissue, location) when tissues differ; draw tissue bands (liver, bile, gut lumen) and real cross-band transports. In SBML emit one compartment per distinct tissue+location and point the transport product at it. | M |
| N2 | Transport pills detached from their loops | all | When a transport is drawn as a self-loop, its T# pill is still placed in a free grid cell, up to ~390 px away (bands T4 at y=65, loop at y=423). | same crop; `crops/spine_T1_T4_pills_far_from_loops.png` | Place the pill at the loop's apex (or drop the pill and put T# in the loop chip). | S |
| N3 | Catalysis link detours round the row | bands, cell | UGT1A1 above R2 is wired from below via a ~880 px loop (bands path pc_3: 715,356 → 1085 → 495 → R2), though a 100 px straight drop is free. | `crops/bands_ugt1a1_detour.png` | Let a catalysis edge use the port facing its enzyme; prefer the top port when the enzyme is above. | S |
| N4 | Auto pre-pick disagrees with auto render | report | `pick_style` says spine; the auto render is bands. | `metrics.json` `auto_pick_style` vs `auto.svg data-style` | Report the style auto actually drew, or make both use one chooser. | S |
| N5 | "cell" caption printed twice | cell | Outer cell outline and inner band both print "cell". | `crops/cell_duplicate_cell_caption.png` | Skip the band title when it equals the enclosing cell title. | S |
| N6 | Enzymes in "unspecified location" next to a "cell" | SBML | 6 of 7 enzymes go to `c_unspecified_location` while all reactions are in `c_cell`. | served.sbml species s_19-s_24 | Place a catalyst in the compartment of the reaction it catalyses when it has none. | S |
| N7 | Duplicate evidence notes | SBML | r_1 notes list each enzyme's evidence twice. | served.sbml r_1 `<notes>` | De-duplicate note lines on export. | S |

## Numbers (best style: bands)

| crossings | backward | overlaps | selfcheck | empty % | edges through labels | pile-ups |
|---|---|---|---|---|---|---|
| 4 | 1/6 | 0 | ok | 47.2 | 2 | 3 |

Rule note: one inline `python -I -c` one-liner was used to print an SBML excerpt (no stdin, no heredoc); every other
check ran from script files in this directory (`dump_ir.py`, `geom.py`, `crops.py`).
