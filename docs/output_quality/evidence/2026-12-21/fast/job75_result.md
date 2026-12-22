# Job 75: why new pathway names find only 35% (report only)

No code change, no commit, no live run, no KEGG request. Hold rows and .env not opened. Unit tests not run (no code).
Every script ran through `C:/t/fast/dev/run.sh` with 0 survivors. CSV: `C:/t/slimfetch/j75/causes.csv` (371 rows).
Caveat: dev24 runs are ck69 (before jobs 71 and 72). Saved replays say current code already gains dev116 +2 and dev124 +5.
fresh24 runs are ck72. Gold 577, found 206 (35.7%), not found 371.

## Cause definitions (first that applies)
- C1: gold writes one molecular species where sources write the class, so no correct output carries that id.
- C2: gold step is a protein, protein-bound or transport event.
- C3: gold step is chemically odd or wrong (no such reaction, same compound both sides, lumped).
- C4: gold step is written backwards.
- S (scorer miss): our solid output has the step under other names or ids.
- D (dashed): we have it as possible. The CSV says what held it.
- W: we have it solid the other way round.
- CUT: a source we read holds it and the code dropped it.
- MAP: a KEGG map or module we did not read holds it.
- RCT: a Reactome pathway we did not read holds it.
- PAP: a kept paper states it. ABS: the only paper we had is an abstract. NONE: nothing found. NS: not settled.

## Cause by set
| cause | fresh24 | dev24 | all |
|---|---|---|---|
| MAP | 88 | 103 | 191 |
| C3 | 22 | 7 | 29 |
| NONE | 15 | 12 | 27 |
| D | 14 | 12 | 26 |
| S | 12 | 11 | 23 |
| NS | 9 | 13 | 22 |
| C1 | 1 | 11 | 12 |
| W | 6 | 5 | 11 |
| C4 | 3 | 8 | 11 |
| ABS | 7 | 0 | 7 |
| C2 | 0 | 5 | 5 |
| CUT | 1 | 3 | 4 |
| RCT | 3 | 0 | 3 |
| PAP | 0 | 0 | 0 |
| total | 181 | 190 | 371 |

PAP 0: paper compound-name hits were checked, none states a whole missed step. Papers were not reread in full.
MAP: 135 of 191 are confirmed from a saved KEGG record; 56 are not (flagged in the CSV; mostly map00062, map00564).
Main maps: 00564 (30), 00520 (20), 00071 (17), 00062 (16), 00010 (15), 00230 (8), module M00939 (7).
MAP does not mean reading the map finds the step: names must still match and the map brings extras.

## Ceiling of 577 with this scorer
| | fresh24 (277) | dev24 (300) | all (577) |
|---|---|---|---|
| high: all but C1 to C4 | 251 (91%) | 269 (90%) | 520 (90%) |
| low: also not S, NS, NONE, ABS | 208 (75%) | 233 (78%) | 441 (76%) |
80% is 462. It needs most MAP steps (191) plus some of S, D and W.

## Source picked per row
| row | source | verdict | why picked |
|---|---|---|---|
| 202, 206, 224 | M00555, map00650, map00450 | right | name or other names |
| 215, 109, 110, 111, 117, 123 | map00500, map00410, M00043, map00561, map00920, map00565 | right | name |
| 102, 112 | Reactome lactose, selenoamino acid | right | exact name, reactome.py:48 |
| 222 | M00128 + map00130 | right; 0 of 8 is all scorer names | name |
| 121 | M00024 + map00360 | right | name |
| 203, 115, 122, 107 | map00250, map00250, map01040, map00330 | partly: 00970, 00470, 00062, 00220 unread | one map only, pick_map kegg.py:61 |
| 106 | map00760 | right | name |
| 108 | map00541 | partly wrong: 00520 holds 3 | name |
| 118, others between-check: 103, 208, 221 | M00012, M00110/M00107, M00001 | partly or wrong (221 needs map00030) | no name source, kegg.py:273 |
| 114, 119, 120 | between-check modules | partly | same |
| 205 | M00045 + M00970 + map00250 | wrong, map partly | a module whose PRODUCT is glutamate passes for "Metabolism", kegg.py:54 |
| 214 | M00529 + map00910 | module wrong (denitrification), map right | same rule, kegg.py:54 |
| 213 | M00046 | wrong; E. coli uses rut, M00939 | first module with any organism gene (kegg.py:177); model-name path never calls also_named (backbone.py:38, kegg.py:142) |
| 204 | M00126 (model names) | wrong: folate, not BH4 (M00842/M00843, map00790) | backbone.py:38, first module with a gene |
| 220 | M00546 | partly | other names |
| 124 | M00115 | partly; M00912 now read by job 72 | name |
| 217 | map00450 search loop | partly | |

No-source rows, can a general name rule reach one?
- Reactome: 211 yes, hyphen only (that pathway finds 0 of 6). 105 yes, synthesis for biosynthesis (finds 0).
  101 and 104 yes, by a contained-name rule. 201, 207, 210, 212, 208 have a Reactome pathway no general name rule reaches.
- KEGG maps by subject exist for 207 (00564), 208 (00140), 210 (00640), 113 (00010), 116 (00230), 216, 114, 218 (00520),
  221 (00030), 101, 104 (00071), 120 (00541), 223 (00564). Their titles do not hold the target word (kegg.py:65).
  219 has no single map, 209 none.

## Wrong solid directions found
- 117 r8 sulfide to sulfite side: the KGML arrow beats module M00176.
- 214 r14 and r20, 214 r13: a side that is only currency (ammonia, CO2) is never judged, orient.py:90,95 with kegg_solid.py:51.
- 106 r29 (KEGG written order), 106 r37 (kinase merged into phosphatase), 217 r11 (selenite, written order), 111 r17.

## Proposals (measured by replay on saved runs; harm check pb36 tuning and set32)
1. Reactome: when the exact name fails, take the pathway whose content words (4 or more) all sit in ours, longest only.
   Found +8 (101 +6, 104 +2), extra +49, solid +58. Extras are real reactions of other chain lengths, not wrong.
   No pb36 or set32 row matches. Taking the parent as well adds +71 extras: do not. Touches A48 (wider maps not shipped).
2. orient: when a side is all currency, judge the step with all its compounds.
   Turns 5 steps in all rows. Found +2 (214) -1 (pb36 row 5) = +1. Extra -1. No step added or removed.
   214 r13, r14 right; set32 s_folate r14 (SAM synthetase) right; pb36 r63 now runs guanine to GMP, the enzyme's
   known direction, but PathBank writes the reverse; 214 r20 is reversible either way. About 3 lines.
3. Model-name path: take the modules the organism has whole, as job 72 does for named modules.
   Only row 213 changes: found +1, extra +3, 4 solid and 1 possible rut steps added, all real E. coli chemistry.
   Assumption: the eco gene link for M00939 was not saved, a stand-in gene per EC was used.

Rejected with numbers: hyphen/plural/biosynthesis=synthesis Reactome names (found +0, extra +12); same word set
(+0, +3 on set32); module only by subject (found -1, extra -3); Reactome hierarchy with parents (+71 extras).

## Not proposed, needs a ruling
- 23 S steps are output-correct and scored as missed (222: 8, 120: 5, 111: 3). A scorer or naming change; S3/S5 were
  rejected before.
- MAP is half of all misses. Map per subject and linked maps were dropped in A53, maps under model names in A52.
  Not remeasured here. Reaching 80% on new names needs a new idea there that controls extras.

## Could not read
Uncached KEGG reactions and maps (hence NS 22 and the 56 flagged), link/eco batches for find/module uracil and M00939,
full text behind abstract-only papers. Reactome was asked live for the replays (cache in `j75/cache`); KEGG was not.

## Scripts (all in `C:/t/slimfetch/j75/`)
idx.py (saved answers), facts.py -> facts.txt (per missed step evidence), probe.py, src.py, chk.py, cpdrx.py, eq.py,
dumpr.py, rev.py, sim.py -> sim.out, sim2.py -> sim2.out, sim3.py + patch3.py (row 213), ori.py, ori2.py -> ori2.out
(proposal 2), gen.py -> causes.csv and table (hand labels), ver.py (flags unconfirmed map labels).
