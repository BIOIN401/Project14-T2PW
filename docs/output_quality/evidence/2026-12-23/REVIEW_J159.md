# Job 159 review: REQUEST CHANGES (do not merge as is; merge with the named edits below)

Diff 7fd2eca2..b06658b8: t2pw_slim +7 -2, tests +12 -0. General, small, no names or ids, no mocks. Files 324 and 75 lines.
tests/unit rerun on frz-b0665: 609 passed, 0 survivors. The line does what the brief asked. The results miss the bar.

| Solid steps | Count |
|---|---|
| New by record id (coder) | 47 |
| of these, the same reaction under another database's id | 2 |
| of these, a repeat of another step in the same row | 3 |
| Left to judge | 42: right 33, wrong 7, unclear 1, random 1 |
| Gone by record id (coder) | 18 |
| of these, the same reaction kept under another id | 2 |
| Left to judge | 16: right 15, wrong 0, unclear 1 |

Net right +18, not +31. By place: 12 right core steps gained, 14 right core steps lost. The gain is neighbours (21 gained, 1 lost).

## Findings
1. HIGH. 15 right steps left the solid set in 8 rows: g_68, g_72, g_94, h_116, h_131, h_141, h_161, h_164. The coder named 3 rows; the
   others are hidden by gains. h_131 lost the one step that makes sucrose 6-phosphate, h_161 both steps that make its target.
   7 are still drawn dashed, 8 are gone.
2. HIGH. g_68 R01127 (makes IMP) was dropped with no note. kegg_look.py:170 `already_made` counted a reversible paper step
   (r24, hypoxanthine <=> IMP) as making IMP. The base route now has a hole. This breaks "demote, never drop".
3. MEDIUM. 7 wrong solid steps. 6 of the 7 sit in rows with no kept paper about making the molecule (h_181 four, g_68, h_153).
4. MEDIUM. Rows that already have papers can change for the worse, and the test holds no such row. New hits go in ahead of the frame
   hits (search.py:254-275) and only 30 are judged (line 31). Plant100 g_54 keeps papers at places 23 and 26 of 43, cited by 3
   and 1 solid steps: 5 new hits ahead of them push out the second, 8 push out both. A new paper can also outrank a kept one
   (only 3 are kept). I found 6 such rows by the name search: g_36, g_54, g_74, h_106, h_109, h_136. Read from code and saved files, not run.
5. MEDIUM. Noise was not measured. The 11 rows with unchanged papers show 0 changed steps, but every search loop call in at least one of
   their two passes came from the cache. The whole `before` pass except h_108 is a replay of plant100. No row has two live loops.
6. LOW. The solid count of 124 holds 7 repeats: g_56 two, g_59, g_68, g_72, h_153, h_159.

## Named edits
A. search.py:254: when the bare name is the only extra name, search it only if the name search returned no candidate and there is no
   database frame (all 33 rows had no frame). In 19 of the 23
   rows `before` had no candidate, so they keep the gain. g_56, g_61, g_83 and h_135 had 1 to 4. Rows with papers are then safe.
B. `already_made`: do not count a reversible step's written output, and leave a note when a route step is skipped.
C. rhea.py:185: no match on a folded name of one letter.
D. A step with the same main molecule on both sides is never solid.
E. Then rerun the 8 rows of finding 1 live, twice. Merge if the lost right steps are back or each has a reason.

## Answers
- Q3. 33 of the 47 cite a new paper. 14 rest on a database only: found by the loop or the KEGG split after the papers changed its
  input, so chance cannot be told apart there. No new step comes from a changed frame. One gone step does (R01127).
- Q4. h_116: the paper only consumes the target and writes "THF", which got no id. The KEGG module check then found nothing, and the
  loop's searches by the written name came back empty. h_141: the paper's intermediates got no id, the loop's Rhea searches came back
  empty, and it stopped after 6 dry searches. g_94: the loop never asked for selenocystathionine; the paper did not cause this
  directly. h_131, h_161, h_164: the paper's short names or missing side molecules stopped the database match, so the step is dashed.
  g_72: the step came back through "KEGG connect", which is always dashed.
- Q5. Rows with no making paper: 10 right new, 6 right lost, 6 wrong. Rows with one: 23 right new, 9 right lost, 1 wrong.
  Dashed 57 to 280 is 260 steps and 20 transports; 191 of the 260 rest on a paper alone. It is a problem for the drawing: g_68
  has 38 dashed beside 20 solid, h_131 draws its main step three times, h_167 gains 18 electron transfer steps of a light
  receptor, g_83 gains steps of an unrelated enzyme. The SBML is not affected. I read sizes and step lists, not the pictures.
- Q6. All confirmed, all shown by this change and not caused by it (none of that code changed). "light" has the ChEBI synonym "h nu"
  (Greek nu), which folds to "h". L-histidine has "H" and carries the same risk; no case seen. R04096: the model wrote a synonym of the
  product. Repeats are old: plant100 p1 has 29 in 18 rows.

## Every new solid step
UniProt = an Arabidopsis entry carries the reaction or EC. All ids were read in KEGG, Rhea and UniProt today.

| Row | Record | Step | Verdict | Place |
|---|---|---|---|---|
| g_56 | RHEA:52788 | chlorophyll a to pheophytin a | right (SGR1, SGR2) | core |
| g_56 | R08584 | chlorophyll a to pheophytin | repeat of RHEA:52788 | - |
| g_56 | RHEA:48140 | pheophorbide a to red catabolite | right (PAO), ferredoxin missing | neighbour, joined by a dashed step |
| g_56 | RHEA:24752 | red to primary fluorescent catabolite | right (RCCR), ferredoxin missing | neighbour |
| g_56 | R06284 | chlorophyllide a + phytyl-PP to chlorophyll a | right (CHLG) | neighbour |
| g_56 | R10659, RHEA:38055 | phytol to phytyl phosphate | right (VTE5) | neighbour |
| g_56 | R13298 | phytol to fatty acid phytyl ester | right (PES1, PES2) | neighbour |
| g_56 | RHEA:68128 | the same | repeat of R13298 | - |
| g_59 | RHEA:28254 | hexenol + acetyl-CoA to hexenyl acetate | right (CHAT) | neighbour |
| g_59 | RHEA:28254 | the same without acetyl-CoA | repeat, incomplete | - |
| g_59 | RHEA:58424 | (E)-2-hexenal to (E)-2-hexenol | right | neighbour |
| g_68 | R02103 | xanthine to urate | right (XDH1) | neighbour |
| g_68 | RHEA:21368 | urate to 5-hydroxyisourate | right (uricase), drawn twice | neighbour |
| g_68 | RHEA:68012 | hypoxanthine + O2 to xanthine | wrong: oxidase record, no Arabidopsis entry, enzyme shown is a nucleosidase | core |
| g_68 | RHEA:31135 | AICAR to AICA | unclear: no Arabidopsis entry, PRPP missing, runs against the usual direction | side branch |
| g_68 | RHEA:16657 | inosine to hypoxanthine | right (URH1, NSH3); the cited paper calls the route minor | core |
| g_68 | RHEA:12861 | guanosine to xanthosine | right (GSDA) | neighbour |
| g_68 | RHEA:27994 | xanthosine to xanthine | right (URH1) | neighbour |
| g_68 | RHEA:14777 | AMP to IMP | right (AMPD) | core |
| g_68 | R02425, RHEA:17029 | allantoin to allantoate | right (ALN) | neighbour, joined by a dashed step |
| g_72 | RHEA:16669 | xanthine to urate | right (XDH1) | neighbour |
| g_72 | RHEA:21368 | urate to 5-hydroxyisourate | right (uricase), drawn twice | neighbour |
| g_72 | RHEA:12861 | guanosine to xanthosine | right (GSDA) | core |
| g_72 | RHEA:27994 | xanthosine to xanthine | right (URH1) | core |
| g_72 | R00181 | AMP to IMP | right (AMPD) | core |
| g_94 | RHEA:45016 | selenohomocysteine to selenomethionine | same reaction as gone R09365 | core |
| h_131 | R00289 | glucose 1-phosphate to UDP-glucose | right (UGP) | neighbour |
| h_134 | RHEA:34331 | indole-3-pyruvate to IAA | right (YUC) | neighbour |
| h_135 | R00173, RHEA:20533 | PLP to pyridoxal | right by the paper; no UniProt entry has it yet | core |
| h_135 | R00174, RHEA:10224 | pyridoxal to PLP | right (PK) | neighbour |
| h_135 | RHEA:31507 | ribose 5-P + GAP + glutamine to PLP | right (PDX1, PDX2), glutamate missing | core |
| h_141 | RHEA:15349 | N-acetylornithine + glutamate to ornithine | right (ArgJ) | neighbour |
| h_141 | R00669, RHEA:15941 | N-acetylornithine to ornithine + acetate | right (NAOD), was dashed | neighbour |
| h_147 | R01878 | cytidine to uridine | right chemistry (CDA1), joined to nothing solid or dashed that leads to the target | random |
| h_147 | R02485 | deoxycytidine to deoxyuridine | right (CDA1) | core |
| h_153 | R01055 | uracil + ribose 5-P to pseudouridine 5'-P | wrong direction: UniProt Q84K35 gives right to left; also a repeat | core |
| h_159 | RHEA:12276 | isovaleryl-CoA to 3-methylcrotonyl-CoA | right (IVD) | core |
| h_159 | R04096 | 3-methylcrotonyl-CoA to itself | wrong | - |
| h_161 | RHEA:18585 | GAP to DHAP | right (TIM) | neighbour |
| h_161 | RHEA:27626 | F6P + GAP to E4P + Xu5P | right (transketolase) | core |
| h_164 | R00836 | glucose 6-P + UDP-glucose to T6P | same reaction as gone RHEA:18889 | core |
| h_164 | R08639 | glucose 1-P to glucose 6-P | right (PGM), was dashed | neighbour |
| h_181 | RHEA:19537 | mannitol 1-P to mannitol | wrong organism: no Arabidopsis entry; the enzyme shown, Q9LXR9, is a lipid phosphatase | neighbour |
| h_181 | RHEA:14925 | mannose 6-P to mannitol 1-P, with "light" | wrong organism (no Arabidopsis entry) and wrong molecule | core |
| h_181 | RHEA:11028 | mannose to mannose 6-P, with "light" | wrong molecule; the reaction itself is real | neighbour |
| h_181 | R00772 | fructose 6-P to mannose 6-P | right (PMI1, PMI2) | core |
| h_181 | R02732, RHEA:15653 | fructose 6-P to fructose 2,6-P2, with "light" | wrong molecule; also a side branch | random |

9 renames share a record id with the other pass and are not counted: g_68 R04209, R04559, R04560, RHEA:17973; h_134 R02722;
h_153 RHEA:18337; h_159 R02085; h_164 R11261, R00289. Two were wrong before and still are: h_153 RHEA:18337 (direction) and
h_159 R02085 (the plant enzyme runs the other way in leucine breakdown; my reading, no Arabidopsis entry in Rhea terms).

## Every gone solid step

| Row | Record | Step | Verdict | Now | Why |
|---|---|---|---|---|---|
| g_68 | R01127 | FAICAR to IMP | right, core | gone, no note | `already_made`, finding 2 |
| g_72 | R01768 | hypoxanthine to xanthine | right, core (XDH1) | dashed | came back only by KEGG connect |
| g_94 | R09365 | selenohomocysteine to selenomethionine | right | kept as RHEA:45016 | other record |
| g_94 | R04941 | selenocystathionine to selenohomocysteine | right, core (CBL) | gone | loop did not ask |
| h_116 | R00943 | THF + formate to 10-formyl-THF | right, core (THFS) | gone | loop searches empty |
| h_116 | R00945 | THF + serine to methylene-THF | right, core (SHM) | gone | module check found nothing |
| h_116 | R01220 | methylene-THF to methenyl-THF | right, core (FOLD) | gone | module check found nothing |
| h_116 | R01655 | methenyl-THF to 10-formyl-THF | right, core (FOLD) | gone | module check found nothing |
| h_131 | R00766 | UDP-glucose + F6P to sucrose 6-P | right, core (SPS) | dashed, three times | paper form not matched |
| h_135 | R01911 | pyridoxine 5'-P to pyridoxine | unclear: no Arabidopsis entry | gone | loop did not propose it |
| h_141 | R00259 | glutamate to N-acetylglutamate | right, core (NAGS) | dashed | paper form not matched |
| h_141 | RHEA:14629 | N-acetylglutamate to its phosphate | right, core (NAGK) | dashed | paper form not matched |
| h_141 | RHEA:21588 | the phosphate to the semialdehyde | right, core | gone | loop searches empty |
| h_141 | RHEA:18049 | the semialdehyde to N-acetylornithine | right, core (WIN1), makes the target | gone | loop searches empty |
| h_161 | RHEA:17461 | SBP to S7P | right, core (SBPase), makes the target | dashed | paper form not matched |
| h_161 | R08575 | E4P + F6P to S7P + GAP | right, core (transaldolase), makes the target | dashed | paper form not matched |
| h_164 | RHEA:18889 | glucose 6-P + UDP-glucose to T6P | right | kept as R00836 | other record |
| h_164 | RHEA:23420 | T6P to trehalose | right, neighbour (TPP) | dashed | paper form not matched |

Scripts and outputs: dump.py, noise.py, rep.py, side.py, why68.py, am.py, fetch.py, uni.py, nine.py, pos.py, misc.py in this folder.
No model call, no worktree edit, no hold row judged.
