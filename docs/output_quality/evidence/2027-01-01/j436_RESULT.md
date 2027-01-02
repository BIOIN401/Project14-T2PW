# Job 436 RESULT: what still has no place, and are the places we write right? A count, nothing built

Data: outputs of the merged code (slim/loop 97bb4f36, rule B with its fix) in `C:/t/slimfetch/j433/out/B2/<run>/<row>/`. Each run on its own. Rows counted:
b1 and b2 29 each (row 401 has no saved SBML: listed, not counted); w1 and w2 23 clean rows each, the 7 repeat rows (526, 527, 529, 535, 537, 546, 554) apart.
"Solid core step" = `Row.steps` of job 433's count432.py (status not possible, scope not neighbour, not idle). "Link molecule" = its in/out molecules there.
All labels in the second part are AI-made (mechanical match of place keys, then read by me). Not reviewed by a second reader.

## Answer
1. The biggest cause of a missing place is that the step's enzyme has no UniProt id (cause b): 92, 87, 62, 50 of 122, 120, 101, 89 unplaced steps (b1, b2, w1, w2 clean; 75, 73, 61, 56 percent).
   Read by the file's own reason on every unplaced step (w runs with their repeat rows), two groups are the largest: the entries of the step's EC state no location (41, 42, 46, 42 steps of 122, 120, 127, 113) and the entries name several places or only names slim does not know (34, 29, 53, 51). Next: no reviewed entry, no usable EC or no enzyme (47, 49, 26, 20).
   So a place is missing mostly because the database states none or several, and only a little because slim ignored a record that is there. Causes c, d and e together (an enzyme with an id) are 21, 20, 33, 32 steps in the clean rows.
2. A link molecule is "not stated" because its step has no place and the molecule has no placed step anywhere (cause f): 205 of 228, 201 of 224, 205 of 207, 174 of 174 (clean rows). Rule B leaves 0 in (i) other. 14, 12, 0, 0 are in two or more places (g) and 9, 11, 2, 0 were refused by the step's own record (h). The holes are whole stretches of steps with no place, not single molecules.
3. The places we write hold up where they can be read: of 57 drawn pairs, 34 could be decided against UniProt (or QuickGO): 33 agree, 1 is a part of the entry's place, 0 disagree. 23 cannot be told (no entry with a location for that enzyme). By source, decided: UniProt 14 of 14 (circular, see below), UniProt by GO term 8 of 8 (circular, GO only), Reactome 4 of 4 (8 drawn, 4 cannot tell), neighbour rule 4 of 4 (12 drawn, 8 cannot tell), rule B pointer 2 of 2 (7 drawn, 5 cannot tell), paper 2 of 2 (8 drawn, 6 cannot tell).
   Zero disagreements is encouraging but thin: the sources that are not circular (paper, Reactome, neighbour, pointer) have only 12 decided pairs in all.
Suggests (no build): a place for the majority of the missing steps cannot come from UniProt (it states none or several); any further place job needs another source of location than UniProt, and the closed ideas below are not it.

## 1. Solid core steps with no place (brief's letters, in the brief's order)
Steps with no place, clean rows. Letters: (a) no enzyme, (b) enzyme with no UniProt id, (c) ids but records name no place (c1) or only places slim does not know (c2), (d) ids, several known places none chosen (d2 counts a known place mixed with a place slim does not know), (e) other.

| run | steps | no place | a | b | c1 none | c2 unknown | d several | d2 mixed | e |
|---|---|---|---|---|---|---|---|---|---|
| b1 | 337 | 122 (36%) | 9 | 92 (75%) | 15 | 4 | 2 | 0 | 0 |
| b2 | 340 | 120 (35%) | 13 | 87 (73%) | 15 | 3 | 2 | 0 | 0 |
| w1 clean | 203 | 101 (50%) | 6 | 62 (61%) | 20 | 10 | 3 | 0 | 0 |
| w2 clean | 206 | 89 (43%) | 7 | 50 (56%) | 19 | 10 | 3 | 0 | 0 |
| w1 repeat rows | 69 | 26 (38%) | 1 | 18 | 0 | 2 | 1 | 3 | 1 |
| w2 repeat rows | 64 | 24 (38%) | 1 | 18 | 0 | 2 | 1 | 2 | 0 |

Of cause b, steps that still carry recorded places from the step's EC entries: b1 36, b2 33, w1 24, w2 21 (clean). Nothing in (a) has a recorded place. (e) is empty in every clean run: no step has an accession, one known recorded place, and no place. Shares in parentheses are of the no-place steps.

The file's own reason, by the "No place from UniProt" note on each unplaced step (w counts include the repeat rows, 30 rows; b 29 rows):

| run | unplaced | names no enzyme, no EC | enzymes have no accession, no trusted EC | no reviewed entry of the EC in the organism | entries state no location | places given, none one known compartment (known keys 0 / 1 / 2+) | no note |
|---|---|---|---|---|---|---|---|
| b1 | 122 | 9 | 19 | 19 | 41 | 34 (9 / 1 / 24) | 0 |
| b2 | 120 | 13 | 18 | 18 | 42 | 29 (6 / 1 / 22) | 0 |
| w1 | 127 | 7 | 10 | 9 | 46 | 53 (26 / 9 / 18) | 2 |
| w2 | 113 | 7 | 8 | 5 | 42 | 51 (27 / 6 / 18) | 0 |

Reading: UniProt stating nothing (about 35 percent) and UniProt stating several or odd places (about 25 to 42 percent; the "0 known" part is a name like "Membrane" or a name slim does not know) are the two biggest causes under (b). The EC route (enzyme with no id, step with a complete EC) is where most of them go through.

## 2. Link molecules of solid core steps written "not stated" after rule B (clean rows)
(f) step has no place and the molecule has no placed step anywhere; (g) molecule placed in two or more places; (h) pointer refused, the step's record names another place; (i) other.

| run | link pairs | not stated | f | g | h | i |
|---|---|---|---|---|---|---|
| b1 | 778 | 228 (29%) | 205 (90%) | 14 | 9 | 0 |
| b2 | 779 | 224 (29%) | 201 (90%) | 12 | 11 | 0 |
| w1 clean | 456 | 207 (45%) | 205 (99%) | 0 | 2 | 0 |
| w2 clean | 460 | 174 (38%) | 174 (100%) | 0 | 0 | 0 |
| w1 repeat | 154 | 49 | 42 | 3 | 4 | 0 |
| w2 repeat | 147 | 44 | 36 | 3 | 5 | 0 |

The cause is cut by the order f, g, h, i; "seen" places are those of the step's own place of other solid steps and transport ends, after `home`, as rule B reads them.

## 3. The places we write: 57 pairs, 40 drawn by seed 436 in proportion to source plus a top-up
Pool (clean rows, four runs, written (step, place) pairs of solid core steps; pointer pairs are (step with no place, place of a pointed molecule)): UniProt entry of the EC 282, neighbour 235, pointer 131, UniProt by GO term 64, Reactome 50 (1 more: the enzyme's place), paper 22.
Proportional draw of 40: UniProt 14, neighbour 12, pointer 7, UniProt GO 3, Reactome 3, paper 1. The top-up of 17 (paper +7, Reactome +5, UniProt GO +5, drawn by the same seed, reported apart) is there because 1 or 3 pairs say nothing.
How each enzyme's entry was read: the step's own UniProt accession (21 pairs; cap 2), else the protein's gene symbol in the row's taxon (4), else reviewed entries of the step's complete EC in the row's taxon (17), else the enzyme's written name (4); none (11 pairs: no accession, EC or gene; cannot tell). Location text and GO cellular component terms not from IEA/ISM were read through slim's own place keys (`_key`). QuickGO (non-IEA) was asked for the 11 entries that had neither a location nor a GO term and returned no annotation for any of them (a first pass sent the accession without the `UniProtKB:` prefix and got nothing, so it was repeated with the prefix; one test call with a known protein showed the prefix works). Entries are the organism's own strain or the same species' reviewed entries (by taxon number: for E. coli 562 the K-12 entries 83333).
Label: agrees = the written key is among the entry's keys; part = a key inside or around it (job 190's INSIDE map); disagrees = the entry names places and none is related; cannot tell = no entry, no location, or only a name slim does not know ("Membrane").

| source | drawn (main + top-up) | agrees (of which location text, GO only) | part or whole | disagrees | cannot tell | decided: agree or part |
|---|---|---|---|---|---|---|
| UniProt (location text) | 14 | 14 (14, 0) | 0 | 0 | 0 | 14 of 14 |
| UniProt by GO term | 3 + 5 | 8 (0, 8) | 0 | 0 | 0 | 8 of 8 |
| Reactome record | 3 + 5 | 3 (3, 0) | 1 | 0 | 4 | 4 of 4 |
| neighbour rule | 12 | 4 (1, 3) | 0 | 0 | 8 | 4 of 4 |
| rule B pointer | 7 | 2 (2, 0) | 0 | 0 | 5 | 2 of 2 |
| paper | 1 + 7 | 2 (1, 1) | 0 | 0 | 6 | 2 of 2 |
| all | 40 + 17 | 33 | 1 | 0 | 23 | 34 of 34 |

Main 40 alone: 25 agree, 0 part, 0 disagree, 15 cannot tell. Top-up alone: 8 agree, 1 part, 0 disagree, 8 cannot tell.
By the route the entry was found: accession 15 agree, 6 cannot tell; gene 3, 1; EC 12 (+1 part), 4; name 3, 1; no entry 0, 11.

Caveats:
- UniProt and UniProt-GO pairs are circular: slim took their place from the same UniProt records. 22 of 22 agreement says the writing step did what it claims, not that UniProt is right. QuickGO gave nothing to check against for them (annotations for these entries were empty or IEA only).
- The EC and gene routes read other proteins of the same EC or gene in the organism, not the step's own protein. An agreement by the union of those entries is weaker than one by accession (e.g. a cytosol label on CYP98A3 (neighbour pair 11) is backed only by a GO cytosol term: the entry's own location text says "Membrane" and it also has ER). Neighbour pair 0 and 7 (cytosol, EC union) are GO-only too.
- Pair 14 (rule B pointer, cytosol, choline/ethanolaminephosphotransferase 2 of Arabidopsis): UniProt says only "Membrane"; a cytosol place for a membrane enzyme is doubtful, labelled cannot tell. The same step also has a pointer to er_membrane (pair 17), labelled cannot tell.
- The Penicillium rows (6 of the paper pairs) have no reviewed UniProt entry: cannot tell is a gap of the database here, not a sign of a right place.
- A name search (4 pairs) can hit a wrong protein; pair 40 matched an unrelated "O-acetyltransferase" (no location, cannot tell).

## 4. Labelled pairs
Format: index | source (* = top-up) | run row step | written place | label | route | entry taxa vs row taxon | keys in the entry | note.

0|neighbour|b2 502 r30|cytosol|agrees|EC|taxa 3702 row 3702|cytosol,plasma_membrane|
1|neighbour|b2 517 r16|cytosol|cannot_tell|gene|taxa 405948 row 1836||no location in the entry
2|neighbour|w2 540 r13|cytosol|cannot_tell|accession|taxa 208964 row 287||no location in the entry
3|neighbour|b2 503 r39|plastid|agrees|name|taxa 3702 row 3702|chloroplast_envelope,chloroplast_inner_membrane,mitochondrion,plastid|
4|neighbour|b1 519 r4|cytosol|cannot_tell|accession|taxa 79929 row 145263||no location in the entry
5|neighbour|b1 516 r16|cytosol|cannot_tell|accession|taxa 768066 row 2746||no location in the entry
6|neighbour|w2 545 r18|cytosol|cannot_tell|EC|taxa 93061 row 1280||no location in the entry
7|neighbour|b2 502 r21|cytosol|agrees|EC|taxa 3702 row 3702|cytosol,plasma_membrane|
8|neighbour|b1 521 r10|cytosol|cannot_tell|accession|taxa 83333 row 562||no location in the entry
9|neighbour|w1 533 r3|cytosol|cannot_tell|EC|taxa 4513 row 4513||no location in the entry
10|neighbour|w1 545 r20|cytosol|cannot_tell|EC|taxa 93061 row 1280||no location in the entry
11|neighbour|b1 502 r19|cytosol|agrees|gene|taxa 3702 row 3702|cytosol,endoplasmic_reticulum,mitochondrion|
12|paper|b1 523 r8|cytosol|agrees|EC|taxa 331112,439855,595496,83333 row 562|cytosol|
13|pointer|b1 504 r11|plastid|agrees|accession|taxa 3702 row 3702|peroxisome,plastid|
14|pointer|b1 411 r26|cytosol|cannot_tell|accession|taxa 3702 row 3702||only names slim does not know: Membrane
15|pointer|w2 528 r51|er_membrane|cannot_tell||taxa  row 3702||no entry found
16|pointer|b1 411 r22|cytosol|cannot_tell||taxa  row 3702||no entry found
17|pointer|b1 411 r26|er_membrane|cannot_tell|accession|taxa 3702 row 3702||only names slim does not know: Membrane
18|pointer|b1 403 r17|mitochondrion|agrees|EC|taxa 9606 row 9606|cytosol,mitochondrion,nucleus,plasma_membrane|
19|pointer|w2 545 r7|cytosol|cannot_tell||taxa  row 1280||no entry found
20|reactome|b2 403 r55|mitochondrion|agrees|name|taxa 9606 row 9606|mitochondrion|
21|reactome|b2 403 r57|mitochondrion|cannot_tell||taxa  row 9606||no entry found
22|reactome|b2 403 r50|cytosol|cannot_tell||taxa  row 9606||no entry found
23|uniprot|w2 536 r14|cytosol|agrees|accession|taxa 83333 row 562|cytosol|
24|uniprot|b2 408 r4|cytosol|agrees|gene|taxa 331111,481805,83333 row 562|cytosol|
25|uniprot|b2 505 r5|cytosol|agrees|EC|taxa 4577 row 4577|cytosol|
26|uniprot|w1 536 r29|cytosol|agrees|gene|taxa 331112,83333 row 562|cytosol|
27|uniprot|w2 528 r40|er_membrane|agrees|accession|taxa 3702 row 3702|er_membrane,golgi,nucleus|
28|uniprot|b2 523 r21|cytosol|agrees|EC|taxa 199310,83333,83334 row 562|cytosol|
29|uniprot|w1 528 r36|er_membrane|agrees|accession|taxa 3702 row 3702|er_membrane,golgi,nucleus|
30|uniprot|b1 504 r14|plastid|agrees|accession|taxa 3702 row 3702|plastid|
31|uniprot|b2 403 r31|mitochondrion|agrees|EC|taxa 9606 row 9606|mitochondrion|
32|uniprot|b2 504 r14|plastid|agrees|accession|taxa 3702 row 3702|plastid|
33|uniprot|b1 504 r8|plastid|agrees|EC|taxa 3702 row 3702|plastid|
34|uniprot|w1 541 r23|cytosol|agrees|accession|taxa 83332 row 1773|cytosol,plasma_membrane|
35|uniprot|b1 524 r15|cytosol|agrees|accession|taxa 83333 row 562|cytosol|
36|uniprot|w2 528 r23|er_membrane|agrees|EC|taxa 3702 row 3702|endoplasmic_reticulum,er_membrane|
37|uniprot_go|w1 536 r18|cytosol|agrees|accession|taxa 83333 row 562|cytosol|
38|uniprot_go|b2 522 r31|cytosol|agrees|EC|taxa 83333 row 562|cytosol|
39|uniprot_go|b2 522 r27|cytosol|agrees|EC|taxa 83333 row 562|cytosol|
40|paper*|b1 514 r15|cytosol|cannot_tell|name|taxa 500485 row 1108849||no location in the entry
41|paper*|b2 403 r4|mitochondrion|agrees|accession|taxa 9606 row 9606|cytosol,mitochondrion|
42|paper*|b1 514 r4|peroxisome|cannot_tell||taxa  row 1108849||no entry found
43|paper*|w1 530 r8|trichome_plastids|cannot_tell||taxa  row 3702||no entry found
44|paper*|b1 514 r14|cytosol|cannot_tell||taxa  row 1108849||no entry found
45|paper*|b2 514 r21|cytosol|cannot_tell||taxa  row 1108849||no entry found
46|paper*|b1 514 r9|cytosol|cannot_tell||taxa  row 1108849||no entry found
47|reactome*|w1 533 r4|cytosol|cannot_tell|EC|taxa 4513 row 4513||no location in the entry
48|reactome*|b2 504 r7|chloroplast_stroma|part_or_whole|EC|taxa 3702 row 3702|plastid|related plastid
49|reactome*|b1 403 r64|cytosol|agrees|EC|taxa 9606 row 9606|cytosol,extracellular,mitochondrion,nucleus|
50|reactome*|b1 403 r60|mitochondrion|agrees|name|taxa 9606 row 9606|mitochondrion|
51|reactome*|b2 403 r62|cytosol|cannot_tell||taxa  row 9606||no entry found
52|uniprot_go*|w2 538 r13|cytosol|agrees|accession|taxa 83333 row 562|cytosol|
53|uniprot_go*|b2 521 r7|cytosol|agrees|accession|taxa 83333 row 562|cytosol|
54|uniprot_go*|w1 538 r14|cytosol|agrees|accession|taxa 83333 row 562|cytosol|
55|uniprot_go*|b1 502 r31|cytosol|agrees|accession|taxa 3702 row 3702|cytosol|
56|uniprot_go*|b2 521 r8|cytosol|agrees|accession|taxa 83333 row 562|cytosol|

## 5. Place ideas already closed (none proposed again)
From NOW.md (2026-12-23 board), ERRORS A205 and j433:
- Job 178 (row 26): a placing rule from "the one place every enzyme record names": no rule met the mark (best 87% of decided, mark 90%). Merged only a note that says why.
- Job 188 (row 39): keep a place from a record that is lost on a join (reviewed entry tied, Rhea id late, Reactome place dropped): closed, no after two tries (mark 30 missed by one step).
- Job 190 (row 41): show every recorded place of a step, none chosen. Merged; it is why (d) stays unplaced.
- Job 191 (row 42): a place from the enzyme in the Reactome record the step cites. Merged (33 steps). Sits here as source "Reactome (the enzyme's place)", 1 pair in the pool.
- Job 209 (row 60): nested places share a SBML species. Merged.
- Job 210 (row 61): take the neighbour's place when the step's own enzyme is recorded there too: not decided by the mark set, nothing built; ruling stands: no place is guessed.
- Job 211 (row 62): keeping the EC number of the step's matched record would place 11 of 92: too small, not built. Paper places 68 of 82 checkable agree with the enzyme's own record.
- Job 245 (row 103): may a step take its place from a neighbour: marks not met (4 of 8 decided right, breaks closed to opened 1.6 to 1), no third test on saved rows. The "neighbour rule" pool above is the rule in build/place_infer.py (place_from "the steps next to it"), which is on and differs from this closed idea.
- Jobs 263 and 264 (rows 122, 123): a part of an organelle in its organelle's band on the drawing: no by M3 and M6.
- Job 278 (row 137): true words for where a step's place comes from: parked.
- Job 433: rule A (a molecule takes a place only from the paper or a Reactome molecule) fails mark 6 (share of link molecules with a place .105 to .033); rule B is merged. Open in A205: dashed steps, steps with no place and several known places, membrane beside its compartment, two real places with no transport.
- ERRORS A205: the render.py repeat key ignores each molecule's place (0 saved rows).
Closed by this count: UniProt can place more of the missing steps only if it states one known place. In the four runs the entries of the unplaced steps state none, or several or odd places (table 1, second table: 75, 71, 99, 93), so asking UniProt again with other keys is a closed road. QuickGO gave no annotation for the 11 entries that had no location and no GO term in UniProt.

## 6. Requests made
87 in all, all answered 200, no refusal: UniProt REST 64 (entries by accession, gene, EC, name), QuickGO 23 (10 bare ids that returned nothing, 11 with the prefix, 2 manual tests). Log `C:/t/slimfetch/j436/requests.log`; raw answers `C:/t/slimfetch/j436/cache/`. No OpenRouter, no KEGG, no model call, no slim edit, no commit.
PIDs: all runs through bounded_run.py, 0 surviving processes each; two manual `curl` calls finished on their own.

## 7. Not done
- No second reader of the labels; AI-made throughout. No check of the drawn pairs by the paper text.
- The non-circular sources have 12 decided pairs; the estimate for them is not tight. The paper pairs are mostly Penicillium rows with no reviewed UniProt entry.
- The repeat rows are counted in section 1 and 2 apart but were not sampled in section 3.
- Causes (b) split by the file's reason were counted on the note text; a step with an EC entry list that names one known plus one unknown place is in "places given, 1 known key", not separated further.
- I did not test whether the unplaced steps' neighbours are placed (which another job, row 103, closed).

## Scripts (all in C:/t/slimfetch/j436/)
count436.py (tables 1 and 2, pool.json), notes436.py (the file's reason, notes.txt), sample436.py (seed 436), fetch436.py (UniProt and QuickGO; cache), label436.py, summ436.py (final.json), run through `docs/pwml_recovery_sprint/evidence/bounded_run.py --cwd C:/t/slimfetch/j436`. Helper files: edit*.py, fix*.py, q*.py, peek.py, g436.py.
