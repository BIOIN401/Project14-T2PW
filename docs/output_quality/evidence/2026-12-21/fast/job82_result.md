# Job 82: places. Branch slim/fetch-j82, two code commits (ca7b09f6, aeed2504). Tables below are ca7b09f6 unless the review section says. No model calls, no live runs.
## Audit, saved rows (ck72 pb36 non-hold, set32, fresh24, ck69 dev24): 2015 solid reactions, before -> after
source      fresh24     dev24       pb36        set32       all
none        242->234    296->304    722->723    370->352    1630->1613
paper       51->42      35->23      15->8       73->62      174->135
UniProt     17->36      13->17      16->23      26->56      72->132
Reactome    0           22          70          23          115
PlantCyc    0           0           0           11          11
guess       4->2        3->3        3->2        3->2        13->9
neighbour   0           0           0           0           0
No place (80%): the SBML puts its species in one compartment "place not stated", with no GO id. The drawing has a "location not stated" band.
75 of the 1613 have a UniProt location that is not one compartment; 89 have no enzyme; most others have an enzyme with no accession.
## Agreement (PathBank's place for the matched gold step, or the enzyme's UniProt entry; UniProt places by PathBank only)
set       before agree/disagree   after
fresh24   32/9                    36/4
dev24     19/11                   20/11
pb36      52/13                   56/11
set32     72/17                   87/12
all       175/50 (78%)            199/38 (84%)
By source, after: paper 77/19 (was 76/30), UniProt 45/3 (22/2), Reactome 64/13 (same), PlantCyc 10/0, guess 3/3 (3/5). No reference: 165.
Full replay fresh24+dev24 (same code except the last transport line, which changes no row there): 51/20 -> 56/15.
## Causes (40 disagreements read, seed 82, plus all changed steps)
1. Largest: the paper's cell, organ, fluid or vague word drawn as a compartment (glial cells, urine, cell, ROs, lumen, human feces).
2. Spellings of one compartment kept apart or unknown (IMM, mitochondrial IM, brain mitochondria, cell cytoplasm).
3. UniProt's wording was not read ("Mitochondrion matrix", "Cytoplasm, cytosol", "Plastid, chloroplast"), so db_place set almost nothing.
4. A transport's tissue end or extracellular end passed on to an enzyme step.
5. Reactome against PathBank (13): mostly a cytosol metabolite beside an ER membrane enzyme, or PathBank differs from the biology. Not changed.
6. Organism lacks the compartment: none in 2015 steps (no organelle in E. coli, no plastid in human). No rule built.
## Changed
places.py: a step's place is a known compartment or has a compartment word; more spellings; tissue qualifiers peeled.
db_place.py: one_place() reads UniProt values; cytosol+nucleus on one enzyme is cytosol; inner inside outer is the outer.
place_infer.py: a tissue end gives no place; no step is put outside the cell from transports alone.
Transport ends are unchanged (job 47).
## Changed solid steps (saved rows, apply.py): 112, all read
39 places removed: cells, organs, fluids or vague words, and two right compartments lost: fresh24 207 r3 and r17 "ROs" are replication
organelles the paper defines. An abbreviation with no compartment word is dropped.
17 renamed to the compartment: right.
56 added (54 UniProt, 2 guess): right or defensible, except
  wrong: s_shikimate r8 chorismate mutase, cytosol (the enzyme picked is the cytosolic isoform in a plastid route);
         dev24 117 r4 cysQ, plasma membrane (PathBank cytosol; peripheral protein on the cytosol side);
         fresh24 224 r13 STR3, cytosol (peroxisomal in SGD, per the reviewer); pb36 16 r75 "Phospholipases A2", extracellular (likely);
  doubtful: fresh24 215 r49 E. coli cellulase, extracellular (UniProt says Secreted).
## Found and extra
Saved rows, apply.py: found unchanged on every row.
Full replay, solid found/extra, dashed found/extra:
  fresh24  83/197 53/226 -> 83/196 53/220
  dev24   117/257 31/344 -> 117/257 31/339   (rows 107 and 110 re-run with the base run's replies, same.py)
The drop is duplicates that now merge (the same step once with "human feces", once with none). No step found less.
Raw full.py shows dev24 110 2 -> 0 found: the agent prompt lists places, so its cached call misses. With the same replies it is 2 -> 2.
pb36 and set32 were not fully replayed (no complete base replay); apply.py covers their places, not merges.
SBML: libsbml 0 errors on every replayed file, base and new. Non-compartment compartments left (transport ends only): Intracellular, Cell,
Brain, mammary epithelial cells, thyroid follicle cells.
## Lines (git diff --numstat)
t2pw_slim: +66 -25. tests: +33 -2. Unit: 374 passed, 0 surviving processes.
## Still wrong or open
- 80% of solid steps have no place. Next gain would be UniProt by EC and organism for enzymes with no accession (not built, not measured).
- A qualified name loses its tissue word without a note (merge.py, not my file). The quote still holds it.
- rejoin.INSIDE lacks the new mitochondrial outer membrane key (rejoin.py, not my file).
- Route guess is 3 right, 3 wrong against references (NAD synthetase in mitochondrion; urea r22 cytosol). Kept.
- One paper's place spread to another organelle (Pos5 "cytosol"): the paper's own place is kept by rule.
## Review conditions C1 to C3 (aeed2504; j82rev/VERDICT.md)
"cell"/"bacterial"/"tissue" no longer leave a bare matrix, stroma or envelope. Host, bacteria, yeast are not read off. Two transport ends
that become one key keep their own names (needs merge.py, outside the brief's three files, +5 -4). Real places added to the compartment
words. Whole body, ketone bodies, an organ's wall are no places. db_place.py not touched (job 85 owns it). lit.py and probe.py read as asked.
Saved-file check against ca7b09f6, every reaction and transport end of 106 rows: 2 changes, both set32 s_heme.
  r12 mitochondrial inner membrane (UniProt) -> "IMS side of the IMM" (the paper's own words, kept again by C3): right.
  r34 "matrix face of the inner membrane" (a route-end guess) -> none, its two neighbours now name different places.
Agreement either reference 199/38 -> 198/38 (the scorer does not read "IMS side of the IMM" as mitochondrion). No full replay rerun.
Unit: 375 passed, 0 surviving. Lines from d28f029f: t2pw_slim +84 -31, tests +47 -2.
## Scripts (run.sh <seconds> <label> <script>)
dbgold.py (PathBank, SELECT only), audit.py, t1.py, agree.py, t10.py, disread.py, apply.py (now with the transport pair rule), vs.py, t6.py, full.py, cmp.py, same.py, cmp3.py, sb.py.
Note: one "timeout" around same.sh killed a wrapper once; no python process was left and the rows were rerun.
## ERRORS row (text only)
| A63 | Compartments are often wrong | job 82 audit of 2015 solid steps of the saved rows | places.py took any unknown name as a compartment (cells, organs, fluids, "lumen"); several spellings of one compartment were unknown; db_place read UniProt values such as "Mitochondrion matrix" as unknown; a transport end could give a step a tissue or the outside of the cell | A step's place must be a compartment; more spellings; UniProt's broad-to-exact values read; no outside-the-cell place from transports alone. Agreement with PathBank or UniProt 175/50 to 198/38. Open from review: with the tissue word gone, merge.py can join a hedged (possible) copy into a solid step, so a hedge becomes a statement (dev24 107: a hedged haemoglobin now sits on the solid nitrite to NO step); old rule, wider reach now. Paper abbreviations such as "ROs" are dropped | fixed in part (job 82): 80% of solid steps still have no place; isoform and peripheral-membrane cases remain |
