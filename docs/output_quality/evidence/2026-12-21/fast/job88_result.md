# Job 88: the scope rule (after the review)

Branch slim/fetch-j88, worktree C:/t/slimfetch/wt86, head b932da71 (bd14869e then the review fixes; base 38f81e78).
Not pushed, not merged. No model calls. Hold rows not opened. Job 89's six files not touched.
Lines against 38f81e78: t2pw_slim +107 -13, tests +66 -0. Unit tests: 412 passed, 0 surviving processes.

## The rule (build/scope.py, `mark`)
Only the working file is read. No KEGG fetch.
- A pathway with no compound that is the subject of its name is not judged; each step says so.
- A step belongs when it has the subject, cites a record of this pathway, is a paper step not marked as another pathway's,
  or shares a main compound with something that belongs (walked over solid steps).
- Otherwise it is dashed, only if every main compound has a KEGG id.
- `why` on every reaction and transport. A transport is never dashed. `scoped` keeps the old status, so a later step
  brings it back.
- Called in `agent._merge` and in run.py after verify. `run_agent` restores statuses when the loop ends.

## Review conditions
1. record() and judge() deleted; both callers call mark() on the working file.
2. The paper reason now reads "a paper states it; not marked as another pathway".
3. The "each too" split went with record().
4. Two reasons now: "only side, currency and shared compounds" and "a main compound has no KEGG id".
5. Replay, go lists and tests rerun. RHEA:78259 and RHEA:19501 are now counted as on the pathway (63 off, 60 good).
Transports: given a reason (3 lines), not dashed.

## Results
- Saved rows (106, 2042 solid steps): 16 dashed, 0 gold.
- Go lines put into the file the loop starts from: 23 of 63 off caught, 3 of 60 good lost (ornithine to citrulline,
  N-acetylglutamate synthesis, 4-hydroxybenzaldehyde to 4-hydroxybenzoate). 3 of 26 dashed are real, 12%.
  This is over the brief's limit of 1 in 10. Two of the 3 come from the 5-use hub limit (review finding 4, open).
- Go lists on their own, no file: 14 dashed, 10 off, 4 good.

### The 16 dashed saved steps, my reading
| Row | Step | Label |
|---|---|---|
| Lysine degradation | nicotinamide methylation | neighbour |
| Enterobactin biosynthesis | O-phosphoserine to serine | neighbour |
| Ergosterol biosynthesis | zymosterol to fecosterol | **real** |
| Tryptophan metabolism | adenosine to inosine | neighbour |
| Folate metabolism | choline to choline phosphate | neighbour |
| Folate metabolism | choline to acetylcholine | neighbour |
| Folate metabolism | acetylcholine hydrolysis | neighbour |
| Folate metabolism | acylcholine hydrolysis | neighbour |
| Shikimate pathway | aminodeoxychorismate to para-aminobenzoate | neighbour |
| Urea cycle | arginine to citrulline and NO | borderline (on KEGG's arginine map with the cycle, not in Reactome's) |
| Pterin biosynthesis | xanthine to urate | neighbour |
| Phospholipid biosynthesis | long-chain fatty acid to acyl-CoA | borderline |
| Xylitol degradation | glycerol 3-phosphate to glycerol | neighbour |
| L-alanine metabolism | L-serine to D-serine | neighbour |
| L-alanine metabolism | O-phosphoserine to L-serine | neighbour |
| L-alanine metabolism | 2-acetolactate to pyruvate | neighbour |

13 neighbour, 1 real, 2 borderline. Own reading, no page opened.

## The loop replay (job 87 replay, 44 rows, no model)
Against 38f81e78: same final statuses, calls and step counts. 6 of 386 prompts now show a step as possible that did not
before. In the replays' final pathways mark() dashes 4: 3 neighbours (acetolactate decarboxylation; G6PDH and
glucose 6-phosphate isomerase under xylitol degradation) and 1 real step (UTP + glucose 1-phosphate to UDP-glucose under
lactose synthesis, apart only because the next step of the route is not in the file). The complete saved run keeps it.

## Weak points
- The no-fetch form was found by the review on these same rows and lists. No unseen set tests it.
- 42 of 106 saved rows have no subject compound and are not judged (the review's count).
- Neighbours stay when they share one compound with the route. The review read 8 of 14 "it shares" steps as neighbours.
- "It shares X with step r8" does not say why r8 belongs.
- Carrier proteins and byproducts join steps (review finding 9).
- The next job, the model's own link, is not built.

## Not tested
- A live loop or a live full run. The review ran run()'s final call on four saved rows with the earlier code; the same
  line now calls mark() and was not rerun end to end.

## Follow-up once job 89 is merged (display)
The reason is in pathway.json only.
- out/sbml.py, reaction loop of write_sbml, after `lines += [f"{e.db} {e.accession}" ... in RECORDS][:3]` (the `rx` loop):
  `if r.why: lines.append(f"Scope: {r.why}.")` (the `tx` loop takes the same line with `t.why`)
- out/drawing.py, after `if r.id in other: rec["name"] += f" [{other[r.id]}]"`:
  `if r.why: rec["name"] += f" [{r.why[:120]}]"`

## ERRORS.md row
| A69 | A step of a neighbouring pathway stays solid | Nothing asked whether a step belongs to the named pathway; reaching the subject by compound names loses about half the real steps | Job 88: build/scope.py records `why` on every step of the working file and dashes one that no chain links to the subject, a cited record or a core paper step, when its main compounds have KEGG ids. 16 of 2042 saved solid steps dashed (13 neighbour, 1 real, 2 borderline). Go lines in a real file: 23 of 63 off caught, 3 of 60 good lost. Names limit it, and a row with no subject compound is not judged | partly fixed |

## Scripts (C:/t/slimfetch/j88, run with `bash run.sh <label> <script>`)
Current head: replay.py, infile.py (with lib.py, link_const.py, copied from the review), gotest.py, rp.sh + rp.py +
cmp.py + chk.py (loop replay), unit.sh.
Form tables of the first round: common.py, measure.py, m2.py to m4.py. m5.py, m6.py, why.py, kept.py and plants.py call
the removed record() and judge(), so they run only on bd14869e.
