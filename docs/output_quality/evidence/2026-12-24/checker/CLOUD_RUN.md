# What the cloud checking session does

Cloud environment `project14-t2pw` (reaches rest.kegg.jp and rest.uniprot.org). Branch `claude/auto-step-checker-tuhnkf`,
pushes there only. No model runs, no merge, no paper text. KEGG at 2 requests a second or fewer, which the code keeps by itself.

1. `python3 docs/output_quality/evidence/2026-12-24/checker/labelled.py` (standard library only, nothing to install).
   Commit `labelled_result.csv` and the printed table as `LABELLED.md` beside it. A crash or a wrong reading of a real KEGG
   or UniProt answer is a fault of the checker: mend it in `slim/tests/set/dbcheck.py`, say what it was. A step that
   disagrees with its label is a result, not a fault: do not tune the rules to the labels.
2. When branch `data/model-runs-1224` exists: `python3 slim/tests/set/models.py <rows.csv> <batch> --gold <dir>`. The layout it
   needs is in the head of `models.py`. Commit `REPORT.md` and `steps.csv` here. Then compare `steps.csv` with the marks already
   made by hand: counts of agreement and the kinds of disagreement, as they are.
3. If the branch is not there, stop after step 1 and say so.
