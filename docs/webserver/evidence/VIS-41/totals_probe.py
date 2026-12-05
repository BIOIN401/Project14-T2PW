from pathlib import Path
import libsbml
D = Path("C:/t/vis-runs/scratch/sm-r2/vis41")
for tag in ("base", "after", "after_1369c30a"):
    w = e = 0
    for f in sorted((D / tag).glob("*.sbml")):
        doc = libsbml.readSBMLFromString(f.read_text(encoding="utf-8"))
        doc.checkConsistency()
        for i in range(doc.getNumErrors()):
            if doc.getError(i).getSeverity() >= 2:
                e += 1
            else:
                w += 1
    print("TOTAL", tag, "warnings", w, "errors", e)
