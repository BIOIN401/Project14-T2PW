import json, re, sys
from pathlib import Path
from collections import Counter
sys.stdout.reconfigure(encoding="utf-8")
import libsbml
R = Path("C:/t/vis-runs/out/oq")
for slug in ("biotin", "irinotecan", "urea_cycle", "artemisinin"):
    old, new = R / f"oq72base-{slug}" / slug, R / f"oq72-{slug}" / slug
    print("==", slug)
    for lab, d in (("base ", old), ("after", new)):
        s = (d / "served.sbml").read_text(encoding="utf-8")
        rx = re.findall(r"<reaction .*?</reaction>", s, re.S)
        with_rhea = sum(1 for r in rx if "identifiers.org/rhea/" in r)
        rev = sum(1 for r in rx if 'reversible="true"' in r)
        doc = libsbml.readSBMLFromString(s)
        nerr = doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) + doc.getNumErrors(libsbml.LIBSBML_SEV_FATAL)
        ck = json.load(open(d / "checks.json", encoding="utf-8"))
        cnt = Counter(f["check"] + ":" + f["severity"] for f in ck["findings"])
        print(lab, "reactions", len(rx), "rhea-annotated", with_rhea, "reversible=true", rev, "libsbml errors", nerr, "findings", sum(cnt.values()), "errors", sum(v for k, v in cnt.items() if k.endswith(":error")))
    for st in ("auto", "bands", "cell", "spine"):
        a, b = (old / f"{st}.svg").read_bytes(), (new / f"{st}.svg").read_bytes()
        da = re.sub(rb'<marker id="arrs".*?</marker>', b"", a, flags=re.S)
        db = re.sub(rb'<marker id="arrs".*?</marker>', b"", b, flags=re.S)
        print("  svg", st, "identical" if a == b else ("identical apart from the arrs marker" if da == db else "DIFFERENT"), len(a), len(b))
    fa = Counter((f["check"], f["where"], f["detail"]) for f in json.load(open(old / "checks.json", encoding="utf-8"))["findings"])
    fb = Counter((f["check"], f["where"], f["detail"]) for f in json.load(open(new / "checks.json", encoding="utf-8"))["findings"])
    print("  findings only after:", sum((fb - fa).values()), "only base:", sum((fa - fb).values()))
    for k, n in sorted((fb - fa).items())[:6]:
        print("     +", n, k[0], k[1][:40], "|", k[2][:200])
    for k, n in sorted((fa - fb).items())[:6]:
        print("     -", n, k[0], k[1][:40], "|", k[2][:200])
    s = (new / "served.sbml").read_text(encoding="utf-8")
    print("  rhea ids in the file:", len(set(re.findall(r"identifiers.org/rhea/(\d+)", s))), sorted(set(re.findall(r"identifiers.org/rhea/(\d+)", s))))
