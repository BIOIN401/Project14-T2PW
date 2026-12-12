"""OQ-70 round 3: what actors/transporters the OQ-20 output stages leave in the four payloads, and where each lands in the SBML.
usage: actors.py <dir with <slug>/final_payload.json and served.sbml>"""
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

d = Path(sys.argv[1])
core = "{http://www.sbml.org/sbml/level3/version2/core}"
t2 = "{urn:t2pw:clean-model:1}"
for slug in sorted(p.name for p in d.iterdir() if p.is_dir()):
    fm = json.loads((d / slug / "final_payload.json").read_text(encoding="utf-8"))
    pr = fm["processes"]
    prov = Counter()
    names = {}
    for r in pr.get("reactions", []):
        for e in r.get("enzymes") or []:
            prov[("reaction-enzyme", e.get("provenance"))] += 1
            if e.get("provenance") == "inferred":
                names.setdefault("inferred_enzymes", []).append((r.get("name"), e.get("entity")))
    ntr = 0
    for t in pr.get("transports", []):
        for e in t.get("transporters") or []:
            ntr += 1
            prov[("transporter", e.get("provenance"))] += 1
            names.setdefault("transporters", []).append((t.get("name"), e.get("entity"), e.get("provenance")))
    print(slug, "reactions", len(pr.get("reactions", [])), "transports", len(pr.get("transports", [])), "transporter refs", ntr, dict(prov))
    for k, v in names.items():
        print("   ", k, v)
    root = ET.fromstring((d / slug / "served.sbml").read_bytes())
    model = root.find(core + "model")
    sp = {s.get("id"): s.get("name") for s in model.iter(core + "species")}
    rows = Counter()
    for rx in model.iter(core + "reaction"):
        for m in rx.iter(core + "modifierSpeciesReference"):
            pv = m.find(core + "annotation/" + t2 + "info/" + t2 + "provenance")
            tr = m.find(core + "annotation/" + t2 + "info/" + t2 + "transporter") is not None
            reg = m.find(core + "annotation/" + t2 + "info/" + t2 + "regulation") is not None
            rows[(m.get("sboTerm"), pv.get("label") if pv is not None else "MISSING", "transporter" if tr else "", "regulator" if reg else "")] += 1
            if pv is not None and pv.get("label") == "inferred" and not reg:
                print("    inferred modifier", rx.get("name"), "->", sp.get(m.get("species")), "| attrs", dict(pv.attrib))
    print("   modifiers (sbo, provenance, transporter, regulator):", dict(rows))
    ixs = list(model.iter(t2 + "interaction"))
    tnames = {sp.get(m.get("species")) for rx in model.iter(core + "reaction") for m in rx.iter(core + "modifierSpeciesReference")
              if m.find(core + "annotation/" + t2 + "info/" + t2 + "transporter") is not None}
    print("   transporters in the SBML:", sorted(tnames))
    print("   links onto a transporter (finding 2):", [(i.get("sourceName"), i.get("kind"), i.get("sign"), i.get("targetName"), "modifierOn=%s" % i.get("modifierOn")) for i in ixs if i.get("targetName") in tnames])
    print("   links FROM a transporter:", [(i.get("sourceName"), i.get("kind"), i.get("targetName")) for i in ixs if i.get("sourceName") in tnames])
    print("   interactions", len(ixs), "annotation-only:", [(i.get("sourceName"), i.get("targetName"), i.get("annotationOnlyBecause")) for i in ixs if i.get("annotationOnlyBecause")])
