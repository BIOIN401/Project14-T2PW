"""Risk 5: ring drawings of the OQ-61 hand payloads with regulators added (a link onto an enzyme, onto a transporter, a stated step modifier). usage: r3_ring2.py <tree>"""
import sys, hashlib
import xml.etree.ElementTree as ET
tree = sys.argv[1]
sys.path.insert(0, tree + "/src"); sys.path.insert(0, tree + "/tests")
import test_oq_61_cycle_ring as T
from t2pw.vision import diagram
from t2pw.vision.diagram import render as R
NS = "{http://www.w3.org/2000/svg}"

def link(a, b, rel):
    return {"name": f"{a} {rel} {b}", "left": a, "right": b, "interaction_type": rel}

def regs(p, enz_targets, mod_step=None):
    p["entities"]["compounds"] += [{"name": "Regulator"}, {"name": "Cofactor X"}]
    p["entities"]["proteins"] += [{"name": "Regprot"}]
    p["processes"]["interactions"] = [link("Regprot", t, "inhibits") for t in enz_targets] + [link("Regulator", enz_targets[0], "activates")]
    if mod_step is not None:
        p["processes"]["reactions"][mod_step]["modifiers"] = [{"entity": "Cofactor X", "entity_type": "compound", "role": "activator"}]
    return p

cases = {"cycle6": regs(T.cycle(6), ["E1", "E2"], 0), "urea": regs(T.urea(), ["ASS1", "ORNT1"], 1), "urea-nobranch": regs(T.urea(branch=False), ["OTC", "ARG1"], 2)}
for name, p in cases.items():
    dm, _ = T.model(p)
    rows = [r for r in diagram.candidates(dm, "ring") if r[0] == "ring"]
    print(name, "ring rows", len(rows))
    for r in rows:
        svg = r[3]
        res = diagram.selfcheck(dm, svg)
        root = ET.fromstring(svg)
        ents = [g.get("data-ent") for g in root.iter(NS + "g") if "n" in (g.get("class") or "").split() and g.get("data-ent")]
        regn = [e for e in ents if e and ("Regprot" in e or "Regulator" in e or "Cofactor" in e)]
        print("  ", r[1], "ok", res["ok"], [f[:70] for f in res["failures"]][:2], "reg nodes", len(regn), sorted(set(regn)), "crossings", r[6]["crossings"], "overlaps", r[6]["node_overlaps"], hashlib.sha256(svg.encode()).hexdigest()[:8])
