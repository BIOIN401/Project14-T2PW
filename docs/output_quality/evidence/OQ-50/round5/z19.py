"""z19.py INTDIR HEADPREFIX slug[=label]... : per pathway, name-independent: for every SBML reaction / transport id the compartments of its modifiers (enzymes, transporters, regulators) and of its reactants/products, int vs head; plus each t2pw:interaction by position."""
import sys, os, json
sys.path.insert(0, "C:/t/oq/OQ-50/src")
from t2pw.vision.checks.output_checks import sbml_facts
def load(p):
    sf = sbml_facts(open(p, encoding="utf-8").read())
    sp = sf["species"]
    rx = {}
    for r in sf["reactions"]:
        rx[r["id"]] = {"name": r["name"], "mod": sorted((sp[s]["comp"], sp[s]["name"]) for s, _ in r["modifiers"] if s in sp),
                       "part": sorted(sp[s]["comp"] for s, _ in r["reactants"] + r["products"] if s in sp)}
    ix = [(i["source"], sp[i["source_species"]]["comp"] if i["source_species"] in sp else "?", i["target"], sp[i["target_species"]]["comp"] if i["target_species"] in sp else "?") for i in sf["interactions"]]
    return rx, ix
a, b = sys.argv[1:3]
for spec in sys.argv[3:]:
    slug, _, lab = spec.partition("=")
    RA, IA = load(os.path.join(a, slug, "served.sbml")); RB, IB = load("C:/t/vis-runs/out/oq/%s-%s/%s/served.sbml" % (b, lab or slug, slug))
    print("== %s: %d reactions int, %d head; %d interactions int, %d head" % (slug, len(RA), len(RB), len(IA), len(IB)))
    for rid in sorted(set(RA) | set(RB), key=lambda x: (x[0], int(x[2:]) if x[2:].isdigit() else 0)):
        x, y = RA.get(rid), RB.get(rid)
        if x is None or y is None: print("  %s only in %s" % (rid, "head" if x is None else "int")); continue
        ma, mb = [c for c, _ in x["mod"]], [c for c, _ in y["mod"]]
        if ma != mb or x["part"] != y["part"]:
            print("  %s %s\n     modifiers int %s\n     modifiers head %s\n     participants int %s head %s" % (rid, y["name"][:60], x["mod"], y["mod"], x["part"], y["part"]) if ma != mb else "  %s %s: participant places int %s head %s" % (rid, y["name"][:50], x["part"], y["part"]))
    for k, (u, v) in enumerate(zip(IA, IB)):
        if (u[1], u[3]) != (v[1], v[3]): print("  interaction %d %s>%s: int %s/%s head %s/%s" % (k, v[0], v[2], u[1], u[3], v[1], v[3]))
