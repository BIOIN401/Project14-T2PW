"""python shape.py <out dir> [csv]: per pathway, solid steps with no place and how the solid steps hang together. Hold rows are skipped by name.
Joined = two steps share a molecule that is no currency (ATP, water, NAD ... as t2pw_slim/vendor/currency.py), same molecule = same KEGG id or same compound id."""
import csv, json, re, sys
from collections import Counter
from pathlib import Path
from t2pw_slim.vendor.currency import family, is_currency, is_subject
SMALL = {"C00001", "C00080", "C00011", "C00007", "C00014", "C00009", "C00013", "C00027"}
HOLD = {19, 20, 22, 24, 25, 28, 29, 31, 33, 36}
def groups(steps, key):
    par = {i: i for i in range(len(steps))}
    def root(i):
        while par[i] != i: i = par[i]
        return i
    first = {}
    for i, s in enumerate(steps):
        for k in key(s):
            if k in first: par[root(i)] = root(first[k])
            else: first[k] = i
    return sorted(Counter(root(i) for i in par).values(), reverse=True)
def row(pw):
    comp = {c["id"]: c for c in pw.get("compounds", [])}
    def cur(c):
        n, x, k = c.get("name") or "", c.get("chebi"), c.get("kegg")
        return is_currency(n, x, k) and not is_subject(family(n, x, k), pw.get("name") or "")
    def mains(s):  # as backed.py: a side of currency alone is read whole, but water, H+, CO2, O2, ammonia and phosphate join nothing
        out = set()
        for side in (s.get("inputs", []), s.get("outputs", [])):
            cs = [c for p in side if (c := comp.get(p.get("ref")))]
            for c in [c for c in cs if not cur(c)] or [c for c in cs if c.get("kegg") not in SMALL]: out.add(c.get("kegg") or c["id"])
        return out
    solid = [r for r in pw.get("reactions", []) if r.get("status") != "possible"]
    every = pw.get("reactions", [])
    g = groups(solid, mains); gp = groups(solid, lambda s: {(k, s.get("place")) for k in mains(s)}); ga = groups(every, mains)
    none = [r for r in solid if not r.get("place")]
    return dict(solid=len(solid), alone=g.count(1) if len(solid) > 1 else 0, pieces=len(g), biggest=g[0] if g else 0, pieces_by_place=len(gp),
                drawn_steps=len(every), drawn_pieces=len(ga), no_place=len(none), copied_place=sum(bool(r.get("place") and r.get("place_inferred") and not r.get("place_from")) for r in solid),
                noplace_no_enzyme=sum(not r.get("enzymes") and not r.get("ec") for r in none))
def why(pw):
    notes = {}
    for n in pw.get("notes", []): notes.setdefault(n.get("about"), []).append(n.get("text") or n.get("message") or "")
    out = Counter(); ex = {}
    for r in pw.get("reactions", []):
        if r.get("status") == "possible" or r.get("place"): continue
        t = [x for x in notes.get(r["id"], []) if re.search(r"UniProt|place|location|compartment", x, re.I)]
        prot = {p["id"]: p for p in pw.get("proteins", [])}; ps = [prot[e] for e in r.get("enzymes", []) if e in prot]
        if not t:
            acc, ec = any(p.get("uniprot") for p in ps), bool(r.get("ec") or any(p.get("ec") for p in ps))
            k = f"NO NOTE: enzyme named {bool(ps)}, UniProt accession {acc}, EC {ec}"; out[k] += 1; ex.setdefault(k, r["id"] + " " + str([p.get("name") for p in ps][:2]) + str(r.get("ec")) + " " + str([(e.get("db"), e.get("accession")) for e in r.get("evidence", [])][:3])); continue
        k = "SEVERAL PLACES" if "not one known compartment" in t[-1] else re.sub(r"\b[A-Z][A-Z0-9]{5,9}\b|\d[\d.\-]*|\"[^\"]*\"|\([^)]*\)", "#", t[-1])[:95] if t else ("no note, enzyme or EC known" if r.get("enzymes") or r.get("ec") else "no note, no enzyme and no EC")
        out[k] += 1; ex.setdefault(k, (t[-1][:230] if t else ""))
    return out, ex
rows, W, EX = [], Counter(), {}
for d in sorted(Path(sys.argv[1]).iterdir()):
    m = re.search(r"pb36_(\d+)$", d.name)
    if d.name.startswith("hold") or (m and int(m[1]) in HOLD) or not (d / "pathway.json").exists(): continue
    pw = json.loads((d / "pathway.json").read_text("utf-8"))
    rows.append({"row": d.name, "pathway": pw.get("name"), "organism": pw.get("organism"), **row(pw)})
    w, e = why(pw); W += w
    for k, v in e.items(): EX.setdefault(k, v)
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", newline="", encoding="utf-8") as h: c = csv.DictWriter(h, rows[0]); c.writeheader(); c.writerows(rows)
T = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ("row", "pathway", "organism")}
has = [r for r in rows if r["solid"]]
print("rows", len(rows), "with solid steps", len(has), T)
print("in one piece", sum(r["pieces"] == 1 for r in has), "| 2 to 3", sum(2 <= r["pieces"] <= 3 for r in has), "| 4 or more", sum(r["pieces"] > 3 for r in has), "| share in biggest piece %.2f" % (sum(r["biggest"] for r in has) / T["solid"]))
print("no place in any solid step:", sum(r["no_place"] == r["solid"] for r in has), "| every step placed:", sum(r["no_place"] == 0 for r in has))
for o, n in Counter(r["organism"] for r in has).most_common(8):
    q = [r for r in has if r["organism"] == o]; print("  ", o, "rows", n, "solid", sum(r["solid"] for r in q), "no place", sum(r["no_place"] for r in q), "alone", sum(r["alone"] for r in q))
print("WHY no place"); [print(n, "|", k, "| e.g.", EX[k]) for k, n in W.most_common(16)]
print("WORST pieces"); [print(r["row"], r["pathway"], r["solid"], "steps", r["pieces"], "pieces", r["alone"], "alone", r["no_place"], "no place") for r in sorted(has, key=lambda r: -r["pieces"])[:12]]
