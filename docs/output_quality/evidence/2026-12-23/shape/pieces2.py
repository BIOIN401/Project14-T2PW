"""python pieces2.py <shape.py> <ancestors.json> <out dir> [csv]: pieces by the old rule (shape.py) and by the reader's rule, side by side.
Reader's rule (2026-12-26): a step that only turns over currency is no piece; a class of molecules (is_class) and a member of it are one node, when ChEBI
puts the class above the member (is_a, any distance, OLS4). No names in here. Only a measure: no pass mark uses it until Angad says so.
ponytail: a member whose ChEBI entry is another charge form than the class's branch is missed; add conjugate forms if that matters."""
import csv, json, re, sys, time, urllib.parse, urllib.request
from pathlib import Path
src = Path(sys.argv[1]).read_text("utf-8"); g = {}; exec(src[:src.index("def why(pw)")], g)
STORE = Path(sys.argv[2]); ANC = json.loads(STORE.read_text("utf-8")) if STORE.exists() else {}
def above(x):
    if x not in ANC:
        u = urllib.parse.quote(urllib.parse.quote("http://purl.obolibrary.org/obo/" + x.replace(":", "_"), safe=""), safe="")
        time.sleep(0.4)
        try:
            out, n, pages = [], 0, 1
            while n < pages:  # the service sends 50 a page, whatever size asks for
                with urllib.request.urlopen(f"https://www.ebi.ac.uk/ols4/api/ontologies/chebi/terms/{u}/ancestors?page={n}", timeout=40) as h: d = json.load(h)
                out += [t["obo_id"] for t in d.get("_embedded", {}).get("terms", []) if t.get("obo_id")]; pages = d["page"]["totalPages"]; n += 1
            ANC[x] = out
        except Exception as e:
            print("no answer", x, e); return []
        STORE.write_text(json.dumps(ANC), "utf-8")
    return ANC[x]
def both(pw):
    comp = {c["id"]: c for c in pw.get("compounds", [])}
    cur = lambda c: g["is_currency"](c.get("name") or "", c.get("chebi"), c.get("kegg")) and not g["is_subject"](g["family"](c.get("name") or "", c.get("chebi"), c.get("kegg")), pw.get("name") or "")
    key = lambda c: c.get("kegg") or c["id"]
    solid = [r for r in pw.get("reactions", []) if r.get("status") != "possible"]
    sides = lambda s: [[c for p in s.get(k, []) if (c := comp.get(p.get("ref")))] for k in ("inputs", "outputs")]
    old = g["row"](pw)["pieces"]
    real = [s for s in solid if not all(cur(c) for side in sides(s) for c in side)]
    def mains(s):  # shape.py's rule
        return [c for side in sides(s) for c in ([c for c in side if not cur(c)] or [c for c in side if c.get("kegg") not in g["SMALL"]])]
    plain = g["groups"](real, lambda s: {key(c) for c in mains(s)})
    cls = {c["chebi"]: key(c) for s in real for c in mains(s) if c.get("is_class") and c.get("chebi")}
    def keys(s):
        out = {key(c) for c in mains(s)}
        if cls and len(plain) > 1: out |= {cls[a] for c in mains(s) if c.get("chebi") for a in above(c["chebi"]) if a in cls}
        return out
    new = g["groups"](real, keys)
    return dict(solid=len(solid), pieces_old=old, currency_only=len(solid) - len(real), pieces_no_currency=len(plain), pieces_reader=len(new), biggest_reader=new[0] if new else 0)
if __name__ == "__main__":
    rows = []
    for d in sorted(Path(sys.argv[3]).iterdir()):
        m = re.search(r"pb36_(\d+)$", d.name)
        if d.name.startswith("hold") or (m and int(m[1]) in g["HOLD"]) or not (d / "pathway.json").exists(): continue
        rows.append({"row": d.name, **both(json.loads((d / "pathway.json").read_text("utf-8")))})
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w", newline="", encoding="utf-8") as h: c = csv.DictWriter(h, rows[0]); c.writeheader(); c.writerows(rows)
    print("rows", len(rows), {k: sum(r[k] for r in rows) for k in rows[0] if k != "row"})
    for k in ("pieces_old", "pieces_no_currency", "pieces_reader"): print(k, "one piece", sum(r[k] == 1 for r in rows), "| 2 to 3", sum(2 <= r[k] <= 3 for r in rows), "| 4 or more", sum(r[k] > 3 for r in rows))
    print("changed", [(r["row"], r["solid"], r["pieces_old"], r["pieces_no_currency"], r["pieces_reader"]) for r in rows if r["pieces_old"] != r["pieces_reader"]])
