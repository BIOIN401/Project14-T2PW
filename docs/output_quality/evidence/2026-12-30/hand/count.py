"""Job 307, counts only: which faults stand in each saved pathway. No reasons, no verdict on any step.
Reads job 290's allowed rows (hold rows and off-limit folders are dropped by path there) through the package's own helpers."""
import json, os, re, sys
from collections import Counter
from pathlib import Path
T = os.environ["PYTHONPATH"].split(os.pathsep)[0]
sys.path[:0] = ["C:/t/slimfetch/j290", T, T + "/tests/set"]
from rows290 import rows
import backed as B
from t2pw_slim.model import Pathway
from t2pw_slim.llm.second_look import title_matches
from t2pw_slim.out.describe import _Route, _solid, loose_ends
from t2pw_slim.out.describe_terms import _Text
from t2pw_slim.out.sbml import shown

NEW = Path("C:/t/slimfetch/j300/out/new")  # the replay with 290, 291 and 300 in, where it exists


def repeats(d, ids):
    comp = {c["id"]: c for c in d["compounds"]}
    same = lambda i: comp[i].get("kegg") or comp[i].get("chebi") or comp[i]["name"].casefold()
    seen, n = [], 0
    for r in d["reactions"]:
        if r["id"] not in ids:
            continue
        key = tuple(frozenset(same(i) for i in B.mains(comp, r[k])) for k in ("inputs", "outputs"))
        n += key in seen
        seen.append(key)
    return n


def one(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    pw = Pathway.from_dict(d)
    t = _Text(pw)
    vis = [r for r in pw.reactions if shown(r)]
    solid = [r for r in vis if _solid(r)]
    faded = [r for r in vis if r.status == "possible"]
    out = {"name": pw.name, "organism": pw.organism, "solid": len(solid), "faded": len(faded),
           "unconfirmed": sum(r.unconfirmed for r in faded)}
    best, every = title_matches(pw)
    ids = set(best) or set(every)
    makes = lambda rs: {p.ref for r in rs for p in r.outputs + (r.inputs if r.reversible else [])}
    uses = {p.ref for r in solid for p in r.inputs}
    out["title"] = ("not a synthesis title" if not re.search(r"(?i)synthesis", pw.name) else "no match" if not ids
                    else "made" if ids & makes(solid) else "faded only" if ids & makes(faded) else "used only" if ids & uses else "in no step")
    route = _Route(t, solid)
    out["pieces"] = route.pieces() if solid else 0
    ends = loose_ends(pw)
    out["ends_faded"] = sum(e["kind"] == "continues" and bool(e["dashed"]) for e in ends)
    out["repeats"] = repeats(d, {r.id for r in solid})
    out["noplace"] = sum(not r.place for r in solid)
    out["papers"] = len(pw.papers)
    return out


res = {}
for n, p in rows.items():
    q = NEW / f"{n}.json"
    src = q if q.exists() else Path(p) / "pathway.json"
    try:
        res[n] = {**one(src), "replayed": q.exists()}
    except Exception as e:
        print("ERROR", n, type(e).__name__, e)
json.dump(res, open("C:/t/slimfetch/j307/counts.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

seen, distinct = set(), {}
for n, r in res.items():
    k = (r["name"].casefold(), r["organism"].casefold())
    if k not in seen:
        seen.add(k)
        distinct[n] = r
FAULT = {
    "no confirmed step": lambda r: not r["solid"],
    "synthesis title, no confirmed step makes a title molecule": lambda r: r["title"] not in ("made", "not a synthesis title"),
    "  .. only a faded step makes it": lambda r: r["title"] == "faded only",
    "  .. only used": lambda r: r["title"] == "used only",
    "  .. listed, in no step": lambda r: r["title"] == "in no step",
    "  .. no molecule matches the title": lambda r: r["title"] == "no match",
    "gap: confirmed steps in 2+ pieces": lambda r: r["pieces"] > 1,
    "route waits on a faded step (loose end)": lambda r: r["ends_faded"] > 0,
    "any faded step": lambda r: r["faded"] > 0,
    "faded steps >= confirmed steps": lambda r: r["faded"] and r["faded"] >= r["solid"],
    "a confirmed step repeated": lambda r: r["repeats"] > 0,
    "a confirmed step with no place": lambda r: r["noplace"] > 0,
    "half or more confirmed steps with no place": lambda r: r["solid"] and 2 * r["noplace"] >= r["solid"],
    "no paper": lambda r: not r["papers"],
}
sets = {"plant44": {n: r for n, r in res.items() if n.startswith("n2_")}, "all": res, "distinct": distinct}
print({k: len(v) for k, v in sets.items()}, "replayed", sum(r["replayed"] for r in res.values()))
print("synthesis titles", {k: sum(r["title"] != "not a synthesis title" for r in v.values()) for k, v in sets.items()})
for f, fn in FAULT.items():
    print(f"{f:60s}", *(f"{k} {sum(bool(fn(r)) for r in v.values()):4d}" for k, v in sets.items()))
for k, v in sets.items():
    print(k, "steps: solid", sum(r["solid"] for r in v.values()), "faded", sum(r["faded"] for r in v.values()),
          "of them unconfirmed", sum(r["unconfirmed"] for r in v.values()), "repeats", sum(r["repeats"] for r in v.values()),
          "no place", sum(r["noplace"] for r in v.values()))
    clean = [n for n, r in v.items() if r["solid"] and r["title"] in ("made", "not a synthesis title") and r["pieces"] == 1 and not r["repeats"]
             and not r["noplace"] and not r["ends_faded"]]
    print("  none of: title, gap, waits on faded, repeat, no place:", len(clean))
