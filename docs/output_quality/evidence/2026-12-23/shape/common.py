"""Rows, gold files and per-gold-step hits, the same way tests/set/backed.py picks and matches them."""
import csv, json, os, re
from pathlib import Path
import score
from backed import CURRENCY, CURRENCY_IDS
from t2pw_slim.lookup.net import fetcher
from t2pw_slim.lookup.http import Throttle, UrllibFetcher
from backed_records import Records

OUT = Path("C:/t/slimfetch/on/out/j148b")
HERE = Path("C:/t/slimfetch/miss4")
TESTS = Path(__file__).resolve().parents[5] / "slim" / "tests"  # this tree's scorer and lists
HOLD = {"19", "20", "22", "24", "25", "28", "29", "31", "33", "36"}


def rec():
    return Records(fetcher(os.environ["SLIM_CACHE_DIR"], UrllibFetcher(Throttle(), timeout=90)))


def rows():
    maps = {r["n"]: r for m in ("fresh24", "dev24", "pb36") for r in csv.DictReader(open(f"C:/t/fast/{m}_map.csv", encoding="utf-8"))}
    sets = {r["key"]: r for r in csv.DictReader((TESTS / "set" / "set.csv").open(encoding="utf-8"))}
    for d in sorted(OUT.iterdir()):
        kind, _, n = d.name.partition("_")
        if kind == "hold" or (kind == "pb36" and n in HOLD):
            continue
        if kind == "set32":
            gf = TESTS / "gold" / f"{sets[n[2:]]['pathbank']}.json"
        else:
            if not maps[n]["pw"]:
                continue
            gf = Path("C:/t/fast/pbgold") / f"{maps[n]['pw']}.json"
        yield d.name, d, json.loads((d / "pathway.json").read_text(encoding="utf-8")), json.loads(gf.read_text(encoding="utf-8"))


def all_solid(pw):
    return {**pw, "reactions": [{**r, "status": "filled"} if r.get("status") == "possible" else r for r in pw.get("reactions", [])]}


def hits(pw, gold):
    """{gold index: run reaction ids that can stand for it}, score.match's three passes."""
    ids = [r["id"] for r in pw.get("reactions", []) if r.get("status") != "possible"]
    steps, lsteps = score.run_steps(pw), score.run_steps(pw, True)
    ge, gl = score.gold_steps(gold), score.gold_steps(gold, True)
    used = set().union(*(a | b for a, b in score.gold_steps(gold, True, True)))
    out = {}
    for gi, (gin, gout) in enumerate(ge):
        h = {i for i, (a, b) in enumerate(steps) if gin & a and gout & b}
        if not h:
            lin, lout = gl[gi]
            h = {i for i, (a, b) in enumerate(lsteps) if lin & a and lout & b}
        if not h:
            h = score.chain_hit(gi, gl, lsteps, used) or set()
        if h:
            out[gi] = [ids[i] for i in sorted(h)]
    return out


def label(g):
    return " + ".join(g.get("inputs", [])) + " -> " + " + ".join(g.get("outputs", []))


def notes_of(pw):
    out = {}
    for n in pw["notes"]:
        out.setdefault(n["about"], []).append(n["text"])
    return out


def reason(pw, r, notes):
    """Why a possible reaction is possible: the gate that dashed a solid step first, else what the database step carries."""
    from types import SimpleNamespace
    from t2pw_slim.lookup.kegg_solid import MAP, own_map
    text = " ## ".join(notes.get(r["id"], []))
    ev = r.get("evidence", [])
    enote = " ## ".join(e.get("note") or "" for e in ev)
    why = r.get("why") or ""
    if r.get("unconfirmed"):
        return "no database record or Rhea match (job 126 ruling)"
    if r.get("scoped"):
        if "same compounds stand on both sides" in text:
            return "scope: same compounds both sides"
        if "marked as another" in why:
            return "scope: marked another pathway's"
        return "scope: no link to the subject"
    if "Made possible:" in text:
        return "off-route neighbour (checks/off_route)"
    if "written the other way round, so it is only possible" in text:
        return "mirror of a solid step"
    if "R00220" in enote and "ruling" in enote:
        return "held reaction (R00220 ruling)"
    if "quote is not about" in text or "quote organism" in text.lower():
        return "quote is another organism's"
    if "only joins two compounds" in text:
        return "KEGG connect join (job 58: never solid)"
    if "only possible" in enote and "no gene for it" in enote:
        return "KEGG: no organism gene"
    if "paper states the reverse step" in enote:
        return "KEGG: paper states the reverse"
    maps = [m[1] for e in ev if e.get("db") == "KEGG" and (m := MAP.search(e.get("note") or ""))]
    if maps:
        own = any(own_map(SimpleNamespace(name=pw["name"], run=pw.get("run", {})), t) for t in maps)
        gene = " genes for EC " in enote
        if own:
            return "KEGG own map: " + ("gene, but held (oxygen/water, reverse, alternatives)" if gene else "no organism gene or no EC")
        return "KEGG map not the pathway's own: " + ("organism has gene" if gene else "no organism gene or no EC")
    if "serine breakdown run backwards" in text or "breakdown run backwards" in text:
        return "KEGG: breakdown run backwards"
    if "KEGG split" in enote and "only possible" in enote:
        return "KEGG split step, only possible"
    if "Neither UniProt nor" in text:
        return "UniProt line: no direction"
    m = re.search(r"Search loop: the model proposed this step, but no tool result backs it \((.*?)\), so it", text)
    if m:
        w = m[1]
        if "has no gene" in w:
            return "search loop: cited id, organism has no gene"
        if "no EC number is known" in w:
            return "search loop: cited id has no EC, gene not checkable"
        if "quote" in w:
            return "search loop: quote not grounded"
        return "search loop: other (no tool result backs it)"
    if "stays possible: solid step" in text:
        return "search loop: copy of a solid step"
    if any(e.get("kind") == "paper" for e in ev) and not any(e.get("kind") == "db" for e in ev):
        return "paper only, called unclear or possible"
    if any(e.get("db") == "KEGG" and "KEGG module" in (e.get("note") or "") for e in ev):
        return "KEGG module step, only possible (other)"
    if any(e.get("db") in ("Reactome", "Plant Reactome", "PlantCyc") for e in ev):
        return "Reactome or PlantCyc step, only possible"
    return "other"
