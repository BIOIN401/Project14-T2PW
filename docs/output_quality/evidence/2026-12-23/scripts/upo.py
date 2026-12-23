"""Option A: UniProt's curated pathway label. Reviewed enzymes of the organism whose label is named like the run."""
import json, re
from kg import *
UP = {o: json.load(open(S / f"up/{o}.json"))["results"] for o in ("hsa", "eco", "sce", "ath")}
def words(s):
    s = s.casefold()
    for g, w in GR.items(): s = s.replace(g, w)
    s = re.sub(r"ic acids?\b", "ate", s); s = re.sub(r"\((?:\+|r|s|z|e|\d[a-z]?)\)", "", s)
    s = re.sub(r"(?<![a-z0-9])(?:l|d|dl)-", "", s)
    w = re.findall(r"[a-z0-9]+", s)
    return {x[:-1] if len(x) > 4 and x.endswith("s") and not x.endswith(("ss", "is", "us")) else x for x in w} - {"and", "of", "the", "via", "into", "in", "from", "to"}
WAYW = r"(?i)\b(biosynthesis|synthesis|pathway|metabolism|degradation|catabolism|cycle|recycling|salvage|assembly|building blocks|oxidation)\b"
def way(s): return "make" if re.search(r"(?i)synthesis|anabolism", s) else "break" if re.search(r"(?i)degradation|catabolism|recycling|oxidation", s) else ""
def subjects(name):
    n = re.sub(r"\([^)]*\)\s*$", "", name); n = re.sub(r"\s+(I{1,3}|IV|V)$", "", n)
    n = re.sub(WAYW, " ", n)
    parts = re.split(r",\s+(?:and\s+)?|\s+and\s+", n)
    return [w for p in parts if (w := words(p))]
def labels(e):
    for c in e.get("comments", []):
        if c["commentType"] == "PATHWAY":
            for t in c["texts"]:
                v = t["value"].strip().rstrip(".")
                if "[regulation]" not in v: yield v
def acts(e):
    for c in e.get("comments", []):
        if c["commentType"] == "CATALYTIC ACTIVITY":
            r = c["reaction"]; rh = [x["id"] for x in r.get("reactionCrossReferences", []) if x["database"] == "Rhea" and x["id"].startswith("RHEA:")]
            d = {p["directionType"] for p in c.get("physiologicalReactions", [])}
            yield {"eq": r["name"], "rhea": rh[0] if rh else "", "ec": r.get("ecNumber", ""), "dir": sorted(d)}
def fits(name, label):
    """The label's own name (its second level, or the first when it is '<subject> metabolism') holds every word of a subject, and does not run the other way."""
    lv = [re.sub(r" into .*$", "", x) for x in label.split("; ")]; w = way(name)
    for sub in subjects(name):
        if len(lv) > 1 and sub <= words(re.sub(r"( from .*|: step.*)$", "", lv[1])) and w in ("", way(lv[1]) or w): return "own"
        if sub <= words(re.sub(WAYW, " ", lv[0])) and len(words(re.sub(WAYW, " ", lv[0]))) == len(sub) and w in ("", way(lv[1]) if len(lv) > 1 else w): return "class"
    return ""
def pick(name, o, fit=fits):
    out = {}
    for e in UP[o]:
        ls = [l for l in labels(e) if fit(name, l)]
        if ls:
            g = (e.get("genes") or [{}])[0].get("geneName", {}).get("value", e["primaryAccession"])
            for a in acts(e):
                x = out.setdefault(a["rhea"] or a["eq"], {**a, "genes": [], "labels": set()}); x["genes"].append(g); x["labels"] |= set(ls)
    return out
