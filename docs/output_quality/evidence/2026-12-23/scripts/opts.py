"""The options. Each returns {step id: {L,R,text,why}} for a (name, organism code), from the name and KEGG/UniProt only."""
import itertools
from mlib import *
from upo import UP, words, way, subjects, labels, acts, fits, WAYW
from rows import rows, missed
def mk(L, R, text, why): return {"L": main(L), "R": main(R), "text": text, "why": why}
def rstep(r, frm=None, to=None, why=""):
    a, b = RX[r]
    if frm and to and set(to) & set(a) and not set(frm) & set(a): a, b = b, a
    if frm and to: 
        d = mk(frm, to, f"{r} {RN[r]}", why); return d
    return mk(a, b, f"{r} {RN[r]}", why)
def eqsides(eq):
    a, _, b = eq.partition(" = ")
    strip = lambda t: re.sub(r"^(\d+|n|\(n[+-]\d+\)|\(\d+n?\))\s+", "", t.strip())
    g = lambda s: [strip(t) for t in s.split(" + ")]
    ids = lambda xs: set().union(*(cids(re.sub(r"\((?:in|out|side \d)\)$", "", x)) or {"?" + x} for x in xs))
    return ids(g(a)), ids(g(b))
def same(p, q):
    return bool((p["L"] & q["L"] and p["R"] & q["R"]) or (p["L"] & q["R"] and p["R"] & q["L"]))
# ---- O1 UniProt pathway label
def from_label(name, o, fit):
    out = {}
    for e in UP[o]:
        ls = [l for l in labels(e) if fit(name, l)]
        if not ls: continue
        g = (e.get("genes") or [{}])[0].get("geneName", {}).get("value", e["primaryAccession"])
        seen = set()
        for a in acts(e):
            if a["ec"] in seen: continue          # UniProt lists the general equation first, then single substrates
            seen.add(a["ec"]); L, R = eqsides(a["eq"])
            k = a["rhea"] or a["eq"]
            if k in out: out[k]["genes"].add(g); continue
            out[k] = {**mk(L, R, f"{a['rhea']} {a['eq']}", ls[0]), "genes": {g}, "ec": a["ec"]}
    return out
def plain(x): return words(re.sub(r"\b(alpha|beta|aldehydo)-|\((?:[^()]*route[^()]*|[^()]*unit[^()]*)\)", "", x))
def route(label):
    """(product, substrate, step, of) of 'X from Y: step n/m'."""
    m = re.match(r"(.*?) from (.*?): step (\d+)/(\d+)", label.split("; ")[-1])
    return (m[1], m[2], int(m[3]), int(m[4])) if m else None
def onroute(a, label):
    """The first step uses the route's start, the last one makes its end (UniProt writes both ways round)."""
    r = route(label)
    if not r: return None
    names = [plain(re.sub(r"^\d+ ", "", t)) for t in re.split(r" \+ | = ", a["eq"])]
    ok = True
    if r[2] == 1: ok = ok and any(all(w in n for w in plain(p)) for n in names for p in [re.split(r" and ", r[1])[0]] )
    if r[2] == r[3]: ok = ok and any(all(w in n for w in plain(p)) for n in names for p in [re.split(r" and ", r[0])[0]])
    return ok
def exact(a, label):
    r = route(label); t = re.split(r" \+ | = ", a["eq"])
    return sum(x in t for x in (re.sub(r" \(.*route.*\)", "", r[0]), r[1])) if r else 0
def from_label2(name, o, fit):
    """One reaction per enzyme and label: the activity that meets the route's ends, else UniProt's first (the general one)."""
    out = {}
    for e in UP[o]:
        g = (e.get("genes") or [{}])[0].get("geneName", {}).get("value", e["primaryAccession"])
        for l in labels(e):
            if not fit(name, l): continue
            A = list(acts(e)); good = sorted((a for a in A if onroute(a, l)), key=lambda a: -exact(a, l))[:1] or A[:1]
            for a in good:
                if not a["rhea"]: continue
                L, R = eqsides(a["eq"]); k = a["rhea"] or a["eq"]
                out.setdefault(k, {**mk(L, R, f"{a['rhea']} {a['eq']}", l), "genes": set(), "ec": a["ec"]})["genes"].add(g)
    return out
def o1v2(name, o): return from_label2(name, o, lambda n, l: fits(n, l) == "own")
def o1v2c(name, o): return from_label2(name, o, fits)
def o1(name, o): return from_label(name, o, fits)
def o1own(name, o): return from_label(name, o, lambda n, l: fits(n, l) == "own")
# ---- O2 KEGG module whose title is contained in the name
CH = (("very long", 22, 99), ("medium", 6, 12), ("short", 2, 6), ("long", 13, 21))
NCH = {"butanoyl":4,"butyryl":4,"crotonoyl":4,"acetoacetyl":4,"hex":6,"oct":8,"dec":10,"dodec":12,"lauroyl":12,"tetradec":14,"palmitoyl":16,"hexadec":16,"stearoyl":18,"octadec":18}
def clen(c):
    n = CN[c][0].lower()
    if "coa" not in n: return None
    for w in ("tetradec","hexadec","octadec","dodec","butanoyl","butyryl","crotonoyl","acetoacetyl","lauroyl","palmitoyl","stearoyl","dec","oct","hex"):
        if w in n: return NCH[w]
def mtitle(t):
    t = t.split("=>")[0]; return words(re.sub(WAYW.replace("|oxidation", ""), " ", t))
def cover(mid, o):
    """Whole, where a line with no gene is allowed when a gene-backed line makes the same product."""
    h = has(mid, o); return bool(h) and all(x[3] or any(y[3] and set(y[2]) & set(x[2]) for y in h) for x in h)
def mstep(mid, o):
    for rns, a, b, g in has(mid, o):
        if g and RX.get(rns[0]): yield next((r for r in rns if gene(r, o)), rns[0]), a, b
def o2(name, o, chain=True):
    out = {}; nw = words(name) ; low = name.lower()
    rng = next(((lo, hi) for w, lo, hi in CH if w + " chain" in low or w + "-chain" in low), None) if chain else None
    for m, t in MODS.items():
        w = mtitle(t)
        if not w or not w <= nw or len(w) < 2 or not cover(m, o): continue
        if way(name) and way(t) and way(name) != way(t): continue
        for r, a, b in mstep(m, o):
            if rng:
                ln = [x for c in a if (x := clen(c))]
                if ln and not rng[0] < max(ln) + 0.5 <= rng[1] + 0.5 and not (rng[0] == max(ln) and rng[0] == 2): continue
            out[r] = rstep(r, a, b, f"{m} {t}")
    return out
# ---- O3 neighbour modules: start where the route ends, or end where it starts
def route_ends(steps):
    L = set().union(*(s["L"] for s in steps)) if steps else set(); R = set().union(*(s["R"] for s in steps)) if steps else set()
    return L - R - CUR_C, R - L - CUR_C
HUBC = {"C00022","C00024","C00026","C00036","C00025","C00064","C00031","C00033","C00065","C00037","C00049","C00041","C00042","C00122","C00149"}
def o3(steps, o, sides="both", hubs=True):
    st, en = route_ends(steps); out = {}
    if not hubs: st, en = st - HUBC, en - HUBC
    for m in MOD:
        if not MOD[m][0] or not cover(m, o): continue
        s, e = ends(m)
        if (sides in ("both", "down") and s & en) or (sides in ("both", "up") and e & st):
            for r, a, b in mstep(m, o): out[r] = rstep(r, a, b, f"{m} {MODS[m]}")
    return out
# ---- O4 the amino acid's own tRNA ligase
AA = {"alanine","arginine","asparagine","aspartate","cysteine","glutamate","glutamine","glycine","histidine","isoleucine","leucine","lysine","methionine","phenylalanine","proline","serine","threonine","tryptophan","tyrosine","valine"}
def o4(name, o):
    out = {}
    if way(name) == "break": return out
    for sub in subjects(name):
        if len(sub) == 1 and sub <= AA:
            aa = "L-" + next(iter(sub)).capitalize() if sub != {"glycine"} else "Glycine"
            for r in map_rn["map00970"]:
                if re.search(rf"^(ATP \+ {aa} \+ tRNA|tRNA\(\w+\) \+ {aa} \+ ATP)", RN[r]) and gene(r, o): out[r] = rstep(r, why="map00970")
    return out
# ---- O5 closing reactions: every main compound of both sides is already on the route
def o5(steps, o, dead=False):
    have = set().union(*(s["L"] | s["R"] for s in steps)) if steps else set(); st, en = route_ends(steps); out = {}
    for r in set().union(*(byc[c] for c in have)) if have else ():
        a, b = main(RX[r][0]), main(RX[r][1])
        if a <= have and b <= have and not (a | b) & {c for c in a | b if c[0] == "?"} and gene(r, o) and rn_map[r]:
            if a <= CUR_C or b <= CUR_C: continue
            if dead and not ((a | b) & (st | en)): continue
            out[r] = rstep(r, why="closes")
    return out

import functools
o1v2c = functools.lru_cache(None)(o1v2c); o1v2 = functools.lru_cache(None)(o1v2); o2 = functools.lru_cache(None)(o2); o4 = functools.lru_cache(None)(o4)
cover = functools.lru_cache(None)(cover); ends = functools.lru_cache(None)(ends)

def link1(name, o, sides):
    """The labels one hop away: they make what a picked route starts from (up), or start from what it makes (down)."""
    got = {l for e in UP[o] for l in labels(e) if fits(name, l) and route(l)}
    norm_ = lambda x: re.sub(r" \(.*(route|step|unit).*\)", "", x).strip()
    st = {norm_(route(l)[1]) for l in got}; en = {norm_(route(l)[0]) for l in got}
    pr = lambda l: norm_(route(l)[0]); sb = lambda l: norm_(route(l)[1])
    st, en = st - en, en - st
    def ok(n, l):
        return bool(route(l)) and l not in got and (("up" in sides and pr(l) in st) or ("down" in sides and sb(l) in en))
    return from_label2(name, o, ok)
link1 = functools.lru_cache(None)(link1)
