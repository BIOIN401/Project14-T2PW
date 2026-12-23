import json, collections, glob
from opts import *
SEP = " + "
BASE = json.load(open(S / "base.json")); B32 = {}
for p in glob.glob(str(S / "base32_*.json")): B32.update(json.load(open(p)))
def bsteps(b, status):
    return [{"L": main([k for _, k in s["in"] if k]) if any(k for _, k in s["in"]) else set(), "R": main([k for _, k in s["out"] if k]) if any(k for _, k in s["out"]) else set(), "text": " ".join(s["rn"])} for s in b["steps"] if s["status"] == status]
TG = json.load(open(S / "targets.json")); byrow = collections.defaultdict(list)
for t in TG: byrow[t["row"]].append(t)
OTH = collections.defaultdict(list)
for m in missed():
    if m["cause"] != "MAP":
        try: _, A, B = hits(m["gold_step"])
        except ValueError: continue
        OTH[m["row"]].append({**m, "A": sorted(A), "B": sorted(B)})
def th(s, t): 
    A, B = set(t["A"]), set(t["B"]); return bool((s["L"] & A and s["R"] & B) or (s["L"] & B and s["R"] & A))
def ev48(n, steps):
    """(MAP targets hit, other missed gold hit, steps already drawn solid, the rest)"""
    solid = bsteps(BASE[n], "filled"); hit, oh, dup, rest = set(), set(), [], []
    for k, s in steps.items():
        a = [t["step_index"] for t in byrow[n] if th(s, t)]; b = [t["step_index"] for t in OTH[n] if th(s, t)]
        hit |= set(a); oh |= set(b)
        if not a and not b: (dup if any(same(s, x) for x in solid) else rest).append((k, s))
    u = []
    for k, s in rest:                              # copies of one step under several ids count once
        if not any(same(s, x) for _, x in u): u.append((k, s))
    return hit, oh, dup, u
G32 = {k: json.load(open(S / f"wt/slim/tests/gold/{b['pw']}.json")) for k, b in B32.items()}
def gset(k):
    out = []
    for g in G32[k]["steps"]:
        A = {x for x in g.get("input_chebi", []) if re.fullmatch(r"[CG]\d{5}", x)} ; B = {x for x in g.get("output_chebi", []) if re.fullmatch(r"[CG]\d{5}", x)}
        nA = [n for n in g["inputs"] if n.lower() not in SC.CURRENCY] or g["inputs"]; nB = [n for n in g["outputs"] if n.lower() not in SC.CURRENCY] or g["outputs"]
        for n in nA: A |= cids(n)
        for n in nB: B |= cids(n)
        out.append({"A": main(A) if A else set(), "B": main(B) if B else set(), "text": SEP.join(g["inputs"]) + " => " + SEP.join(g["outputs"])})
    return out
def ev32(k, steps):
    """(gold found by the frame alone, newly found with the option, new steps that match no gold and are not drawn)"""
    solid = bsteps(B32[k], "filled"); g = gset(k)
    fb = {i for i, t in enumerate(g) if any(th(s, t) for s in solid)}
    fo = {i for i, t in enumerate(g) if any(th(s, t) for s in steps.values())}
    ex = []
    for kk, s in steps.items():
        if any(th(s, t) for t in g) or any(same(s, x) for x in solid) or any(same(s, x) for _, x in ex): continue
        ex.append((kk, s))
    return fb, fo - fb, ex, len(g)
def run48(fn, show=False, only=None):
    tot = [0, 0, 0]; R = rows(); det = {}
    for n, (name, org) in R.items():
        if only and n not in only: continue
        st = fn(n, name, CODE[org], BASE[n]); h, oh, dup, rest = ev48(n, st); det[n] = (h, oh, rest)
        tot[0] += len(h); tot[1] += len(oh); tot[2] += len(rest)
        if show and st:
            print(f"## {n} {name} | {org}: MAP {len(h)}/{len(byrow[n])}, other missed {len(oh)}, already solid {len(dup)}, rest {len(rest)}")
            for k, s in rest: print("     ?", s["text"][:150], "|", s["why"][:90])
    return tot, det
def run32(fn, show=False):
    tot = [0, 0, 0, 0]
    for k, b in B32.items():
        st = fn(k, b["name"], CODE[b["org"]], b); fb, new, ex, n = ev32(k, st)
        tot[0] += len(fb); tot[1] += len(new); tot[2] += len(ex); tot[3] += n
        if show and st:
            print(f"## {k} {b['name']}: frame {len(fb)}/{n}, new found {len(new)}, extra {len(ex)}")
            for kk, s in ex: print("     x", s["text"][:150], "|", s["why"][:80])
    return tot
