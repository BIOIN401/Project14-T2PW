"""Review 3 probe 2: named additions on the real oq00c-d payloads, scored by integration (15316a65, flattened reference), ca5b795c, head and the scratch variant v3."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
sys.path.insert(0, "C:/t/oq/OQ-00c/tests")
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

S = "C:/t/vis-runs/scratch/oq/review3-OQ-00c/"  # (reviewer scratch: oc_<sha>.py are the code at that commit; oc_v3.py is overwritten by the worktree file)
src = Path(S + "oc_e0b6af91.py").read_text(encoding="utf-8")
# v3: the enzyme route excuses molecule m only when the payload step shares ANOTHER molecule (not m itself) with the sibling
old_add = "                answers[(p[\"kind\"], p[\"idx\"])].add(sid)\n"
assert src.count(old_add) == 1
v3 = src.replace(old_add, "                by_enzyme[(p[\"kind\"], p[\"idx\"])].add(sid)\n")
anchor = "    answers: Dict[Tuple[str, Any], set] = defaultdict(set)\n"
assert v3.count(anchor) == 1
v3 = v3.replace(anchor, anchor + "    by_enzyme: Dict[Tuple[str, Any], set] = defaultdict(set)\n")
old_fn = "        return set().union(*[v for o in others for v in ix_of[o].values() if isinstance(v, set)]) if others else set()\n"
assert v3.count(old_fn) == 1
v3 = v3.replace(old_fn, """        out_ = set().union(*[v for o in others for v in ix_of[o].values() if isinstance(v, set)]) if others else set()
        for o in by_enzyme[(p["kind"], p["idx"])] - others - {sid}:
            io = ix_of[o]
            ev = (p["left"] | p["right"]) & (io["in"] | io["out"] | io["iin"] | io["iout"])
            out_ |= {m for v in io.values() if isinstance(v, set) for m in v if ev - {m}}
        return out_
""")
Path(S + "oc_v3.py").write_text(Path("C:/t/oq/OQ-00c/src/t2pw/vision/checks/output_checks.py").read_text(encoding="utf-8"), encoding="utf-8")  # "v3" = the worktree code


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


CODES = {"integ": load("oc_i", S + "oc_15316a65.py"), "ca5b": load("oc_c", S + "oc_ca5b795c.py"), "head": load("oc_h", S + "oc_e0b6af91.py"), "v3": load("oc_v3", S + "oc_v3.py")}
runs = dict(line.split("\t")[:2] for line in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#"))


def flat(ref):
    r_ = copy.deepcopy(ref)
    for g in r_.get("regulation") or []:
        if isinstance(g.get("target_step"), list):
            g["target_step"] = g["target_step"][0] if g["target_step"] else None
    for st_ in r_.get("steps") or []:
        p_ = (st_.get("stated") or {}).get("place")
        if isinstance(p_, list):
            st_["stated"]["place"] = "; ".join(p_)
    return r_


P, R = {}, {}
for slug in ("biotin", "irinotecan", "artemisinin", "urea_cycle"):
    fm = json.loads(Path("C:/t/vis-runs/out/oq/oq00c-d/%s/final_payload.json" % slug).read_text(encoding="utf-8"))
    R[slug] = json.loads(Path("C:/t/oq/OQ-00c/docs/output_quality/reference/%s.json" % slug).read_text(encoding="utf-8"))
    P[slug] = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(runs[slug]))
    a, b = CODES["head"].score(P[slug], R[slug]), CODES["v3"].score(P[slug], R[slug])
    print(slug, "as run: v3 == head whole score:", json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str), a["totals"])


def wa(s):
    return [(w["reference_step"], w["payload_step"].split()[0], w["participant"]) for w in s["completion"]["wrongly_added"]]


def show(tag, slug, f, steps=()):
    print("\n== %s: %s" % (slug, tag))
    for n, m in CODES.items():
        s = m.score(f, flat(R[slug]) if n == "integ" else R[slug])
        t = s["stated"]
        print("   %-5s wrongly_added=%s | participants.wrong=%s | step_fit=%s" % (n, wa(s), t["participants"]["wrong"], t.get("step_fit", {}).get("wrong")))
        for x in s["completion"]["steps"]:
            if x["id"] in steps:
                print("         %s %s %s rejected=%s" % (x["id"], x["status"], [(q["payload_step"].split()[0], q["status"], q["added_wrong"]) for q in x["matches"]],
                                                       [(q["payload_step"].split()[0], q["reason"][:150]) for q in x.get("rejected", [])]))


def add(slug, i, name, side="outputs"):
    f = copy.deepcopy(P[slug])
    r = f["processes"]["reactions"][i]
    r[side] = list(r.get(side) or []) + [name]
    return f


def cname(slug, sub):
    """the payload's own compound name: exact first, then the shortest that contains it"""
    ns = [c["name"] for c in P[slug]["entities"]["compounds"]]
    return next((n for n in ns if n.casefold() == sub.casefold()), None) or sorted([n for n in ns if sub.casefold() in n.casefold()], key=len)[0]


print("\nart compounds:", [c["name"] for c in P["artemisinin"]["entities"]["compounds"]])
print("art enzymes:", [(i, r.get("enzymes")) for i, r in enumerate(P["artemisinin"]["processes"]["reactions"])])
print("art proteins:", [(c["name"], c.get("raw_name"), c.get("gene_name")) for c in P["artemisinin"]["entities"].get("proteins", [])])
print("art complexes:", [(c["name"], c.get("components")) for c in P["artemisinin"]["entities"].get("protein_complexes", [])])
print("urea compounds:", [c["name"] for c in P["urea_cycle"]["entities"]["compounds"]])
show("as run", "artemisinin", P["artemisinin"], ("T4", "T5", "T6", "T7", "T8", "T9"))
A = "artemisinin"
for i, n, side, w in ((4, "dihydroartemisinic aldehyde", "outputs", ("T7", "T8", "T9")), (4, "dihydroartemisinic acid", "outputs", ("T7", "T9")),
                      (4, "farnesyl", "outputs", ("T4", "T7")), (7, "farnesyl", "outputs", ("T4", "T6")), (3, "farnesyl", "outputs", ("T4", "T5")),
                      (6, "artemisinic aldehyde", "outputs", ("T7", "T9")), (4, "amorpha", "outputs", ("T5", "T7")),
                      (3, "artemisinic acid", "outputs", ("T5",)), (2, "artemisinin", "outputs", ("T4",))):
    nm = cname(A, n)
    show("#%d + %r %s" % (i, nm, side), A, add(A, i, nm, side), w)
U = "urea_cycle"
show("as run", U, P[U], ("A1", "A2", "U6"))
for i, n in ((16, "putrescine"), (21, "spermine"), (24, "putrescine"), (4, "putrescine"), (2, "putrescine"), (1, "glutamine"), (1, "glutamate"), (18, "spermine"), (9, "putrescine"),
             (12, "ammonia"), (5, "putrescine"), (17, "citrulline")):
    nm = cname(U, n)
    show("#%d + %r" % (i, nm), U, add(U, i, nm))
# an enzyme-less ODC1 step (the enzyme was lost) that also makes citrulline
f = add(U, 17, cname(U, "citrulline"))
f["processes"]["reactions"][17].pop("enzymes", None)
for k in list(f["processes"]["reactions"][17]):
    if k in ("modifiers", "catalysts"):
        f["processes"]["reactions"][17].pop(k)
show("#17 without enzyme + citrulline (residual)", U, f, ("A3", "U3"))
# the transports: another cargo on a citrulline transport
for extra in ("ornithine", "urea", "putrescine"):
    g = copy.deepcopy(P[U])
    t = g["processes"]["transports"][0]
    print("\ntransport row keys:", {k: t[k] for k in t if k in ("name", "cargo", "cargo_complex", "elements_with_states", "from_biological_state", "to_biological_state", "inputs", "outputs")})
    if isinstance(t.get("elements_with_states"), list) and t["elements_with_states"]:
        e = copy.deepcopy(t["elements_with_states"][0])
        e["element"] = cname(U, extra) if "element" in e else e.get("element")
        t["elements_with_states"].append(e)
    elif isinstance(t.get("cargo"), list):
        t["cargo"].append(cname(U, extra))
    show("transport #0 + %s" % extra, U, g, ("U4",))
# the comma fragment: CYP71AV1 put on the ADS step in place of ADS
f = copy.deepcopy(P[A])
f["processes"]["reactions"][2]["enzymes"] = copy.deepcopy(f["processes"]["reactions"][3]["enzymes"])
show("#2 (FPP to AD) catalysed by CYP71AV1 instead of ADS", A, f, ("T4",))
for n, m in CODES.items():
    s = m.score(f, flat(R[A]) if n == "integ" else R[A])
    print("   %-5s enzymes found %s missing %s wrong %s" % (n, s["stated"]["enzymes"]["found"], s["stated"]["enzymes"]["missing"], s["stated"]["enzymes"]["wrong"]))
H = CODES["head"]
print("   variants of 'Amorpha-4,11-diene synthase':", H._name_variants("Amorpha-4,11-diene synthase"))
for c in P[A]["entities"].get("proteins", []) + P[A]["entities"].get("protein_complexes", []):
    if H._name_variants(c["name"]) & H._name_variants("Amorpha-4,11-diene synthase"):
        print("   shares a key:", c["name"], H._name_variants(c["name"]) & H._name_variants("Amorpha-4,11-diene synthase"))

import test_oq_00c_output_checks as T  # noqa: E402
import test_oq_00a_output_checks as T0  # noqa: E402
for n in ("ca5b", "head", "v3"):
    for mod in (T, T0):
        mod.OC = CODES[n]
        bad, ok = [], 0
        for name in sorted(x for x in dir(mod) if x.startswith("test_")):
            try:
                getattr(mod, name)()
                ok += 1
            except TypeError as e:
                bad.append((name, "NEEDS FIXTURE" if "positional" in str(e) else repr(e)[:90]))
            except Exception as e:  # noqa: BLE001
                bad.append((name, repr(e)[:90]))
        print(n, mod.__name__, "ok", ok, "bad", bad)
