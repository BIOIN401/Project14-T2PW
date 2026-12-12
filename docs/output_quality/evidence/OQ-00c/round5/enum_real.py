"""Round 5, mechanical all-variants check on a REAL payload (idea of review 4's rv4_enum2.py, public score() output only, no instrumented copy).
args: <tree> <kit run label> <slug> [lo hi]. For every reaction of the kept payload that some reference step accepts (score() lists it under that step's matches),
every molecule of the reference (molecules + every record participant, grouped by name / aka / every ChEBI id) plus two invented ones is added on both sides;
a molecule that is no part of an accepting step's own reference (stated, implied, complete, complete_parts) and not on the payload step already must be reported
(a new wrongly_added entry, a new participants.wrong, or a new step_fit.wrong). Counted by what the step names: one enzyme (must be 0 silent), two or more, none."""
import copy
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, sys.argv[1] + "/src")  # python -I drops PYTHONPATH
from t2pw.vision import generate as G
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT, view

label, slug = sys.argv[2], sys.argv[3]
lo, hi = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 10 ** 6)
runs = dict(ln.split("\t")[:2] for ln in Path("C:/t/vis-runs/oqkit/runs-study.tsv").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#"))
fm = json.loads(Path("C:/t/vis-runs/out/oq/%s/%s/final_payload.json" % (label, slug)).read_text(encoding="utf-8"))
k0 = G._kept(view(build_big_payload(fm), DEFAULT), G.export_options_from_run(runs[slug]))
ref = json.loads(Path(sys.argv[1] + "/docs/output_quality/reference/%s.json" % slug).read_text(encoding="utf-8"))

groups = []  # [{"keys": set of name keys and chebi ids, "name": str, "chebi": first chebi}]


def keys(name, aka, chebi):
    return {OC._k(x) for x in [name] + list(aka) if x} | {OC._chebi(c) for c in chebi if OC._chebi(c)} - {""}


def gid(name, aka=(), chebi=()):
    ks = keys(name, aka, chebi)
    for i, g in enumerate(groups):
        if g["keys"] & ks:
            g["keys"] |= ks
            return i
    groups.append({"keys": ks, "name": name, "chebi": (list(chebi) or [""])[0]})
    return len(groups) - 1


for m in ref["molecules"]:
    gid(m["name"], OC._as_list(m.get("aka")), OC._as_list(m.get("chebi")))


def rec_entries(s):
    return [e for r in [s.get("complete") or {}] + list(s.get("complete_parts") or []) for e in (r.get("in") or []) + (r.get("out") or [])]


for s in ref["steps"]:
    for e in rec_entries(s):
        gid(e["name"], (), OC._as_list(e.get("chebi")))
gid("inventane")
gid("glucose", (), ["CHEBI:4167"])


def own_of(s):
    out = set()
    for d in (s.get("stated") or {}, s.get("implied") or {}):
        for f in ("in", "out", "cofactors", "cargo", "molecules"):
            out |= {gid(n) for n in OC._as_list(d.get(f))}
    return out | {gid(e["name"], (), OC._as_list(e.get("chebi"))) for e in rec_entries(s)}


by_id = {s.get("id"): s for s in ref["steps"]}
own_by = {sid: own_of(s) for sid, s in by_id.items()}


def key(s):
    return (frozenset((w["reference_step"], w["payload_step"].split()[0], w["participant"]) for w in s["completion"]["wrongly_added"]),
            frozenset(s["stated"]["participants"]["wrong"]), frozenset((s["stated"].get("step_fit") or {}).get("wrong", [])))


s0 = OC.score(k0, ref)
b0 = key(s0)
acc = {}  # payload reaction idx -> accepting reference step ids
for st in s0["completion"]["steps"]:
    for m in st.get("matches") or []:
        acc.setdefault(int(m["payload_step"].split()[0][1:]), []).append(st["id"])
rows = {OC._k(r.get("name")): r for r in k0["entities"].get("compounds", [])}
cnt, silent = Counter(), []
for i, rx in enumerate(k0["processes"]["reactions"]):
    if not (lo <= i < hi):
        continue
    if i not in acc:
        cnt["steps no reference step accepts"] += 1
        continue
    nenz = len(rx.get("enzymes") or [])
    cls = "one enzyme" if nenz == 1 else "no enzyme" if nenz == 0 else "%d enzymes" % nenz
    own = set().union(*[own_by[s] for s in acc[i]])
    present = set()
    for f in ("inputs", "outputs"):
        for x in OC._participants(rx.get(f)):
            row = rows.get(OC._k(x)) or {}
            present.add(gid(x, (), sorted(OC._row_chebi(row)) if row else ()))
    for g, grp in enumerate(groups):
        if g in own or g in present:
            cnt["own or present"] += 1
            continue
        for side in ("inputs", "outputs"):
            f = copy.deepcopy(k0)
            pn = next((x["name"] for x in f["entities"].get("compounds", []) if grp["chebi"] and OC._row_chebi(x) & {OC._chebi(grp["chebi"])}), None)
            if pn is None:
                pn = grp["name"]
                f["entities"].setdefault("compounds", []).append({"name": pn, "mapped_ids": {"chebi": grp["chebi"]}} if grp["chebi"] else {"name": pn})
            f["processes"]["reactions"][i][side] = list(f["processes"]["reactions"][i].get(side) or []) + [pn]
            k1 = key(OC.score(f, ref))
            rep = any(a - b for a, b in zip(k1, b0))
            cnt["%s: reported" % cls if rep else "%s: SILENT" % cls] += 1
            if not rep:
                silent.append("  #%d %s %-8s + %-30s enzymes=%d accepted by %s" % (i, rx.get("name"), side, grp["name"], nenz, acc[i]))
print("#### %s (reactions %d..%d)" % (slug, lo, hi))
print(json.dumps(dict(sorted(cnt.items())), indent=1))
print("\n".join(silent))
