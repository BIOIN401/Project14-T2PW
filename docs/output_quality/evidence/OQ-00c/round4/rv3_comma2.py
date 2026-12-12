"""Review 3 probe 6: the comma scenario with every enzyme field of the reaction swapped (probe 5 changed only `enzymes`, which the model did not read alone)."""
import copy, json, sys
exec(open("C:/t/vis-runs/scratch/oq/review3-OQ-00c/rv3_comma.py", encoding="utf-8").read().split('def show(')[0])
KEYS = [k for k in p["processes"]["reactions"][2] if isinstance(p["processes"]["reactions"][2][k], list) and "ADS" in json.dumps(p["processes"]["reactions"][2][k])]
print("\nenzyme fields of #2:", KEYS, {k: json.dumps(p["processes"]["reactions"][2][k])[:200] for k in KEYS})
def swap(j, strip=False):
    q = copy.deepcopy(p); rx = q["processes"]["reactions"]
    for k in KEYS:
        rx[2][k] = copy.deepcopy(rx[j].get(k) or [])
    return q
for t, q in (("as run", p), ("#2 by CYP71AV1 (ADS on no step)", swap(3)), ("control: #2 by DBR2", swap(5))):
    for n, m in (("integ", I), ("head", H)):
        ref = copy.deepcopy(r)
        if n == "integ":
            for s_ in ref["steps"]:
                if isinstance(s_["stated"].get("place"), list): s_["stated"]["place"] = "; ".join(s_["stated"]["place"])
        s = m.score(q, ref)
        print("==", t, n, "enzymes", {k: s["stated"]["enzymes"][k] for k in ("found", "missing", "wrong")}, "step_fit", s["stated"].get("step_fit", {}).get("wrong"))
        print("    ", [(x["id"], x["status"], x["matches"], x.get("rejected")) for x in s["completion"]["steps"] if x["id"] == "T4"])
print("\nreference names / aka split at a locant comma:")
for slug, ref in R.items():
    for x in ref.get("proteins", []):
        for a in [x["name"]] + H._as_list(x.get("aka")):
            if __import__("re").search(r"\d,\d", a): print("  ", slug, x["name"], a, sorted(H._name_variants(a)))
