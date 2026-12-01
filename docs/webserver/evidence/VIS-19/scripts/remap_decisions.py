"""VIS-19: every compound the head remap judged by a full name (comp JSON of remap_replay.py), with the base remap's
PathBank id beside it, also for runs whose PWML export fails. usage: remap_decisions.py RUN_DIR OUT.tsv"""
import collections, glob, json, os, sys

R, OUTF = sys.argv[1], sys.argv[2]


def comp_files(lab):
    for p in glob.glob(f"{R}/{lab}/comp/*.json"):
        yield "corpus/" + os.path.basename(p).split(".")[0], p
    for p in glob.glob(f"{R}/{lab}/show/*/comp.json"):
        yield "show/" + os.path.basename(os.path.dirname(p)), p


base = {k: {c["name"]: c for c in json.load(open(p, encoding="utf-8"))} for k, p in comp_files("base")}
rows, tot = [], collections.Counter()
for k, p in sorted(comp_files("head")):
    for c in json.load(open(p, encoding="utf-8")):
        note = c.get("full_name")
        b = base.get(k, {}).get(c["name"], {})
        if not note and b.get("pathbank_compound_id") == c.get("pathbank_compound_id"):
            continue
        rows.append([k, c["name"], (note or {}).get("name", ""), (note or {}).get("decision", "NO_FULL_NAME"),
                     b.get("pathbank_compound_id"), c.get("pathbank_compound_id"), b.get("cands"), c.get("cands")])
        tot[rows[-1][3]] += 1
with open(OUTF, "w", encoding="utf-8") as f:
    f.write("file\tname\tfull_name\tdecision\tbase_pid\thead_pid\tbase_cands\thead_cands\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
for r in rows:
    print("\t".join(str(x) for x in r))
print(dict(tot))
