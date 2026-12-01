"""VIS-19 offline probe of VIS-13's saved PathBank SELECT: rows whose name / short name / synonym normalises to each query.
usage: probe_rows.py OUT QUERY..."""
import json, re, sys

OUT, Q = sys.argv[1], sys.argv[2:]


def norm(v):  # map_ids._normalize_name
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", str(v or "").strip().casefold()))


want = {norm(q): q for q in Q}
hits = {q: [] for q in Q}
for row in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8")):
    keys = {"name": [norm(row.get("name"))], "short": [norm(row.get("short_name"))],
            "syn": [norm(p) for p in re.split(r"[;|]", str(row.get("synonyms") or ""))[:80]]}
    for kind, ks in keys.items():
        for k in ks:
            if k in want:
                hits[want[k]].append((kind, int(row["id"]), row.get("name"), row.get("short_name"),
                                      bool(row.get("hmdb_id") or row.get("kegg_id") or row.get("chebi_id"))))
with open(OUT, "w", encoding="utf-8") as f:
    for q in Q:
        f.write(f"== {q}\n")
        for h in sorted(set(hits[q])):
            f.write(f"  {h}\n")
