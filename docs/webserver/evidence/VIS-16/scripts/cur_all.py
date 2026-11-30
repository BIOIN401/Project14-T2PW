"""Every curated PathBank row whose short name is not its own name/synonym (curated & not_synonym), split into
7-char truncation labels (short == first 7 alnum chars of the name) and the rest. usage: cur_all.py OUT.txt"""
import json, re, sys
k = lambda s: re.sub(r"[\W_]+", "", str(s or "").casefold())
rows = json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))
D = json.load(open("C:/t/vis16/data/pathbank_short_names.json", encoding="utf-8"))
NS, OWN, SHR, CUR = (set(D[n]) for n in ("not_synonym", "owned", "shared", "curated"))
by = {int(r["id"]): r for r in rows}
trunc, rest = [], []
for i in sorted(CUR & NS):
    r = by[i]
    s = str(r["short_name"]).strip()
    raw = re.sub(r"\s+", "", str(r["name"]))
    if len(s) >= 6 and (raw.casefold().startswith(s.casefold()) or k(r["name"]).startswith(k(s))):
        trunc.append(i)
    else:
        rest.append(i)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for i in rest:
        r = by[i]
        tag = ("O" if i in OWN else "-") + ("S" if i in SHR else "-")
        f.write(f'{i}|{r["short_name"]}|{r["name"][:60]}|{tag}\n')
print("curated&NS", len(CUR & NS), "truncation", len(trunc), "rest", len(rest))
