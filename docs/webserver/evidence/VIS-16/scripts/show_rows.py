import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
for r in rows:
    tag = ("O" if r["owned"] else "-") + ("S" if r["shared"] else "-")
    ow = "; ".join(f'{o["id"]}:{o["name"][:28]}{"*" if o["curated"] else ""}' for o in r["owners"][:3])
    sh = "; ".join(f'{o["id"]}:{o["name"][:28]}{"*" if o["curated"] else ""}' for o in r["sharers"][:3])
    line = f'{r["id"]}|{r["short"]}|{r["name"][:45]}|{tag}|own[{r["n_owners"]}] {ow}|shr[{r["n_sharers"]}] {sh}'
    print(line.encode("ascii", "replace").decode())
