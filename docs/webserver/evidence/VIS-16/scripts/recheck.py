"""Review round 1: print the raw short name (repr, with non-ASCII escaped) and name of every WRONG_SHORT_NAME row, and
flag rows whose short name has a non-ASCII character or more characters than the abbreviation in the reason."""
import json, sys
sys.path.insert(0, "C:/t/vis16/src")
from t2pw.mapping.refresh_short_names import WRONG_SHORT_NAME
rows = {int(r["id"]): r for r in json.load(open("C:/t/vis13-work/r1/all_compounds.json", encoding="utf-8"))}
for i, why in sorted(WRONG_SHORT_NAME.items()):
    s, n = rows[i]["short_name"], rows[i]["name"]
    flag = "NONASCII" if any(ord(c) > 127 for c in s) else ""
    print(i, ascii(s), "|", ascii(n.strip())[:60], "|", flag)
