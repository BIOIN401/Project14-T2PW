import json
a = json.load(open("metrics/m_corp_c12base.json")); b = json.load(open("metrics/m_corp_c12r.json"))
for k in a:
    if a[k]["label_px_1100"] != b[k]["label_px_1100"]: print(k, a[k]["label_px_1100"], "->", b[k]["label_px_1100"], (a[k]["w"], a[k]["h"]), (b[k]["w"], b[k]["h"]))
