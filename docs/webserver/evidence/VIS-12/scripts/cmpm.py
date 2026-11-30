import json, statistics as st
for lab in ("m_corp_c12base", "m_corp_c12head"):
    d = json.load(open(f"metrics/{lab}.json"))
    v = list(d.values())
    print(lab, len(v), "cross", sum(x["edge_cross"] for x in v), "thru", sum(x["through_node"] for x in v), "med canvas", st.median(x["w"]*x["h"] for x in v), "med edge", st.median(x["edge_total"] for x in v), "sum edge", sum(x["edge_total"] for x in v))
a = json.load(open("metrics/m_corp_c12base.json")); b = json.load(open("metrics/m_corp_c12head.json"))
for k in a:
    x, y = a[k], b[k]
    if (x["w"], x["h"], x["edge_total"], x["edge_cross"], x["through_node"]) != (y["w"], y["h"], y["edge_total"], y["edge_cross"], y["through_node"]):
        print(k, (x["w"], x["h"], x["edge_total"], x["edge_cross"], x["through_node"]), "->", (y["w"], y["h"], y["edge_total"], y["edge_cross"], y["through_node"]))
