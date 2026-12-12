import json, sys
b = json.load(open(sys.argv[1], encoding="utf-8")); t = json.load(open(sys.argv[2], encoding="utf-8"))
print("part1 rows scanned:", {s: len(v) for s, v in t["part1"].items()}, "total", sum(len(v) for v in t["part1"].values()))
print("part1 rows differing base vs tip:", [k for s in b["part1"] for k in b["part1"][s] if b["part1"][s][k] != t["part1"][s][k]])
rej = [(s, k) for s in t["part1"] for k, v in t["part1"][s].items() if v["rejected"]]
print("rows the gate rejects:", len(rej))
print("rows with prior rejected_mapped_ids:", [(s, k, v["rejected_mapped_ids"]) for s in t["part1"] for k, v in t["part1"][s].items() if v["had_prior_rejected"]])
print("rows with prior AND rejecting gate:", [(s, k) for s in t["part1"] for k, v in t["part1"][s].items() if v["had_prior_rejected"] and v["rejected"]])
print("rows holding a full_name note:", [(s, k) for s in t["part1"] for k, v in t["part1"][s].items() if v["had_full_name"]])
for k in t["part2"]:
    x, y = b["part2"][k], t["part2"][k]
    print(k, "| base keys", x["keys"], "decision", x["full_name_decision"], "| tip keys", y["keys"], "decision", y["full_name_decision"],
          "| ids same:", (x["mapped_ids"], x["pathbank_compound_id"], x["resolution_status"], x["rejected_mapped_ids"]) == (y["mapped_ids"], y["pathbank_compound_id"], y["resolution_status"], y["rejected_mapped_ids"]),
          "| rej:", y["rejected_mapped_ids"], "| src:", y["record_source"][:40])
