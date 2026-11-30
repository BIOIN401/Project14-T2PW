import json
def load(a): return {r["file"].split("\\")[-1]: r for r in map(json.loads, open(f"pw/{a}/results.jsonl", encoding="utf-8"))}
b, h = load("base"), load("head")
for f in b:
    print(f, "success", b[f]["success"], h[f]["success"], "errors_equal", b[f]["errors"] == h[f]["errors"], "nerr", sum(len(v) for v in b[f]["errors"].values()), "created_equal", b[f]["created"] == h[f]["created"])
