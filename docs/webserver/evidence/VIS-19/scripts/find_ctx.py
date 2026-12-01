"""Print JSON paths whose string value contains TEXT. usage: find_ctx.py FILE TEXT"""
import json, sys
def walk(x, p):
    if isinstance(x, dict):
        for k, v in x.items(): walk(v, p + "/" + str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x): walk(v, p + "/" + str(i))
    elif isinstance(x, str) and sys.argv[2].casefold() in x.casefold():
        print(p, "=", x[:150])
walk(json.load(open(sys.argv[1], encoding="utf-8")), "")
