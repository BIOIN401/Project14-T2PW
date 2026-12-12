import json, sys
sys.stdout.reconfigure(encoding="utf-8")
d = json.load(open(sys.argv[1], encoding="utf-8"))
for v in d:
    if "status" in v:
        print(f"{v['status']:9} {v['mutant']:36} {v['summary']:22} first-failed: {(v['failed'][0].split('::')[-1] if v['failed'] else '-')[:90]}")
    elif "error" in v:
        print("ERROR    ", v["mutant"], v["error"])
