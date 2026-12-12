import json, glob, sys, collections
for lab in sys.argv[1:]:
    tot = collections.Counter(); per = {}
    for f in sorted(glob.glob("C:/t/vis-runs/out/oq/%s/*/checks.json" % lab)):
        c = json.load(open(f, encoding="utf-8")); n = f.replace("\\", "/").split("/")[-2]
        for x in c["findings"]:
            if x["severity"] in ("error", "warn", "warning"):
                tot[x["check"]] += 1; per.setdefault(x["check"], []).append(n)
    print(lab, dict(tot))
