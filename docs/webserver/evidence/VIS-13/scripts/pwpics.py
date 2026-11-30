"""Per PathWhiz arm: every compound of OUR input PWML with the pwc_id PathWhiz gave it (its own export, matched by name):
'ours' (the pwc-id we wrote), 'dev' (a dev-DB number: MolDB draws production compound N), 'unused' (>= PW_C900000,
the offset experiment: no production compound has it). usage: pwpics.py OUT.json ARM_DIR..."""
import json, sys, collections
from pathlib import Path
from lxml import etree
def comps(p):
    root = etree.parse(str(p), etree.XMLParser(recover=True, huge_tree=True)).getroot()
    return [{"name": (c.findtext("name") or "").strip(), "id": c.findtext("id"), "pwc": (c.findtext("pwc-id") or "").strip(), "hmdb": (c.findtext("hmdb-id") or "").strip()}
            for c in root.iter("compound") if c.getparent() is not None and c.getparent().tag == "compounds"]
out = {}
for arm in sys.argv[2:]:
    arm = Path(arm)
    for line in (arm / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        f = Path(r["file"].replace("\\", "/")); name = f.stem.replace("v13_", "")
        exp = arm / "exports" / (r.get("staged", "") + ".pwml")
        ein = {c["name"].casefold(): c for c in comps(exp)} if exp.exists() else {}
        rows, cnt = [], collections.Counter()
        for c in comps(f):
            e = ein.get(c["name"].casefold())
            if e is None: k = "absent"
            elif c["pwc"] and e["pwc"] == c["pwc"]: k = "ours"
            elif e["pwc"] and int(e["pwc"][4:]) >= 900000: k = "unused"
            else: k = "dev"
            cnt[k] += 1
            rows.append({**c, "pathwhiz_pwc": e and e["pwc"], "class": k})
        out[arm.name + "/" + name] = {"success": r.get("success"), "error_count": r.get("error_count"), "counts": dict(cnt), "rows": rows}
        print(arm.name, name, r.get("success"), r.get("error_count"), dict(cnt))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
