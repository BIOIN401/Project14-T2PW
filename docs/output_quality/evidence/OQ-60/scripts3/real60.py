"""real60.py <tree> <out_dir> <label=slug=payload.json=run_dir> ...
Real-data check of the OQ-60 marks: payload (kit final_payload.json) -> build_big_payload(run_dir=...) -> view -> _kept -> dm -> every style.
Counts the marks per style, runs selfcheck, writes the svgs. No LLM, no network."""
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
tree, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
out.mkdir(parents=True, exist_ok=True)

from t2pw.vision import diagram  # noqa: E402
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402

NS = "{http://www.w3.org/2000/svg}"
cls = lambda e: (e.get("class") or "").split()  # noqa: E731


def marks(svg):
    root = ET.fromstring(svg)
    v = next(g for g in root.iter(NS + "g") if "view-core" in cls(g))
    jn = [g for g in v.iter(NS + "g") if "jn" in cls(g) and g.get("data-k")]
    nodes = [g for g in v.iter(NS + "g") if "n" in cls(g) and g.get("data-ent")]
    edges = [p for p in v.iter(NS + "path") if p.get("data-p") and p.get("data-ek")]
    mnp = [" ".join(t.text or "" for t in g if t.tag == NS + "title") for g in v.iter(NS + "g") if "mnp" in cls(g)]
    prov = sorted({" ".join(g.itertext()).strip()[:40] + "@" + (g.get("data-prov") or "") for g in nodes if g.get("data-prov")})
    return {"steps": sum("reaction" in cls(g) for g in jn), "transports": sum("transport" in cls(g) for g in jn),
            "db_added_nodes": sum(n.get("data-add") is not None for n in nodes), "coef_lines": sum(e.get("data-coef") is not None for e in edges),
            "actor_marked_nodes": sum(n.get("data-prov") is not None for n in nodes), "actor_marked": prov,
            "inferred_transports": sum(g.get("data-prov") is not None and "transport" in cls(g) for g in jn),
            "not_completed": sum(g.get("data-nc") == "1" for g in jn), "reversible": sum(g.get("data-dir") == "<>" for g in jn),
            "alt_lines": sum(e.get("data-alt") == "1" for e in edges), "place_marked": sum(g.get("data-pb") is not None for g in jn),
            "mismatch_notes": sum(int(g.get("data-mism") or 0) for g in jn), "mnp_note": mnp,
            "in_data_badges": len(re.findall(r"in data", "".join(v.itertext())))}


res = {}
for arg in sys.argv[3:]:
    label, slug, payload, rd = arg.split("=", 3)
    fm = json.loads((Path(rd) / "final_mapped.json" if payload == "-" else Path(payload)).read_text(encoding="utf-8"))
    big = build_big_payload(fm, run_dir=rd)
    export = G.export_options_from_run(rd)
    kept = G._kept(view(big, DEFAULT), export)
    dm, rep = G._dm(kept, export)
    info = {"mnp_in_dm": [(x["name"], x["role"]) for x in dm.get("mentioned_not_placed") or []],
            "mnp_reasons": [(e.get("name"), str(e.get("reason"))[:160]) for e in kept.get("mentioned_not_placed") or []][:6],
            "enzyme_provenances": sorted({(a.get("entity") or a.get("protein") or "?", a.get("provenance")) for r in kept["processes"].get("reactions", []) for f in ("enzymes", "modifiers") for a in r.get(f) or [] if isinstance(a, dict) and a.get("provenance") not in (None, "extracted", "paper")}),
            "enzymes_not_drawn": rep.get("enzymes_not_drawn"), "enzymes_not_drawn": rep.get("enzymes_not_drawn"), "styles": {}}
    d = out / label / slug
    d.mkdir(parents=True, exist_ok=True)
    for st in (None, "bands", "cell", "spine"):
        svg = diagram.render_svg(dm, style=st)
        sc = diagram.selfcheck(dm, svg)
        name = st or "auto"
        (d / (name + ".svg")).write_text(svg, encoding="utf-8")
        info["styles"][name] = {"selfcheck_ok": sc["ok"], "failures": sc["failures"][:6], **marks(svg)}
    res.setdefault(label, {})[slug] = info
    print(label, slug, "auto selfcheck", info["styles"]["auto"]["selfcheck_ok"], flush=True)
(out / "real60.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
