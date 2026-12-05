"""regen9.py <tree src dir> <out dir>: the 6 served formats of the 9 pathways, the way the web server's child makes them
(read_run_meta of the replay run dir, export options from that run dir; offline=True here: no DB).
Writes <out>/<slug>.{sbml,pwml,kgml,sbgn,svg,html} and <out>/run_info.json. Extended from sm-s/vis30/regen.py with svg + html."""
import inspect
import json
import sys
from pathlib import Path

src_dir, out_root = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src_dir)
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision.payload import build_big_payload  # noqa: E402
from t2pw.vision.view import DEFAULT  # noqa: E402
from t2pw.clean_model.builder import read_run_meta  # noqa: E402

SL = ["menaquinone", "enterobactin", "lipid-a", "ceramide-sphingolipid", "chlorophyll", "coenzyme-a", "sour-taste",
      "furochromone", "ent-item6"]
FMTS = ("sbml", "pwml", "kgml", "sbgn", "svg", "html")
takes_run_dir = "run_dir" in inspect.signature(G.generate).parameters
out_root.mkdir(parents=True, exist_ok=True)
info = {"tree": src_dir, "generate_takes_run_dir": takes_run_dir, "pathways": {}}
for s in SL:
    d = Path("C:/t/vis-pw12-work/item6/d1203/ent-item6" if s == "ent-item6" else "C:/t/vis-pw12-work/show/d1203/" + s)
    base = json.load(open(d / "final_payload.json", encoding="utf-8"))
    big = build_big_payload(base)
    rep = json.load(open(d / "replay.json", encoding="utf-8"))
    rd = rep.get("run_dir")
    rd_ok = bool(rd) and Path(rd).is_dir()
    meta = read_run_meta(rd) if rd_ok else {k: str(v) for k, v in (rep.get("paper") or {}).items() if v}
    export = G.export_options_from_run(rd) if rd_ok else None
    has_report = rd_ok and (Path(rd) / "removed_entity_report.json").is_file()
    info["pathways"][s] = {"run_dir": rd, "run_dir_exists": rd_ok, "removed_entity_report": has_report, "meta_keys": sorted(meta)}
    for fmt in FMTS:
        kw = {"export": export, "meta": meta, "offline": True}
        if takes_run_dir and rd_ok and fmt == "sbml":
            kw["run_dir"] = rd
        try:
            b = G.generate(big, DEFAULT, fmt, **kw)
            (out_root / ("%s.%s" % (s, fmt))).write_bytes(b)
            print(s, fmt, len(b), flush=True)
        except Exception as e:  # noqa: BLE001
            info["pathways"][s]["error_" + fmt] = repr(e)[:300]
            print(s, fmt, "ERR", repr(e)[:300], flush=True)
(out_root / "run_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
