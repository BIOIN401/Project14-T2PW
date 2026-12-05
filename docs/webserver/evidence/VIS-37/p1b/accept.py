"""accept.py <tree src> <outdir>: irinotecan / urea_cycle / biotin through generate(); SBML compartment checks; drawing places.
Writes <outdir>/<slug>.<fmt> and <outdir>/accept.json."""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

src, out = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, src)
out.mkdir(parents=True, exist_ok=True)
from t2pw.vision import generate as G  # noqa: E402
from t2pw.vision import diagram as D  # noqa: E402
from t2pw.vision.payload import big_from_run  # noqa: E402
from t2pw.vision.view import DEFAULT, view  # noqa: E402
from t2pw.clean_model.builder import read_run_meta  # noqa: E402
from t2pw.service.final_payload import effective_pathway_name  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402

RUNS = {
    "irinotecan": "C:/t/vis-runs/new1203-out/legs/irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "C:/t/vis-runs/new1203-out/legs/urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "biotin": "C:/t/vis-runs/new1203-out/legs/biotin/2026-12-04_1652/papers/PMC12642757/strict",
}
NS = {"s": "http://www.sbml.org/sbml/level3/version2/core"}
res = {}
for slug, rd in RUNS.items():
    r = res[slug] = {}
    big = big_from_run(rd)
    export, meta = G.export_options_from_run(rd), read_run_meta(rd)
    outs = {}
    for fmt in ("pwml", "sbml", "kgml", "sbgn", "svg", "html"):
        try:
            b = G.generate(big, DEFAULT, fmt, export=export, meta=meta, offline=True, run_dir=rd)
            outs[fmt] = b
            (out / ("%s.%s" % (slug, fmt))).write_bytes(b)
            r.setdefault("bytes", {})[fmt] = len(b)
        except Exception as e:  # noqa: BLE001
            r.setdefault("errors", {})[fmt] = repr(e)[:300]
    kept = G._kept(view(big, DEFAULT), export)
    dm, rep = from_payload(kept, effective_pathway_name(kept, "Generated Pathway"))
    r["location_merges"] = rep["location_merges"]
    # drawing: places and the transports' two sides
    ctn = {c["key"]: c["name"] for c in dm["cell_types"]}
    lcn = {c["key"]: c["name"] for c in dm["subcellular_locations"]}
    st = {s["key"]: (lcn.get(s["subcellular_location_key"]), ctn.get(s["cell_type_key"])) for s in dm["biological_states"]}
    r["states_place"] = {s["name"]: st[s["key"]] for s in dm["biological_states"]}
    r["cell_types_drawn"] = sorted({v[1] for v in st.values() if v[1]})
    r["transport_sides"] = [[t["name"], [(st.get(e["left_biological_state_key"]), st.get(e["right_biological_state_key"])) for e in t["transport_elements"]]]
                            for t in dm["processes"]["transports"]]
    r["self_loop_transports"] = [t["name"] for t in dm["processes"]["transports"]
                                 if any(e["left_biological_state_key"] == e["right_biological_state_key"] or
                                        st.get(e["left_biological_state_key"]) == st.get(e["right_biological_state_key"]) for e in t["transport_elements"])]
    r["styles"] = {}
    for name, sty in (("auto", None), ("bands", "bands"), ("cell", "cell"), ("spine", "spine")):
        try:
            style, svg, m, lay = D._draw(dm, sty)
            comps_used = {m.comps[k]["name"] + (" / " + m.comps[k]["group"] if m.comps[k]["group"] else "") for k in m.comps if m.comps[k]["nodes"]}
            r["styles"][name] = {"drawn": style, "W": round(lay["W"]), "H": round(lay["H"]), "selfcheck": D.selfcheck(dm, svg)["ok"],
                                 "places_with_nodes": sorted(comps_used), "same_place_badges": len(re.findall("same place on both sides", svg)),
                                 "same_as": len(re.findall(r"same as", svg))}
            (out / ("%s_%s.svg" % (slug, name))).write_text(svg, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            r["styles"][name] = {"error": repr(e)[:300]}
    if "svg" in outs:
        txt = outs["svg"].decode("utf-8")
        r["svg_has_PWML"] = "pwml" in txt.lower()
        r["svg_metadata_location_merges"] = "location_merges" in txt
    # SBML
    if "sbml" in outs:
        import libsbml
        text = outs["sbml"].decode("utf-8")
        d = libsbml.readSBMLFromString(text)
        read_err = sum(1 for i in range(d.getNumErrors()) if d.getError(i).getSeverity() >= 2)
        d.checkConsistency()
        cons = [d.getError(i) for i in range(d.getNumErrors())]
        r["sbml"] = {"read_errors": read_err, "errors": sum(1 for e in cons if e.getSeverity() >= 2),
                     "msgs": [e.getMessage()[:160] for e in cons if e.getSeverity() >= 2][:5]}
        root = ET.fromstring(text)
        comps = {c.get("id"): c.get("name") for c in root.iter("{%s}compartment" % NS["s"])}
        sp = {s.get("id"): comps.get(s.get("compartment")) for s in root.iter("{%s}species" % NS["s"])}
        r["sbml"]["compartments"] = sorted(comps.values())
        tr = []
        for rx in root.iter("{%s}reaction" % NS["s"]):
            if rx.get("id", "").startswith("t_"):
                a = [sp.get(x.get("species")) for x in rx.findall("s:listOfReactants/s:speciesReference", NS)]
                b = [sp.get(x.get("species")) for x in rx.findall("s:listOfProducts/s:speciesReference", NS)]
                tr.append([rx.get("name"), a, b, a == b])
        r["sbml"]["transports"] = tr
        r["sbml"]["transports_same_compartment"] = [t[0] for t in tr if t[3]]
        # a compartment holding species of two cell types: cell type is in the compartment name "x (ct)" or the name itself
        r["sbml"]["isPartOf"] = len(re.findall("bqbiol:isPartOf", text))
res_p = out / "accept.json"
res_p.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ("states_place",)} for k, v in res.items()}, indent=1, ensure_ascii=False, default=str)[:9000])
