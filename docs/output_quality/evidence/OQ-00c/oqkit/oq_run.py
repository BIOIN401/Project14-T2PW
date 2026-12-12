"""oq_run.py <tree> <label> <runs-file>: the Output Quality check kit, one pathway after another (runs inside the queued job).

For each ``slug<TAB>run_dir`` line: load the run's final_mapped.json; apply the output stages when the tree has
``t2pw.service.final_payload_stages`` (task OQ-02); build the drawing in every style plus auto and the SBML the way the server does
(``t2pw.vision.generate``); run the checks (``t2pw.vision.checks.output_checks``) and the score against
``<tree>/docs/output_quality/reference/<slug>.json`` when that file exists.

Writes C:/t/vis-runs/out/oq/<label>/<slug>/: final_payload.json, <style>.svg (auto bands cell spine), served.sbml, checks.json, score.json,
stages.json, shoot_jobs.json (read by oq_shoot.py). One pathway failing never stops the others (error.txt in its folder).
Nothing in checks.json or score.json depends on the time, the machine or the order of a set: two runs of one tree give the same bytes.
"""
import html
import json
import os
import re
import sys
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

tree, label, runs_file = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, tree + "/src")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
ANCHORING = os.environ.get("OQ_RHEA_ANCHORING", "1").strip() != "0"  # OQ_RHEA_ANCHORING=0: the kit as before OQ-00c (the A/B)
os.environ["T2PW_RHEA_ANCHORING"] = "1" if ANCHORING else "0"  # the stage is OFF in code (OQ-40); the kit switches it on, the server environment is not touched
RHEA_CACHE = "C:/t/vis-runs/oqkit/rhea_cache"  # the kit's own copy of the OQ-40 warm cache: read only, no fetcher, so nothing is ever written to it
RHEA_TODAY = "2026-12-01"  # a constant: the stage's answers must not depend on the date of the run
ROOT = Path("C:/t/vis-runs/out/oq") / label
STYLES = ("bands", "cell", "spine")  # plus auto: the server's own pick


def dump(path: Path, obj) -> None:
    """Deterministic JSON, LF line ends on every platform."""
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=True) + "\n").encode("utf-8"))


def read_runs(path: str):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            slug, run_dir = line.split("\t")[:2]
            out.append((slug.strip(), run_dir.strip()))
    return out


def reference_source(folder, slug) -> dict:
    """Which reference scored this run: the file, its sha256 and, when the folder is in a git checkout, that checkout's HEAD (two runs against different versions must not compare as alike)."""
    import hashlib
    import subprocess
    f = Path(folder) / "docs" / "output_quality" / "reference" / ("%s.json" % slug)
    try:
        g = subprocess.run(["git", "-C", str(f.parent), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        sha = g.stdout.strip() if g.returncode == 0 else None
    except Exception:
        sha = None
    # git turns LF into CRLF on a Windows checkout (autocrlf): hash the LF form, so the number equals the committed file's and never depends on the checkout
    return {"folder": str(folder).replace("\\", "/"), "sha256": hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "sha256_of": "the file with LF line ends", "git_head": sha}


def cache_files(folder: str) -> int:
    return sum(len(fs) for _d, _ds, fs in os.walk(folder))


def anchoring_block(report, before: int) -> dict:
    """What the Rhea anchoring stage did on this pathway, for stages.json, HEAD.txt and summary.md."""
    r = report if isinstance(report, dict) else {}
    net = r.get("net") if isinstance(r.get("net"), dict) else {}
    nots = r.get("not_anchored") if isinstance(r.get("not_anchored"), dict) else {}
    b = {"on": ANCHORING, "cache_folder": RHEA_CACHE, "cache_files_before": before, "cache_files_after": cache_files(RHEA_CACHE), "today": RHEA_TODAY}
    if not ANCHORING:
        return dict(b, note="anchoring off (OQ_RHEA_ANCHORING=0)")
    if "skipped" in r or not r:
        return dict(b, note="stage skipped: %s" % (r.get("skipped") or "no report"))
    b.update({"reactions": r.get("reactions", 0), "anchored_specific": r.get("anchored_specific", 0), "anchored_generic": r.get("anchored_generic", 0),
              "not_anchored": sum(v for v in nots.values() if isinstance(v, int)), "not_anchored_reasons": dict(sorted(nots.items())),
              "already_anchored": r.get("already_anchored", 0), "participants_added": r.get("participants_added", 0), "rhea_answers": net.get("rhea_answers", 0)})
    b["note"] = "" if net.get("rhea_answers") else "no Rhea lookup answered: nothing in the cache fits this pathway, the payload is as it was"
    return b


OWN_FILES =("final_payload.json", "stages.json", "served.sbml", "checks.json", "score.json", "drawing.json", "error.txt", "auto.svg", "bands.svg", "cell.svg", "spine.svg")


def clear(out: Path) -> None:
    """Empty a pathway folder of every file this kit writes (a re-run into one label must show this run or fail loudly, never an old result)."""
    out.mkdir(parents=True, exist_ok=True)
    for name in OWN_FILES:
        (out / name).unlink(missing_ok=True)
    for png in (out / "png").glob("*.png"):
        png.unlink()


def drawing_numbers(chosen, svg, m, lay) -> dict:
    """The readability numbers of PLAN section 8 item 9 for one drawing: crossings, backward product arrows, node overlaps, selfcheck."""
    from t2pw.vision.checks import layout_metrics as LM
    from t2pw.vision.diagram import metrics as M
    root = ET.fromstring(svg)
    view = next((g for g in root.iter() if LM._local(g) == "g" and "view-core" in LM._classes(g)), root)
    prod = back = 0
    for g in view.iter():
        if LM._local(g) == "g" and "edges" in LM._classes(g):
            for p in g:
                if LM._local(p) == "path" and "e" in LM._classes(p) and "prod" in LM._classes(p):
                    pts = LM._svg_path_points(p.get("d") or "")
                    if len(pts) > 1:
                        prod += 1
                        back += pts[-1][0] < pts[0][0] - 30
    q = LM.svg_layout_metrics(svg)
    return {"style_drawn": chosen, "W": round(lay["W"]), "H": round(lay["H"]), "crossings": M.model_metrics(m)["crossings"], "backward_products": back, "products": prod,
            "node_overlaps": q.get("node_overlaps"), "labels_truncated": q.get("labels_truncated"), "duplicate_names": q.get("duplicate_names")}


def one(slug: str, rd: str, jobs: list) -> dict:
    from t2pw.clean_model.builder import read_run_meta
    from t2pw.vision import diagram
    from t2pw.vision import generate as G
    from t2pw.vision.checks import output_checks as OC
    from t2pw.vision.payload import build_big_payload
    from t2pw.vision.view import DEFAULT, view

    out = ROOT / slug
    clear(out)  # nothing of an earlier run of this label may survive into this one
    fm = json.loads((Path(rd) / "final_mapped.json").read_text(encoding="utf-8"))
    paper = Path(rd).parent / "01_source_text.txt"
    stages = {"applied": False, "reason": "t2pw.service.final_payload_stages is not in this tree", "reports": {}}
    try:
        from t2pw.service.final_payload_stages import apply_output_stages
    except ImportError:
        apply_output_stages = None
    if apply_output_stages is not None:
        ctx = {"offline": True}  # no fetcher, no chat_fn: the stage reads the kit's cache and asks nobody
        try:
            from t2pw.clean_model.fill.cache import Cache
            ctx["cache"], ctx["today"] = Cache(folder=RHEA_CACHE), RHEA_TODAY
        except ImportError:
            pass  # a tree without the OQ-40 stage has no cache and no anchoring
        if paper.is_file():
            ctx["paper_text"] = paper.read_text(encoding="utf-8", errors="replace")
        before = cache_files(RHEA_CACHE)
        reports = apply_output_stages(fm, ctx)
        stages = {"applied": True, "reason": "", "ctx_keys": sorted(ctx), "reports": reports, "anchoring": anchoring_block(reports.get("reaction_anchoring"), before)}
    dump(out / "stages.json", stages)
    (out / "final_payload.json").write_bytes((json.dumps(fm, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))

    big = build_big_payload(fm)
    export, meta = G.export_options_from_run(rd), read_run_meta(rd)
    kw = dict(export=export, meta=meta, offline=True, run_dir=rd)
    kept = G._kept(view(big, DEFAULT), export)  # the payload the drawing and the SBML are built from
    dm, rep = G._dm(kept, export)

    # what the server serves: the auto drawing and the SBML from generate(); the other styles from the same model
    auto = G.generate(big, DEFAULT, "svg", **kw).decode("utf-8")
    sbml = G.generate(big, DEFAULT, "sbml", **kw).decode("utf-8")
    try:
        G.generate(big, DEFAULT, "pwml", **kw)
        pwml = "ok"
    except G.GenerateError as e:
        pwml = "refused: " + " ".join(str(e).split())[:200]
    mtag = {"drawing_source": "payload", "unresolved_names": rep["unresolved_names"], "location_merges": rep["location_merges"], "merged_by_id": rep["merged_by_id"],
            "merged_by_synonym": rep["merged_by_synonym"], "actors_not_proteins": rep["actors_not_proteins"],
            "merged_named_rows": [{k: f[k] for k in ("name", "entity_type", "kept", "folded", "different_ids", "note")} for f in rep["merged_named_rows"]]}
    if isinstance(rep.get("modifiers_not_drawn"), list):  # OQ-13 names them in the drawing report and in the SVG metadata; the base renderer has an int
        mtag["modifiers_not_drawn"] = rep["modifiers_not_drawn"]
    tag = '<metadata id="t2pw-drawing">%s</metadata>' % html.escape(json.dumps(mtag, ensure_ascii=False, sort_keys=True), quote=False)
    svgs, drawing = {"auto": auto}, {}
    css = "<style>" + diagram._css() + "</style>"
    for st in STYLES + ("auto",):
        chosen, svg, m, lay = diagram._draw(dm, None if st == "auto" else st)
        drawing[st] = drawing_numbers(chosen, svg, m, lay)
        if st != "auto":
            svgs[st] = re.sub(r"(<svg [^>]*>)", lambda mm: mm.group(1) + tag + css, svg, count=1)
    for name, svg in svgs.items():
        (out / (name + ".svg")).write_bytes(svg.encode("utf-8"))
        jobs.append({"svg": str(out / (name + ".svg")), "png": str(out / "png" / ("%s_%s.png" % (slug, name)))})
    (out / "png").mkdir(exist_ok=True)
    (out / "served.sbml").write_bytes(sbml.encode("utf-8"))

    geometry = diagram.drawing_geometry(dm)
    reference = OC.load_reference(os.environ.get("OQ_REF_TREE") or tree, slug)  # OQ_REF_TREE: a folder that holds docs/output_quality/reference/ (for a tree that has none yet)
    paper_text = paper.read_text(encoding="utf-8", errors="replace") if paper.is_file() else None
    res = OC.run_all(fm, kept, dm, rep, svgs, geometry, sbml, reference, paper_text)
    res["meta"]["pwml_export"] = pwml
    res["meta"]["stages_applied"] = stages["applied"]
    res["meta"]["style_drawn"] = geometry["style"]
    dump(out / "drawing.json", {"slug": slug, "styles": drawing})
    dump(out / "checks.json",{"slug": slug, "findings": res["findings"], "counts": res["counts"], "meta": res["meta"]})
    dump(out / "score.json", {"slug": slug, **res["score"], "reference_source": reference_source(os.environ.get("OQ_REF_TREE") or tree, slug) if reference else None})
    return {"slug": slug, "ok": True, "counts": res["counts"], "anchoring": stages.get("anchoring")}


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("run.json", "shoot_jobs.json", "summary.md"):
        (ROOT / name).unlink(missing_ok=True)
    jobs, results = [], []
    for slug, rd in read_runs(runs_file):
        try:
            results.append(one(slug, rd, jobs))
            print(slug, "ok", flush=True)
        except Exception as e:  # noqa: BLE001  one pathway failing must not stop the others
            clear(ROOT / slug)  # whatever the pathway wrote before it raised is no result
            (ROOT / slug / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            results.append({"slug": slug, "ok": False, "error": "%s: %s" % (type(e).__name__, e)})
            print(slug, "FAILED", type(e).__name__, e, flush=True)
    dump(ROOT / "shoot_jobs.json", [j for j in jobs if Path(j["svg"]).is_file()])
    dump(ROOT / "run.json", {"label": label, "tree": tree, "runs": results})
    head = ["--- anchoring (T2PW_RHEA_ANCHORING=%s; OQ_RHEA_ANCHORING=0 turns it off)" % os.environ["T2PW_RHEA_ANCHORING"],
            "rhea cache: %s, %d files (today=%s, no fetcher)" % (RHEA_CACHE, cache_files(RHEA_CACHE), RHEA_TODAY)]
    for r in results:
        a = r.get("anchoring") or {}
        if not r["ok"]:
            head.append("%s: FAILED" % r["slug"])
        elif not a.get("on"):
            head.append("%s: %s" % (r["slug"], a.get("note") or "anchoring off"))
        elif "reactions" not in a:
            head.append("%s: %s" % (r["slug"], a.get("note")))
        else:
            head.append("%s: %d reactions, %d anchored specific, %d anchored generic, %d not anchored, %d participants added%s" % (
                r["slug"], a["reactions"], a["anchored_specific"], a["anchored_generic"], a["not_anchored"], a["participants_added"],
                ("; " + a["note"]) if a.get("note") else ""))
    with open(ROOT / "HEAD.txt", "a", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(head) + "\n")
    return 0 if all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
