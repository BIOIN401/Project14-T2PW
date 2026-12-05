"""find_inputs.py <tree> <slug> <input> <outdir>   (outdir = <root>/<slug>)
Step 1 of v34.sh. <input> is either
  * a "show" dir already holding pwml_ir.json + final_payload.json + replay.json, or
  * a batch_run --out dir (any ancestor of <ts>/papers/<paper>/<mode>/final_mapped.json), or a run dir itself.
Picks the run dir (strict first, then newest), writes <outdir>/inputs.json and, only when the run dir has no pwml_ir.json,
produces one offline with the tree's own code via C:/t/vis-pw8-work/scripts/show_replay.py (prefilled=true, no LLM).
Prints one line: IR_DIR=<dir holding pwml_ir.json>. Never writes into <input>.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

tree, slug, inp, outdir = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
outdir.mkdir(parents=True, exist_ok=True)
info = {"tree": tree, "slug": slug, "input": str(inp)}


def finish(ir_dir):
    info["ir_dir"] = str(ir_dir)
    (outdir / "inputs.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("IR_DIR=%s" % ir_dir)
    sys.exit(0)


if all((inp / f).is_file() for f in ("pwml_ir.json", "final_payload.json", "replay.json")):
    rep = json.loads((inp / "replay.json").read_text(encoding="utf-8"))
    rd = rep.get("run_dir")
    info.update(kind="show", payload=str(inp / "final_payload.json"), run_dir=rd if rd and Path(rd).is_dir() else None,
                replay_run_dir=rd)
    finish(inp)

cands = [p.parent for p in ([inp / "final_mapped.json"] if (inp / "final_mapped.json").is_file() else inp.rglob("final_mapped.json"))]
if not cands:
    sys.exit("find_inputs: no final_mapped.json under %s and not a show dir" % inp)
# strict first (mode = dir name), then newest
cands.sort(key=lambda d: ((d.name != "strict"), -(d / "final_mapped.json").stat().st_mtime))
rd = cands[0]
info.update(kind="run", run_dir=str(rd), payload=str(rd / "final_mapped.json"), candidates=[str(c) for c in cands])
mode = rd.name if rd.name in ("strict", "research") else "strict"
# manifest status of the pair, when the batch manifest is above it
for up in list(rd.parents)[:4]:
    mf = up / "manifest.jsonl"
    if mf.is_file():
        for line in mf.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("mode") == mode and row.get("paper_id") == rd.parent.name:
                info["manifest_status"] = {k: row.get(k) for k in ("status", "stage", "failure_kind", "message", "seconds")}
        break
if (rd / "pwml_ir.json").is_file():
    info["ir_made"] = False
    finish(rd)

# no IR in the run dir: make it offline with the tree's own code (same call as show_replay.py)
name, org = slug, ""
for up in list(rd.parents)[:4]:
    pj = up / "plan.json"
    if pj.is_file():
        for p in json.loads(pj.read_text(encoding="utf-8")).get("papers", []):
            if p.get("paper_id") == rd.parent.name:
                name, org = p.get("requested_pathway") or p.get("topic") or slug, p.get("requested_organism") or ""
        break
work = outdir / "_ir_replay"
work.mkdir(exist_ok=True)
spec = work / "spec.json"
spec.write_text(json.dumps([{"slug": slug, "run_dir": str(rd), "mode": mode, "pathway_name": name, "organism": org,
                             "prefilled": True}]), encoding="utf-8")
env = dict(os.environ, T2PW_OFFLINE_CURATOR="1", PYTHONPATH=tree + "/src")
r = subprocess.run([sys.executable, "-I", "C:/t/vis-pw8-work/scripts/show_replay.py", "--src", tree + "/src", "--spec", str(spec),
                    "--out", str(work)], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
sys.stdout.write(r.stdout[-1500:])
sys.stderr.write(r.stderr[-1500:])
ir_dir = work / slug
if r.returncode or not (ir_dir / "pwml_ir.json").is_file():
    sys.exit("find_inputs: IR creation failed (rc=%s)" % r.returncode)
info.update(ir_made=True, ir_replay_dir=str(ir_dir))
finish(ir_dir)
