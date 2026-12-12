"""OQ-41 round 3 evidence: the ARG2 ruling end to end on the urea_cycle study run (offline, kit Rhea cache read-only, no network, no LLM).

usage: replay_alt.py <anchored|plain> <outdir> [slug]
Runs the stage on the run's final_mapped.json, then the drawing model + renderer and the clean model + SBML export on the result, and writes
<outdir>/<slug>.alt.txt (every enzyme marked as an alternative, the drawing-model enzyme rows, the cat edges with their badge, the SBML modifiers),
<slug>.alt.sbml and <slug>.alt.svg.
"""
import copy
import json
import os
import socket
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

mode, outdir = sys.argv[1], Path(sys.argv[2])
slug = sys.argv[3] if len(sys.argv) > 3 else "urea_cycle"
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
os.environ["T2PW_CONSOLIDATION"] = "1"
os.environ["T2PW_RHEA_ANCHORING"] = "1" if mode == "anchored" else "0"
sys.stdout.reconfigure(encoding="utf-8")


def _no_net(*a, **k):
    raise RuntimeError("NETWORK USED")


socket.socket.connect = _no_net
from t2pw.clean_model.builder import build_from_payload  # noqa: E402
from t2pw.clean_model.export.sbml import sbml_text  # noqa: E402
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402
from t2pw.vision import diagram  # noqa: E402
from t2pw.vision.drawing_model import from_payload  # noqa: E402

LEGS = Path("C:/t/vis-runs/new1203-out/legs")
CACHE = "C:/t/vis-runs/oqkit/rhea_cache"
RUNS = {"biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict", "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
        "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict", "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict"}


class ROCache(Cache):
    def put(self, *a, **k):
        pass


rel = RUNS[slug]
p = json.loads((LEGS / rel / "final_mapped.json").read_text(encoding="utf-8"))
paper = (LEGS / rel.rsplit("/strict", 1)[0] / "01_source_text.txt").read_text(encoding="utf-8")
ctx = {"fetcher": None, "cache": ROCache(CACHE), "today": "2026-12-01", "paper_text": paper, "chat_fn": None, "offline": True, "state": {}, "organism": ""}
if mode == "anchored":
    R.anchor_reactions(p, ctx)
rep = R.consolidate_reactions(p, ctx)
again = copy.deepcopy(p)
R.consolidate_reactions(again, ctx)
out = [f"### {slug} ({mode}): reactions -> {len(p['processes']['reactions'])}; error={rep.get('error')}; idempotent={again == p}"]
for r in p["processes"]["reactions"]:
    marked = [a for a in r.get("enzymes") or [] if isinstance(a, dict) and (a.get("alternative") or a.get("alternative_group") is not None)]
    if marked:
        out.append(f"  STEP {r['name']!r} state={r.get('biological_state')!r}: " + "; ".join(
            f"{a['entity']} alt={a.get('alternative')} group={a.get('alternative_group')} basis={a.get('alternative_basis')} to={a.get('alternative_to')} prov={a.get('provenance')} conf={a.get('confidence')}"
            for a in marked))
for k, v in (rep.get("enzymes") or {}).items():
    for e in v:
        out.append(f"  [ENZYMES {k}] {json.dumps(e, ensure_ascii=False)}")
dm, drep = from_payload(p, slug)
names = {(e["key"]): e["name"] for b in dm["entities"].values() for e in b}
for r in dm["processes"]["reactions"]:
    al = [(names[e["entity_key"]], e["alternative"]) for e in r["enzymes"] if e.get("alternative")]
    if al:
        out.append(f"  DRAWING INPUT {r['name']!r}: " + json.dumps(al, ensure_ascii=False))
st, svg, m, lay = diagram._draw(dm, "spine")
for e in m.edges:
    if e.kind == "cat" and (e.badge or getattr(e, "alt", None) is not None):
        out.append(f"  DRAWN cat edge {e.a.label!r} -> {e.b.label!r} badge={e.badge!r} alt={getattr(e, "alt", None)!r} tip={e.tip!r}")
out.append(f"  svg 'alternative' badges: {svg.count('>alternative<')}; selfcheck: {diagram.selfcheck(dm, svg)}")
p0 = copy.deepcopy(p)  # the same payload with every alternative mark taken off: is a selfcheck failure the mark's?
for r in p0["processes"]["reactions"]:
    for f in ("enzymes", "modifiers"):
        for a in r.get(f) or []:
            if isinstance(a, dict):
                for k in ("alternative", "alternative_group", "alternative_basis", "alternative_to"):
                    a.pop(k, None)
dm0, _ = from_payload(p0, slug)
_, svg0, _, _ = diagram._draw(dm0, "spine")
out.append(f"  WITHOUT the marks: svg badges {svg0.count('>alternative<')}; selfcheck: {diagram.selfcheck(dm0, svg0)}")
outdir.mkdir(parents=True, exist_ok=True)
(outdir / f"{slug}.alt.svg").write_text(svg, encoding="utf-8")
xml = sbml_text(build_from_payload(p, {}))
(outdir / f"{slug}.alt.sbml").write_text(xml, encoding="utf-8")
root = ET.fromstring(xml)
for rx in (e for e in root.iter() if e.tag.endswith("}reaction")):
    for mm in (e for e in rx.iter() if e.tag.endswith("modifierSpeciesReference") and e.get("name")):
        out.append(f"  SBML reaction {rx.get('name')!r}: modifier species={mm.get('species')} name={mm.get('name')!r}")
(outdir / f"{slug}.alt.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
