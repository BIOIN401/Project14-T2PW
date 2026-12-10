"""Record tests/data/oq40/recorded.json: run the test scenarios against the real on-disk cache (live HTTP read for anything missing), capture
every request and its answer, trim ChEBI records to what chebi_compound reads. HTTP reads only, no LLM."""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-40/src")
from t2pw.clean_model.fill import sources as S  # noqa: E402
from t2pw.clean_model.fill.cache import Cache, request_key  # noqa: E402
from t2pw.clean_model.fill.http import Throttle, UrllibFetcher  # noqa: E402
from t2pw.service import final_payload_reactions as R  # noqa: E402

spec = importlib.util.spec_from_file_location("t40", "C:/t/oq/OQ-40/tests/test_oq_40_rhea_anchoring.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

disk = Cache()
live = UrllibFetcher(throttle=Throttle(interval=1.0))
rec = {}


class Recorder:
    refused = 0
    circuit_open = False

    def get_json(self, url, params=None):
        k = request_key("json", url, params)
        hit = disk.get(k)
        if hit is not None and hit.get("value") is not None:
            v = hit["value"]
        else:
            v = live.get_json(url, params)
            disk.put(k, url, params, v, time.strftime("%Y-%m-%d"))
        rec[k] = {"url": url, "params": params, "value": v}
        return v

    get_text = get_json


KEEP_REL = set(S.CHEBI_FAMILY_RELATIONS) | {"is a"}


def trim(e):
    v = e["value"]
    if not (e["url"].startswith(S.CHEBI) and isinstance(v, dict)):
        return e
    rel = v.get("ontology_relations") or {}
    out = {k: v[k] for k in ("id", "chebi_accession", "name", "ascii_name") if k in v}
    out["names"] = {k: rows for k, rows in (v.get("names") or {}).items() if k != "IUPAC NAME"}
    out["chemical_data"] = {k: (v.get("chemical_data") or {}).get(k) for k in ("formula", "charge")}
    ds = v.get("default_structure") or {}
    out["default_structure"] = {k: ds.get(k) for k in ("smiles", "standard_inchi_key", "is_r_group")}
    out["ontology_relations"] = {side: [r for r in rel.get(side) or [] if r.get("relation_type") in KEEP_REL] for side in ("outgoing_relations", "incoming_relations")}
    return {**e, "value": out}


def ctx(**kw):
    return {"fetcher": Recorder(), "cache": Cache(folder=None), "today": T.TODAY, "chat_fn": None, "offline": True, "state": None, "organism": "", **kw}


for p in (T.biow(), T.biow(outputs=("pimeloyl-CoA", "ATP")), T.biow(outputs=("pimeloyl-CoA", "ADP")),
          T.biow(inputs=("pimelic acid", "ATP"), outputs=("pimeloyl-CoA", "AMP")), T.biob(), T.biow(outputs=("pimeloyl-CoA", "carbon dioxide")),
          T.biow_unidentified(), T.biow_unidentified(outputs=("pimeloyl-CoA", "carbon dioxide"))):
    rep = R.anchor_reactions(p, ctx())
    print({k: rep[k] for k in ("anchored_specific", "anchored_generic", "participants_added")}, rep["net"], flush=True)
net = R._Net(Recorder(), Cache(folder=None), T.TODAY)
ch = R._Chebi(net)
for i in (15422, 30616, 16761, 30531, 36165):
    ch.family(i)
out = [trim(e) for e in rec.values()]
d = Path("C:/t/oq/OQ-40/tests/data/oq40")
d.mkdir(parents=True, exist_ok=True)
(d / "recorded.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("entries", len(out), "bytes", (d / "recorded.json").stat().st_size)
