"""VIS-19 synthetic probe against the live PathBank DB (read-only, via live_launch.py): Glu / ACP in texts that define
them, through map_payload of --src (head: with paper_text; base: without). No network besides the DB, no LLM.
usage: probe_glu.py SRC OUT.json [--paper]"""
import copy, json, os, sys

src, out = sys.argv[1], sys.argv[2]
paper = "--paper" in sys.argv
sys.path.insert(0, src)
os.environ["T2PW_SPECIES_LLM"] = "0"
os.environ["T2PW_SPECIES_NCBI"] = "0"
from t2pw.mapping import map_ids  # noqa: E402
import t2pw.llm.client as llm_client  # noqa: E402


def _no_net(*_a, **_k):
    raise RuntimeError("network forbidden")


map_ids.HttpClient.get = _no_net
llm_client.chat = _no_net
CASES = {
    "glucose_text": ("Yeast cells took up glucose (Glu) and loaded malonyl groups onto acyl carrier protein (ACP).", ["Glu", "ACP"]),
    "glutamate_text": ("The enzyme deaminates glutamate (Glu) to 2-oxoglutarate.", ["Glu"]),
    "cobinamide_text": ("CobP converts cobinamide to adenosylcobinamide phosphate (ACP).", ["ACP"]),
}
res = {}
for label, (text, names) in CASES.items():
    payload = {"metadata": {"organism": "Escherichia coli"},
               "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                            "compounds": [{"name": n} for n in names], "proteins": [], "protein_complexes": []},
               "processes": {"reactions": [], "transports": [], "interactions": []}}
    kw = {"paper_text": text} if paper else {}
    r = map_ids.map_payload(copy.deepcopy(payload), cache_path=os.path.join(os.path.dirname(out), "probe_cache.json"),
                            id_source="db", use_cache=False, allow_complex_wrapper_creation=False, **kw)
    res[label] = [{"name": c["name"], "pathbank_compound_id": c.get("pathbank_compound_id"),
                   "candidates": [x.get("pathbank_compound_id") for x in (c.get("mapping_meta") or {}).get("candidates") or []],
                   "full_name": (c.get("mapping_meta") or {}).get("full_name")} for c in r["payload"]["entities"]["compounds"]]
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(res, ensure_ascii=False))
os._exit(0)
