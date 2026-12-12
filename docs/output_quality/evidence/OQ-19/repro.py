"""OQ-19 repro (offline, no DB/network/LLM): the two defects at 8d4bc9b7, on the real functions.
A: Stage 6 map_payload pops mapping_meta.full_name for a row named by its full name.
B: the name gate overwrites mapping_meta.rejected_mapped_ids instead of merging."""
import copy, json, sys, tempfile
from pathlib import Path
TREE = sys.argv[1]
sys.path.insert(0, TREE + "/src"); sys.path.insert(0, TREE + "/tests")
import test_vis19_full_name_match as vis19
import test_oq_14_abbreviations as oq14
from t2pw.mapping import map_ids
vis19.ROWS = vis19.ROWS + [oq14.DHAA]
tmp = Path(tempfile.mkdtemp(prefix="oq19_"))
text = "The enzyme makes dihydroartemisinic acid (DHAA) from artemisinic acid."
FULL = {"name": "dihydroartemisinic acid", "decision": "refused",
        "refused_candidate": {"pathbank_compound_id": 977, "names": ["Dehydroascorbic acid"]}, "reason": "full_name_confirms_nothing"}
REJ = {"pathbank_compound_id": "977", "hmdb": "HMDB0001264", "kegg": "C00425", "chebi": "CHEBI:17242"}
ADM = {"schema_version": 1, "withheld": {"kegg": "C00425"}, "rules": ["kind_conflict"], "details": [{"namespace": "kegg", "value": "C00425"}]}

def row(name):
    return {"name": name, "mapping_meta": {"full_name": copy.deepcopy(FULL), "rejected_mapped_ids": dict(REJ),
                                           "identity_admission": copy.deepcopy(ADM)}}
print("== A. Stage 6 map_payload over a folded row")
for name in ("dihydroartemisinic acid", "DHAA"):
    print(" _paper_full_name(%r) = %r" % (name, map_ids._paper_full_name(name, __import__("t2pw.pipeline.paper_lexicon", fromlist=["PaperLexicon"]).PaperLexicon(text))))
    out = vis19._map([name], text, tmp, {name: row(name)})[name]
    m = out["mapping_meta"]
    print("  row", repr(name), "-> keys:", sorted(k for k in m if k in ("full_name", "rejected_mapped_ids", "identity_admission")),
          "| full_name.decision:", (m.get("full_name") or {}).get("decision"), "| rejected:", m.get("rejected_mapped_ids"))

print("== B. name gate overwrite (_enforce_shipped_identity_names)")
ATP = {"pathbank_compound_id": 414, "name": "Adenosine triphosphate", "short_name": "ATP",
       "mapped_ids": {"hmdb": "HMDB0000538", "kegg": "C00002", "chebi": "CHEBI:15422", "pathbank_compound_id": "414"}}
r = {"name": "dihydroartemisinic acid", "mapped_ids": dict(ATP["mapped_ids"]),
     "mapping_meta": {"rejected_mapped_ids": {"kegg": "C99999", "chebi": "CHEBI:99999"}, "full_name": copy.deepcopy(FULL)}}
res = {"status": "mapped", "candidates": [copy.deepcopy(ATP)], "mapped_ids": dict(ATP["mapped_ids"])}
rep = map_ids._enforce_shipped_identity_names(r, res, kind="compound", entity_name="dihydroartemisinic acid")
print("  gate rejected:", rep["rejected"], "| removed:", rep["removed_ids"])
print("  rejected_mapped_ids after:", r["mapping_meta"].get("rejected_mapped_ids"))
print("  prior entries kept (kegg C99999, chebi CHEBI:99999)?", {"kegg", "chebi"} <= {k for k, v in r["mapping_meta"]["rejected_mapped_ids"].items() if v in ("C99999", "CHEBI:99999")})
