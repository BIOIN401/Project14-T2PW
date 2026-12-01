"""Reviewer probe VIS-19 r2: abbreviation rows in one-sentence papers through map_payload of SRC against the live
PathBank DB (read-only SELECTs via live_launch.py). Head with paper_text, base without. No network, no LLM.
usage: probe_live.py SRC OUT.json [--paper]"""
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
CASES = [
    ("NADPH", "The reductase uses reduced nicotinamide adenine dinucleotide phosphate (NADPH) as the electron donor."),
    ("Pi", "The phosphatase releases inorganic phosphate (Pi) from the substrate."),
    ("DHB", "The enzyme converts chorismate, and 2,3-dihydroxybenzoate (DHB) is then activated."),
    ("DHB", "The synthetase activates 2,3-dihydroxybenzoate (DHB) with ATP."),
    ("G3P", "The dehydrogenase oxidizes glyceraldehyde 3-phosphate (G3P) in glycolysis."),
    ("G3P", "The dehydrogenase reduces glycerol 3-phosphate (G3P) in lipid synthesis."),
    ("THF", "The methyl group is transferred to tetrahydrofolate (THF) by the enzyme."),
    ("2-OG", "The dioxygenase needs 2-oxoglutarate (2-OG) and iron."),
    ("FA", "The cells make fatty acids (FA) in the cytosol."),
    ("PC", "The cells make phosphatidylcholine (PC) in the membrane."),
    ("PE", "The cells make phosphatidylethanolamine (PE) in the membrane."),
    ("TAG", "The cells store triacylglycerol (TAG) in droplets."),
    ("SAM", "The methyltransferase uses S-adenosyl-L-methionine (SAM) as the methyl donor."),
    ("CoA", "The thioester is formed with coenzyme A (CoA) by the ligase."),
    ("Glu", "The cells were grown on glucose (Glu) as the carbon source."),
    ("Glu", "The cells were grown on glutamate (Glu) as the nitrogen source."),
    ("ACP", "The acyl chain is carried by acyl carrier protein (ACP) during elongation."),
    ("PEP", "The carboxylase uses phosphoenolpyruvate (PEP) as substrate."),
    ("FPP", "The synthase forms farnesyl pyrophosphate (FPP) from two units."),
    ("GPP", "The synthase forms geranyl diphosphate (GPP) from two units."),
    ("IPP", "The isomerase converts isopentenyl pyrophosphate (IPP) to its isomer."),
    ("Mal-CoA", "The synthase uses malonyl-CoA (Mal-CoA) as extender."),
    ("acetyl-CoA", "The synthase condenses acetyl coenzyme A (acetyl-CoA) with oxaloacetate."),
    ("LPS", "The cells make lipopolysaccharide (LPS) in the outer membrane."),
    ("PRPP", "The transferase uses 5-phosphoribosyl-1-pyrophosphate (PRPP) as substrate."),
    ("Cys", "The lyase gives cysteine (Cys) as product."),
    ("MVA", "The kinase phosphorylates mevalonate (MVA) twice."),
    ("OAA", "The synthase condenses oxaloacetate (OAA) with acetyl-CoA."),
]
res = []
for abbr, text in CASES:
    payload = {"metadata": {"organism": "Escherichia coli"},
               "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                            "compounds": [{"name": abbr}], "proteins": [], "protein_complexes": []},
               "processes": {"reactions": [], "transports": [], "interactions": []}}
    kw = {"paper_text": text} if paper else {}
    try:
        r = map_ids.map_payload(copy.deepcopy(payload), cache_path=os.path.join(os.path.dirname(out), "probe_cache.json"),
                                id_source="db", use_cache=False, allow_complex_wrapper_creation=False, **kw)
        c = r["payload"]["entities"]["compounds"][0]
        mm = c.get("mapping_meta") or {}
        cands = [(x.get("pathbank_compound_id"), x.get("name")) for x in mm.get("candidates") or [] if isinstance(x, dict)][:6]
        res.append({"abbr": abbr, "text": text[:60], "pid": c.get("pathbank_compound_id"), "cands": cands,
                    "decision": (mm.get("full_name") or {}).get("decision"), "full": (mm.get("full_name") or {}).get("name"),
                    "kegg": (c.get("mapped_ids") or {}).get("kegg")})
    except Exception as e:  # noqa: BLE001
        res.append({"abbr": abbr, "text": text[:60], "error": repr(e)[:200]})
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
for x in res:
    print(json.dumps(x, ensure_ascii=False))
os._exit(0)
