"""VIS-30: the served clean-model SBML. One test per rule: id confidence, complex membership, unused species, synonym
compartments, metadata, run_dir, units. Small synthetic payloads; stdlib XML only."""
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT
from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision import generate as G

SB = "{%s}" % X.SBML_NS
TW = "{%s}" % X.T2PW_NS
NS = {"s": X.SBML_NS, "t": X.T2PW_NS}
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
BQ = "{http://biomodels.net/biology-qualifiers/}"
BM = "{http://biomodels.net/model-qualifiers/}"
LEGACY = "legacy_pathwhiz_id_unverified"


def payload():
    return {
        "biological_states": [
            {"name": "s_cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"},
            {"name": "s_cytosol", "species": "Escherichia coli", "subcellular_location": "Cytosol"},
            {"name": "s_peri1", "species": "Escherichia coli", "subcellular_location": "periplasmic leaflet of the inner membrane"},
            {"name": "s_peri2", "species": "Escherichia coli", "subcellular_location": "inner membrane periplasmic leaflet"},
            {"name": "s_cleaf", "species": "Escherichia coli", "subcellular_location": "cytoplasmic leaflet of the inner membrane"},
            {"name": "s_cell", "species": "Escherichia coli", "subcellular_location": "cell"}],
        "entities": {
            "species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
            "subcellular_locations": [{"name": "cytoplasm"}, {"name": "Cytosol"}],
            "compounds": [
                {"name": "Legacy", "chebi_id": "CHEBI:100", "chosen_rule": LEGACY, "db_status": "legacy_id_unverified"},
                {"name": "Good", "chebi_id": "CHEBI:200", "chosen_rule": "exact_short_name_or_synonym", "db_status": "matched"},
                {"name": "Offline", "chebi_id": "CHEBI:250", "db_status": "matched_offline_name_index"},
                {"name": "Idle", "chebi_id": "CHEBI:300", "db_status": "matched"}],
            "proteins": [
                {"name": "EnzV", "uniprot": "P0A6A3", "identity_status": "verified", "chosen_rule": "pathbank_protein_id"},
                {"name": "EnzP", "uniprot": "P12345", "identity_status": "placeholder"},
                {"name": "EnzL", "uniprot": "P11111", "identity_status": "verified", "chosen_rule": LEGACY},
                {"name": "IdleProt", "uniprot": "P22222", "identity_status": "verified"}],
            "protein_complexes": [
                {"name": "VP complex", "components": [{"name": "EnzV"}, {"name": "EnzP"}, {"name": "EnzL"}]},
                {"name": "Idle complex", "components": [{"name": "EnzV"}, {"name": "IdleProt"}]}],
        },
        "element_locations": {"compound_locations": [{"compound": "Idle", "biological_state": "s_cyto"}]},
        "processes": {
            "reactions": [
                {"name": "r1", "inputs": ["Legacy"], "outputs": ["Good", "Offline"], "biological_state": "s_cyto",
                 "enzymes": [{"entity": "EnzV", "entity_type": "protein"}, {"entity": "VP complex", "entity_type": "protein_complex"}]},
                {"name": "r2", "inputs": ["Good"], "outputs": ["Legacy"], "biological_state": "s_cytosol",
                 "enzymes": [{"entity": "EnzP", "entity_type": "protein"}, {"entity": "EnzL", "entity_type": "protein"}]},
                {"name": "r3", "inputs": ["Good"], "outputs": ["Offline"], "biological_state": "s_peri1"},
                {"name": "r4", "inputs": ["Good"], "outputs": ["Offline"], "biological_state": "s_peri2"},
                {"name": "r5", "inputs": ["Good"], "outputs": ["Offline"], "biological_state": "s_cleaf"},
                {"name": "r6", "inputs": ["Good"], "outputs": ["Offline"], "biological_state": "s_cell"}],
            "transports": [],
            "interactions": [{"entity_1": "IdleProt", "entity_2": "EnzV", "relationship": "inhibits"}],
        },
    }


FPP = {"title": {"value": "A paper title.", "source": "NCBI", "match_type": "accession", "retrieved": "2026-11-11"},
       "pmid": {"value": "39194188", "source": "NCBI", "match_type": "accession", "retrieved": "2026-11-11"},
       "pmcid": {"value": "PMC11487621", "source": "run input", "match_type": "paper", "retrieved": None},
       "year": {"value": 2024, "source": "NCBI", "match_type": "accession", "retrieved": "2026-11-11"}}


def doc(p=None, meta=None, run_dir=None):
    return ET.fromstring(X.sbml_text(build_from_payload(p or payload(), meta or {}, run_dir)).encode("utf-8"))


def species(root, name):
    return [s for s in root.iter(SB + "species") if s.get("name") == name]


def quals(el):
    """{qualifier local name: [resource, ...]} of the element's own rdf annotation."""
    out = {}
    for q in el.find("s:annotation", NS).iter():
        if q.tag.startswith(BQ):
            out[q.tag[len(BQ):]] = [li.get(RDF + "resource") for li in q.iter(RDF + "li")]
    return out


def test_rule1_id_confidence_only_confirmed_is_bqbiol_is():
    root = doc()
    leg = quals(species(root, "Legacy")[0])
    assert leg.get("is", []) == [] and leg["isRelatedTo"] == ["https://identifiers.org/chebi/CHEBI:100"]
    assert "is" in quals(species(root, "Good")[0]) and quals(species(root, "Good")[0])["is"] == ["https://identifiers.org/chebi/CHEBI:200"]
    assert quals(species(root, "Offline")[0])["is"] == ["https://identifiers.org/chebi/CHEBI:250"]  # matched_offline_name_index counts
    assert quals(species(root, "EnzV")[0])["is"] == ["https://identifiers.org/uniprot/P0A6A3"]  # verified protein
    assert "is" not in quals(species(root, "EnzP")[0]) and quals(species(root, "EnzP")[0])["isRelatedTo"] == ["https://identifiers.org/uniprot/P12345"]
    el = species(root, "EnzL")[0]  # verified row, but the id's own match type is the legacy one: never bqbiol:is
    assert "is" not in quals(el) and "isRelatedTo" in quals(el)
    ids = {i.get("id"): i.get("qualifier") for i in root.iter(TW + "id")}
    assert ids["CHEBI:100"] == "bqbiol:isRelatedTo" and ids["CHEBI:200"] == "bqbiol:is" and ids["P11111"] == "bqbiol:isRelatedTo"
    assert not any(LEGACY == i.get("matchType") and i.get("qualifier") == "bqbiol:is" for i in root.iter(TW + "id"))


def test_rule2_complex_has_part_confirmed_member_ids_only():
    root = doc()
    q = quals(species(root, "VP complex")[0])
    assert q["hasPart"] == ["https://identifiers.org/uniprot/P0A6A3"]  # EnzP is a placeholder, EnzL a legacy match
    names = [m.get("name") for m in species(root, "VP complex")[0].iter(TW + "member")]
    assert names == ["EnzV", "EnzP", "EnzL"]  # every member stays named


def test_rule3_unused_species_absent_and_listed_with_no_dangling_id():
    root = doc()
    # OQ-70: IdleProt inhibits EnzV, which catalyses r1, so a reaction now uses it (an inhibitor modifier): it is a species, not an unused entity
    assert species(root, "Idle") == [] and species(root, "Idle complex") == [] and len(species(root, "IdleProt")) == 1
    listing = root.find("s:model/s:annotation/t:info/t:unusedEntities", NS)
    got = {e.get("name"): e for e in listing.findall("t:entity", NS)}
    assert set(got) == {"Idle", "Idle complex"} and listing.get("count") == "2"
    assert [i.get("id") for i in got["Idle"].findall("t:id", NS)] == ["CHEBI:300"] and got["Idle"].get("unusedIn") == "cytoplasm"
    assert got["Idle complex"].get("unusedIn") == "location not stated"  # was: cytoplasm, the first state in the list
    assert [m.get("name") for m in got["Idle complex"].findall("t:member", NS)] == ["EnzV", "IdleProt"]  # a dropped complex keeps its members
    notes = "".join(root.find("s:model/s:notes", NS).itertext())
    assert "2 entities are listed" in notes
    ix = [i for i in root.iter(TW + "interaction")][0]  # OQ-70: IdleProt has a species now (the inhibitor of r1); the link says where it was written
    assert ix.get("source") and ix.get("sourceName") == "IdleProt" and ix.get("target") and ix.get("modifierOn") == "r_1" and ix.get("sourceSpecies")
    eids = {e.get("entityId") for sp in root.iter(SB + "species") for e in sp.iter(TW + "entity")}
    assert all(m.get("entityId") in eids for m in root.iter(TW + "member") if m.get("entityId"))
    # nothing is lost: every entity is a species or listed
    assert {s.get("name") for s in root.iter(SB + "species")} | set(got) >= {"Legacy", "Good", "Offline", "EnzV", "EnzP", "EnzL", "VP complex"}


def test_rule4_synonym_compartments_merge_by_the_renderer_tables_and_leaflets_stay_apart():
    root = doc()
    comps = {c.get("name"): c for c in root.iter(SB + "compartment")}
    assert "Cytosol" not in comps and "cytoplasm" in comps  # cytoplasm == cytosol (SYNONYM_FAMILY), first seen keeps the name
    assert "Also written in the source as: Cytosol" in "".join(comps["cytoplasm"].find("s:notes", NS).itertext())
    leaflets = [n for n in comps if "leaflet" in n]
    assert len(leaflets) == 2  # the two periplasmic spellings are one; the cytoplasmic leaflet is another place
    assert "cell" in comps and len(comps) == 4 + (1 if X.UNSPEC_ID in {c.get("id") for c in comps.values()} else 0)
    assert len({c.get("id") for c in comps.values()}) == len(comps)
    r2 = [r for r in root.iter(SB + "reaction") if r.get("name") == "r2"][0]
    cid = comps["cytoplasm"].get("id")
    assert {species_.get("compartment") for species_ in root.iter(SB + "species") if species_.get("name") == "Good"} >= {cid}
    r2_in = [root.find(".//s:species[@id='%s']" % r.get("species"), NS) for r in r2.iter(SB + "speciesReference")][0]
    assert r2_in.get("name") == "Good" and r2_in.get("compartment") == cid  # the reaction's own reactant sits in the merged cytoplasm
    assert len([s for s in root.iter(SB + "species") if s.get("name") == "Good" and s.get("compartment") == cid]) == 1  # collapsed


def test_rule5_title_is_the_model_name_and_pmid_is_described_by():
    p = payload()
    p["final_payload_pathway"] = FPP
    m = build_from_payload(p, {"pmcid": "PMC1"})
    assert m.pathway.title.prov.label == "db" and m.pathway.pmcid.value == "PMC1"  # run meta wins where it has a value
    assert m.pathway.pmid.prov.label == "db" and m.pathway.year.value == 2024
    root = ET.fromstring(X.sbml_text(m).encode("utf-8"))
    model = root.find("s:model", NS)
    assert model.get("name") == "A paper title."
    assert "https://identifiers.org/pubmed/39194188" in [li.get(RDF + "resource") for li in model.iter(RDF + "li")]
    m2 = build_from_payload(p, {})
    assert m2.pathway.pmcid.prov.label == "paper" and m2.pathway.pmcid.value == "PMC11487621"  # run input -> paper
    p3 = payload()
    p3["final_payload_pathway"] = {k: v for k, v in FPP.items() if k != "title"}
    assert ET.fromstring(X.sbml_text(build_from_payload(p3, {})).encode("utf-8")).find("s:model", NS).get("name") == "PMC11487621"
    p4 = payload()
    p4["final_payload_pathway"] = {"pmid": {"value": "not-a-pmid", "source": "NCBI"}}
    assert build_from_payload(p4, {}).pathway.pmid.absent
    p5 = payload()
    p5["final_payload_pathway"] = {"pmid": {"value": "39194188"}}  # no source: never labelled db, so never isDescribedBy
    m5 = build_from_payload(p5, {})
    assert m5.pathway.pmid.prov.label == "inferred"
    assert "pubmed/39194188" not in X.sbml_text(m5)


def test_rule5_guessed_pmid_loses_to_the_database_value():
    p = payload()
    p["final_payload_pathway"] = FPP
    m = build_from_payload(p, {"pmid": "999", "pmid_source": "PMC text header"})
    assert m.pathway.pmid.value == "39194188" and m.pathway.pmid.prov.label == "db"


def test_rule6_run_dir_carries_the_removed_entity_report_and_enters_the_cache_key(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "removed_entity_report.json").write_text(json.dumps({"removed_entities": [{"name": "Ghost", "reason": "not in the paper"}]}), encoding="utf-8")
    (b / "removed_entity_report.json").write_text(json.dumps({"removed_entities": [{"name": "Other", "reason": "x"}]}), encoding="utf-8")
    oms = lambda root: {o.get("name"): o.get("source") for o in root.iter(TW + "omission")}  # noqa: E731
    assert oms(doc(run_dir=str(a)))["Ghost"] == "removed_entity_report.removed_entities" and "Ghost" not in oms(doc())
    assert G._sbml(payload(), {}, str(a)) != G._sbml(payload(), {}, str(b)) and G._sbml(payload(), {}) == G._sbml(payload(), {}, str(tmp_path / "none"))
    assert G.report_key(str(a)) != G.report_key(str(b)) and G.report_key(None) == "" and G.report_key(str(tmp_path)) == ""
    # the cache filename generate() builds: the report hash sits between the view/options hashes and the extension
    fx = Path(__file__).parent / "data" / "vision" / "generate" / "run39_final_mapped.json"
    big = build_big_payload(json.loads(fx.read_text(encoding="utf-8")))
    names = {}
    for tag, rd in (("a", a), ("b", b), ("none", None), ("nofile", tmp_path)):
        cache = tmp_path / ("c_" + tag)
        G.generate(big, DEFAULT, "sbml", cache_dir=cache, run_dir=str(rd) if rd else None)
        (names[tag],) = [p.name for p in cache.glob("*.sbml")]
    base = names["none"]
    assert names["nofile"] == base and len(base.split(".")) == 3  # no report file: the key is what it always was
    assert names["a"] == base.replace(".sbml", G.report_key(str(a)) + ".sbml") != names["b"]


def test_rule7_units_dimensions_no_initial_values_no_sbo_on_pseudo_compartment():
    p = payload()
    p["processes"]["transports"] = [{"name": "t", "cargo": "Good", "evidence": "x"}]  # no sides: unspecified location
    text = X.sbml_text(build_from_payload(p, {}))
    root = ET.fromstring(text.encode("utf-8"))
    model = root.find("s:model", NS)
    assert (model.get("substanceUnits"), model.get("extentUnits"), model.get("timeUnits"), model.get("volumeUnits")) == ("mole", "mole", "second", "litre")
    assert model.get("areaUnits") == model.find("s:listOfUnitDefinitions/s:unitDefinition", NS).get("id")
    assert "initialAmount" not in text and "initialConcentration" not in text
    for c in root.iter(SB + "compartment"):
        assert c.get("size") is None
        assert c.get("spatialDimensions") == ("2" if re.search("membrane|leaflet", c.get("name")) else "3")
        if c.get("id") == X.UNSPEC_ID:
            assert c.get("sboTerm") is None
        else:
            assert c.get("sboTerm") == "SBO:0000290"
    assert X.UNSPEC_ID in {c.get("id") for c in root.iter(SB + "compartment")}


def _merge_payload():
    return {
        "biological_states": [
            {"name": "a", "species": "E. coli", "subcellular_location": "cytoplasm"},
            {"name": "b", "species": "E. coli", "subcellular_location": "cytosol"},
            {"name": "c", "species": "E. coli", "subcellular_location": "intracellular"}],
        "entities": {"subcellular_locations": [{"name": "cytoplasm", "evidence": "EVID-CYTOPLASM"}, {"name": "cytosol", "evidence": "EVID-CYTOSOL"}],
                     "compounds": [{"name": "A"}, {"name": "B"}], "proteins": [], "protein_complexes": []},
        "processes": {"reactions": [{"name": "r1", "inputs": ["A"], "outputs": ["B"], "biological_state": "a"}],
                      "transports": [{"name": "t1", "cargo": "A", "from_biological_state": "b", "to_biological_state": "c"}]},
    }


def test_vis30fix_transport_between_two_merged_spellings_stays_a_move_between_two_compartments():
    root = ET.fromstring(X.sbml_text(build_from_payload(_merge_payload(), {"pmcid": "PMC1"})).encode())
    t1 = [r for r in root.iter(SB + "reaction") if r.get("name") == "t1"][0]
    src, dst = [r.get("species") for r in t1.iter(SB + "speciesReference")]
    assert src != dst  # not the same species on both sides
    sp = {s.get("id"): s for s in root.iter(SB + "species")}
    comp_name = {c.get("id"): c.get("name") for c in root.iter(SB + "compartment")}
    assert comp_name[sp[src].get("compartment")] == "cytoplasm" and comp_name[sp[dst].get("compartment")] == "intracellular"  # cytosol joins cytoplasm; intracellular stays apart


def test_vis30fix_merged_group_keeps_every_location_records_evidence():
    p = _merge_payload()
    p["processes"]["transports"] = []  # no move: cytoplasm, cytosol and intracellular merge into one compartment
    # OQ-50 rule 5: a place nothing is in is no compartment, so each spelling needs a step in it (was: one step, in cytoplasm only)
    p["processes"]["reactions"] += [{"name": "r2", "inputs": ["A"], "outputs": ["B"], "biological_state": "b"},
                                    {"name": "r3", "inputs": ["A"], "outputs": ["B"], "biological_state": "c"}]
    t = X.sbml_text(build_from_payload(p, {"pmcid": "PMC1"}))
    assert "EVID-CYTOPLASM" in t and "EVID-CYTOSOL" in t
    root = ET.fromstring(t.encode())
    ids = [c.get("id") for c in root.iter(SB + "compartment")]
    assert len(ids) == len(set(ids))
    assert len([c for c in root.iter(SB + "compartment") if c.get("name") == "cytoplasm"]) == 1


def test_vis30fix2_layer_items_filed_under_each_records_own_name_once():
    from t2pw.clean_model.model import Field, Prov

    def sug(name, cand):
        return {"kind": "location", "entity": name, "field": "go_id", "candidates": [cand], "prov": {"label": "inferred", "source": "GO"}}
    p = _merge_payload()
    p["processes"]["transports"] = []
    p["processes"]["reactions"] += [{"name": "r2", "inputs": ["A"], "outputs": ["B"], "biological_state": "b"}]  # OQ-50 rule 5 (was: cytoplasm only)
    p["entities"]["subcellular_locations"] = [{"name": "nucleus"}, {"name": "cytosol"}, {"name": "cytoplasm"}, {"name": "cell"}]
    m = build_from_payload(p, {"pmcid": "PMC1"})
    slots = {"nucleus": {"parent": "cytoplasm"}, "cytosol": {"go_id": "GO:0005829", "kind": "lumen", "parent": "cell"}}
    for lo in m.locations:  # the fill step names nucleus's parent "cytoplasm" before cytoplasm's own record is reached
        for attr, v in slots.get(lo.name.value, {}).items():
            setattr(lo, attr, Field(v, Prov(label="db", source="GO", match_type="exact")))
    m.db_layer = {"items": [], "conflicts": [], "refused": [],
                  "suggestions": [sug("cytoplasm", "CAND-CYTOPLASM"), sug("cytosol", "CAND-CYTOSOL")]}
    root = ET.fromstring(X.sbml_text(m).encode())
    comp = [c for c in root.iter(SB + "compartment") if c.get("name") == "cytoplasm"][0]
    cands = [k.text for k in comp.iter(TW + "candidate")]
    assert sorted(cands) == ["\"CAND-CYTOPLASM\"", "\"CAND-CYTOSOL\""] or sorted(c.strip('"') for c in cands) == ["CAND-CYTOPLASM", "CAND-CYTOSOL"]
    blob = ET.tostring(comp, encoding="unicode")
    assert "0005829" in blob  # the second spelling's GO id is written
    assert [k.text for k in comp.iter(TW + "kind")] == ["lumen"]
    assert [k.text for k in comp.iter(TW + "parent")] == ["cell"]  # once
