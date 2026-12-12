"""F2: source and id counter. A small synthetic run folder with one sourced element of each tier, a label with no record, an
element only in the SVG, and a protein without UniProt that is flagged and one that is not."""
import json

from t2pw.vision.checks import source_count as S

PAPER = ("Alpha is made from water in a long sentence that the paper really states. Theta protein binds the membrane and "
         "acts on beta. Iota protein also acts here. The reaction converts alpha to beta by enzyme rule one. cytoplasm.")
OTHER = "A second paper states that delta is formed from alpha in a sentence found only here."
CORE = "http://www.sbml.org/sbml/level3/version2/core"


def _lin(origin, sources=(), stage="x"):
    return {"stage": stage, "origin": origin, "support": "direct", "sources": list(sources)}


def _payload():
    return {
        "entities": {
            "compounds": [
                {"name": "alpha", "evidence": "Alpha is made from water in a long sentence that the paper really states",
                 "provenance_lineage": [_lin("paper_stated")]},                                                       # tier 1: own quote
                {"name": "kappa", "chebi_id": "15377", "mapping_meta": {"source": "db"}, "provenance_lineage": [_lin("paper_stated")]},  # tier 2
                {"name": "beta", "provenance_lineage": [_lin("paper_stated")]},
                {"name": "delta", "evidence": "A second paper states that delta is formed from alpha in a sentence found only here",
                 "provenance_lineage": [_lin("rag_literature", [{"source_id": "99999", "source_type": "pmid"}])]},     # tier 4
                {"name": "epsilon", "provenance_lineage": [_lin("rule", [{"source_type": "named_rule", "source_id": "water is a solvent"}])]},  # tier 5
                {"name": "zeta", "provenance_lineage": [_lin("paper_stated")]},  # a label (paper) and nothing behind it
            ],
            "proteins": [
                {"name": "GammaP", "uniprot": "P12345", "mapping_meta": {"source": "api"}, "provenance_lineage": [_lin("database_grounded")]},  # tier 3
                {"name": "ThetaP", "evidence": "Theta protein binds the membrane and acts on beta", "provenance_lineage": [_lin("paper_stated")]},
                {"name": "IotaP", "evidence": "Iota protein also acts here", "provenance_lineage": [_lin("paper_stated")]},
            ],
            "subcellular_locations": [{"name": "cytoplasm", "evidence": "Alpha is made from water in a long sentence that the paper really states"}],
        },
        "processes": {"reactions": [
            {"name": "alpha to beta", "inputs": ["alpha"], "outputs": ["beta"], "evidence": "The reaction converts alpha to beta by enzyme rule one",
             "completion": {"rhea_id": "RHEA:12345"}},
            {"name": "beta to zeta", "inputs": ["beta"], "outputs": ["zeta"], "evidence": "this quote is not in the paper at all, it is invented"},
        ], "transports": []},
        "biological_states": [],
        "final_payload_pathway": {"pmid": {"value": "424242"}},
    }


def _sbml():
    sp = ""
    for i, (n, kind, note) in enumerate([("alpha", "compound", ""), ("beta", "compound", ""), ("zeta", "compound", ""), ("ThetaP", "protein", "no UniProt identifier"),
                                         ("IotaP", "protein", ""), ("GammaP", "protein", ""), ("delta", "compound", ""), ("epsilon", "compound", ""), ("kappa", "compound", "")], 1):
        sp += ('<species id="s_%d" name="%s" compartment="c_cyt"><notes><body xmlns="http://www.w3.org/1999/xhtml"><p>%s</p></body></notes>'
               '<annotation><t2pw:info><t2pw:entity entityId="e_%d" kind="%s" label="paper"/></t2pw:info></annotation></species>' % (i, n, note, i, kind))
    rx = ""
    for i, (n, a, b) in enumerate([("alpha to beta", 1, 2), ("beta to zeta", 2, 3)], 1):
        rx += ('<reaction id="r_%d" name="%s" reversible="false"><listOfReactants><speciesReference species="s_%d"/></listOfReactants>'
               '<listOfProducts><speciesReference species="s_%d"/></listOfProducts></reaction>' % (i, n, a, b))
    return ('<?xml version="1.0"?><sbml xmlns="%s" xmlns:t2pw="urn:t2pw:clean-model:1" level="3" version="2"><model id="m">'
            '<listOfCompartments><compartment id="c_cyt" name="cytoplasm"/><compartment id="c_nowhere" name="nowhere"/></listOfCompartments>'
            '<listOfSpecies>%s</listOfSpecies><listOfReactions>%s</listOfReactions></model></sbml>' % (CORE, sp, rx))


def _svg():
    def node(name, kind, ent, cls=""):
        return '<g class="n %s%s" data-ent="%s" data-comp="cytoplasm" data-p="R1"><title>%s [%s]</title><rect/></g>' % (kind, cls, ent, name, kind)
    nodes = (node("alpha", "compound", "compound:c1") + node("beta", "compound", "compound:c2") + node("zeta", "compound", "compound:c3")
             + node("ThetaP", "protein", "protein:p1", " noid") + node("IotaP", "protein", "protein:p2") + node("GammaP", "protein", "protein:p3")
             + node("delta", "compound", "compound:c4") + node("epsilon", "compound", "compound:c5") + node("kappa", "compound", "compound:c6") + node("etaOnlyInSvg", "compound", "compound:c9"))
    jn = ('<g class="jn reaction" data-p="R1" data-k="rxn_1"><title>alpha to beta</title></g>'
          '<g class="jn reaction" data-p="R2" data-k="rxn_2"><title>beta to zeta</title></g>')
    return '<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"><g class="nodes">%s%s</g></g></svg>' % (nodes, jn)


def _run(tmp_path):
    run = tmp_path / "run"
    pw = run / "toy"
    pw.mkdir(parents=True)
    (pw / "final_payload.json").write_text(json.dumps(_payload()), encoding="utf-8")
    (pw / "served.sbml").write_text(_sbml(), encoding="utf-8")
    (pw / "auto.svg").write_text(_svg(), encoding="utf-8")
    paper = tmp_path / "paper.txt"
    paper.write_text(PAPER, encoding="utf-8")
    texts = tmp_path / "texts"
    texts.mkdir()
    (texts / "99999.txt").write_text(OTHER, encoding="utf-8")
    return S.run_folder(run, {"toy": str(paper)}, {}, texts, ("auto",))["toy"]


def _el(p, name):
    return next(e for e in p["elements"] if e["name"] == name)


def test_tiers_labels_svg_only_and_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "RULE_NAMES", frozenset({"water is a solvent"}))  # review 1: tier 5 needs a name from the written list
    p = _run(tmp_path)
    # one sourced element of each tier
    assert [_el(p, n)["tier"] for n in ("alpha", "kappa", "GammaP", "delta", "epsilon")] == [1, 2, 3, 4, 5]
    assert _el(p, "alpha to beta")["tier"] == 1               # a verified quote (1) and a Rhea record (3): the best tier wins
    assert {s["db"] for s in _el(p, "alpha to beta")["sources"] if s["type"] == "db"} == {"rhea"}
    assert _el(p, "beta to zeta")["sourced"] is False           # invented quote: not found in the paper
    only = _el(p, "etaOnlyInSvg")
    assert not only["sourced"] and only["payload_row"] is None and only["seen_in"] == ["svg:auto"]
    assert not _el(p, "nowhere")["sourced"] and _el(p, "nowhere")["payload_row"] is None   # an SBML-only compartment
    assert _el(p, "cytoplasm")["sourced"]                       # own quote found in the paper
    # no UniProt: ThetaP flagged in both, IotaP in neither; GammaP has one
    assert sorted(p["proteins_no_uniprot"]) == ["IotaP", "ThetaP"]
    assert (_el(p, "ThetaP")["flagged_drawing"], _el(p, "ThetaP")["flagged_sbml"]) == (True, True)
    assert (_el(p, "IotaP")["flagged_drawing"], _el(p, "IotaP")["flagged_sbml"]) == (False, False)
    # no-id items: a compound without ChEBI (alpha, zeta, delta, epsilon, beta, etaOnlyInSvg) or a protein without UniProt (ThetaP flagged, IotaP not)
    assert p["no_id_flagged_drawing"] == {"flagged": 1, "unflagged": 7} and p["no_id_flagged_sbml"] == {"flagged": 1, "unflagged": 6, "not_in_sbml": 1}
    assert p["elements_by_tier"] == {"1": 6, "2": 1, "3": 1, "4": 1, "5": 1, "6": 4}
    assert p["unsourced_count"] == 4 and p["unsourced_not_in_payload"] == 2


def test_label_only_is_unsourced_and_totals(tmp_path):
    p = _run(tmp_path)
    assert not _el(p, "zeta")["sourced"]                      # label "paper" and nothing behind it; the only step quote naming it is invented
    names = {u["name"] for u in p["unsourced"]}
    assert {"zeta", "etaOnlyInSvg", "nowhere", "beta to zeta"} <= names
    assert "alpha" not in names and "GammaP" not in names
    rep = S.summarise({"toy": p}, "toy")
    assert rep["criteria"]["A2"]["pass"] is False and rep["criteria"]["A3"]["pass"] is False
    assert rep["totals"]["proteins_no_uniprot"] == 2
    assert "| toy |" in S.markdown({**rep, "pathways": {"toy": p}})


def test_quote_adapter_short_and_missing():
    t = S.PaperText(PAPER, "paper")
    assert S.quote_status("Alpha is made from water in a long sentence that the paper really states", t) == "verbatim"
    assert S.quote_status("cytoplasm", t) == "short"          # found, but under 20 characters: not a source
    assert S.quote_status("something the paper never says anywhere", t) == "no"
    assert S.quote_status("", t) == "none" and S.quote_status("x" * 30, None) == "none"
    assert S._valid("chebi", "CHEBI:15377") == "CHEBI:15377" and S._valid("uniprot", "Unknown") is None and S._valid("madeup", "1") is None
