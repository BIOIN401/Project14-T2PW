"""F2 review 4: quotes of steps merged by OQ-41 (evidence_quotes), link quotes for the regulator and target, the OQ-50 known-place note,
"cell line" is no source for the place "cell", links without a verified quote counted apart."""
from t2pw.vision.checks import source_count as S

PAPER = ("KAPA is converted to DAPA by the enzyme BioA in the cell. FHY3 and FAR1 induce the expression of ALAD1/HEMB1 in leaves. "
         "A. annua cell line was established from leaves. Chlorophyll accumulates inside the cell near the thylakoid.")
TEXT = S.PaperText(PAPER, "user's text toy")
NOWHERE = "this sentence is invented and is nowhere in the paper at all"
KAPA_Q = "KAPA is converted to DAPA by the enzyme BioA in the cell"
LINE_Q = "A. annua cell line was established from leaves"
CELL_Q = "Chlorophyll accumulates inside the cell near the thylakoid"


def _svg(nodes="", steps="", comp="cyt"):
    ns = "".join('<g class="n %s" data-ent="%s" data-comp="%s"><title>%s</title><rect/></g>' % (c, e, comp, t) for c, e, t in nodes)
    return '<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"><g class="nodes">%s%s</g></g></svg>' % (ns, steps)


def _jn(key, name):
    return '<g class="jn reaction" data-p="R1" data-k="%s"><title>%s</title></g>' % (key, name)


def _count(payload, nodes=(), steps="", comp="cyt"):
    payload.setdefault("processes", {}).setdefault("reactions", [])
    payload["processes"].setdefault("transports", [])
    return S.count_pathway("toy", payload, None, {"auto": _svg(nodes, steps, comp)}, TEXT, {})


def _el(p, name):
    return next(e for e in p["elements"] if e["name"] == name)


def test_a_step_merged_by_oq41_is_sourced_by_the_quote_of_its_copy():
    rx = {"name": "KAPA to DAPA (BioA)", "inputs": ["KAPA"], "outputs": ["DAPA"], "evidence": NOWHERE,
          "evidence_quotes": [{"reaction": "KAPA to DAPA (BioA)", "quote": NOWHERE}, {"reaction": "BioA reaction", "quote": KAPA_Q}]}
    p = _count({"entities": {}, "processes": {"reactions": [rx]}}, steps=_jn("rxn_1", rx["name"]))
    e = _el(p, "KAPA to DAPA (BioA)")
    assert e["sourced"] and e["tier"] == 1
    # the copy's quote must still be in the paper: an invented one is no source
    rx2 = {**rx, "evidence_quotes": [{"reaction": "x", "quote": NOWHERE}]}
    assert not _el(_count({"entities": {}, "processes": {"reactions": [rx2]}}, steps=_jn("rxn_1", rx["name"])), rx["name"])["sourced"]


def test_a_merged_transport_copy_quote_and_the_molecule_it_names():
    tr = {"name": "KAPA uptake", "cargo": "KAPA", "evidence": NOWHERE, "evidence_quotes": [{"transport": "copy", "quote": KAPA_Q}]}
    pay = {"entities": {"compounds": [{"name": "KAPA"}]}, "processes": {"transports": [tr]}}
    p = _count(pay, nodes=[("compound", "compound:c1", "KAPA [compound]")], steps=_jn("tr_1", tr["name"]))
    assert _el(p, "KAPA uptake")["sourced"] and _el(p, "KAPA")["sourced"]


def _link_payload(quote):
    return {"entities": {"nucleic_acids": [{"name": "ALAD1/HEMB1"}], "proteins": [{"name": "FHY3"}, {"name": "Other"}]},
            "processes": {"interactions": [{"entity_1": "FHY3", "entity_2": "ALAD1/HEMB1", "name": "FHY3 induces ALAD1/HEMB1", "relationship": "activation", "evidence": quote}]}}


NODES = [("protein", "protein:p1", "FHY3 [protein]"), ("nucleic_acid", "nucleic_acid:n1", "ALAD1/HEMB1 [nucleic_acid]"), ("protein", "protein:p2", "Other [protein]")]


def test_a_link_quote_sources_the_regulator_and_the_target_it_names():
    p = _count(_link_payload("FHY3 and FAR1 induce the expression of ALAD1/HEMB1"), NODES)
    assert _el(p, "FHY3")["sourced"] and _el(p, "ALAD1/HEMB1")["sourced"]
    assert not _el(p, "Other")["sourced"]   # a link elsewhere does not name it
    assert p["links_total"] == 1 and p["links_without_verified_quote"] == 0


def test_a_link_quote_that_does_not_name_the_element_or_is_not_in_the_paper_is_no_source():
    p = _count(_link_payload(CELL_Q), NODES)   # in the paper, names neither
    assert not _el(p, "FHY3")["sourced"] and not _el(p, "ALAD1/HEMB1")["sourced"]
    assert p["links_without_verified_quote"] == 0   # a verified quote about something else is still a verified quote of the link
    q = _count(_link_payload("FHY3 induces the expression of ALAD1/HEMB1 strongly in all tissues"), NODES)   # names both, not in the paper
    assert not _el(q, "FHY3")["sourced"] and q["links_without_verified_quote"] == 1 and q["links_total"] == 1
    assert S.summarise({"toy": q}, "toy")["totals"]["links_without_verified_quote"] == 1


def test_the_known_place_note_on_line_one_is_not_a_second_molecule():
    pay = {"entities": {"compounds": [{"name": "ADH1", "chebi_id": "15377"}]}}
    p = _count(pay, [("protein", "protein:p1", "ADH1 - known place: cytosol (from database) [protein]")])
    assert [e["name"] for e in p["elements"] if e["kind"] == "species"] == ["ADH1"]
    # a drawn name no row has is listed in the findings, so the next wording is seen
    q = _count(pay, [("protein", "protein:p1", "Ghost - some new note [protein]")])
    assert any("Ghost" in f for f in q["findings"])


def test_cell_line_is_no_source_for_the_place_cell():
    for quote, sourced in ((LINE_Q, False), (CELL_Q, True)):
        pay = {"entities": {"cell_types": [{"name": "cell", "evidence": quote}]}}
        p = _count(pay, [("compound", "compound:c1", "x [compound]")], comp="cell")
        assert _el(p, "cell")["sourced"] is sourced, quote


def test_a_cell_line_quote_on_a_state_row_is_no_source_either():
    pay = {"entities": {"cell_types": [{"name": "cell"}]}, "biological_states": [{"name": "s", "cell_type": "cell", "evidence": LINE_Q}]}
    p = _count(pay, [("compound", "compound:c1", "x [compound]")], comp="cell")
    assert _el(p, "cell")["sourced"] is False
