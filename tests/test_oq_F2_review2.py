"""F2 review 2: OQ-50 title notes, bracketed protein names, complexes counted once, empty or broken SBML, rejected protein ids."""
import json

from t2pw.vision.checks import source_count as S

CORE = "http://www.sbml.org/sbml/level3/version2/core"


def _svg(*nodes):
    g = "".join('<g class="n %s" data-ent="%s" data-comp="cyt"><title>%s</title><rect/></g>' % (cls, ent, title) for cls, ent, title in nodes)
    return '<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"><g class="nodes">%s</g></g></svg>' % g


def _species(p):
    return sorted(e["name"] for e in p["elements"] if e["kind"] == "species")


def test_oq50_notes_and_unknown_notes_do_not_make_phantom_nodes():
    payload = {"entities": {"proteins": [{"name": "CPS1", "uniprot": "P31327"}, {"name": "glutamate synthase [NADPH]", "uniprot": "P12345"}, {"name": "X", "uniprot": "Q9Y5P4"}],
                            "compounds": [{"name": "ATP", "chebi_id": "30616"}]}, "processes": {"reactions": [], "transports": []}}
    svg = _svg(("protein", "protein:p1", "CPS1 (same protein as the complex Carbamoyl-phosphate synthase [ammonia], mitochondrial (its one component); drawn as one node)"),
               ("compound", "compound:c1", "ATP (database name: Adenosine triphosphate) [compound]"),
               ("protein", "protein:p2", "glutamate synthase [NADPH]"),
               ("protein", "protein:p3", "X (a note this counter has never seen (even nested))"))
    p = S.count_pathway("toy", payload, None, {"auto": svg}, None, {})
    assert _species(p) == ["ATP", "CPS1", "X", "glutamate synthase [NADPH]"]
    assert all(e["payload_row"] for e in p["elements"] if e["kind"] == "species")
    # a name no row has: the notes are cut by the pattern (so the unknown name is shown as itself, unsourced)
    q = S.count_pathway("toy", payload, None, {"auto": _svg(("protein", "protein:p9", "Ghost (same protein as the complex Y; drawn as one node)"))}, None, {})
    assert _species(q) == ["Ghost"]


def test_a_drawn_complex_and_its_sbml_species_are_one_element():
    payload = {"entities": {"proteins": [{"name": "CES2", "synonyms": ["Cocaine esterase"], "uniprot": "O00748"}],
                            "protein_complexes": [{"name": "Cocaine esterase", "components": [{"name": "CES2", "uniprot": "O00748"}]}]},
               "processes": {"reactions": [], "transports": []}}
    sbml = ('<sbml xmlns="%s" xmlns:t2pw="urn:t2pw:clean-model:1" level="3" version="2"><model id="m"><listOfCompartments><compartment id="c" name="cyt"/></listOfCompartments>'
            '<listOfSpecies><species id="s_1" name="Cocaine esterase" compartment="c"><annotation><t2pw:info><t2pw:entity entityId="e_1" kind="complex" label="paper"/>'
            '</t2pw:info></annotation></species></listOfSpecies></model></sbml>' % CORE)
    p = S.count_pathway("toy", payload, sbml, {"auto": _svg(("complex", "protein_complex:pc_1", "Cocaine esterase"))}, None, {})
    assert _species(p) == ["Cocaine esterase"] and p["elements_by_kind"]["species"]["total"] == 1


def test_rejected_protein_id_left_on_the_row_is_not_verified():
    row = {"name": "eNOS", "uniprot": "P29474", "mapping_meta": {"rejected_mapped_ids": {"uniprot": "P29474"}}}
    assert [s["verified"] for s in S.db_sources(row, "protein")] == [False]
    assert [s["verified"] for s in S.db_sources({"name": "eNOS", "uniprot": "P29474"}, "protein")] == [True]
    assert S.has_id([row], "protein")["verified"]["uniprot"] is False


def test_the_real_guard_refuses_the_real_pi_row():
    # urea_cycle: PathBank 629 is Pentacarboxylporphyrin I, matched on the short name "PI" only; the repo guard refuses it (not replaced here)
    pi = {"name": "Pi", "pathbank_compound_id": 629,
          "mapping_meta": {"candidates": [{"pathbank_compound_id": 629, "name": "Pentacarboxylporphyrin I", "short_name": "PI", "score": 1.0}]}}
    assert S.db_sources(pi, "compound") == []
    assert [x["db"] for x in S.db_sources({"name": "Phosphate", "pathbank_compound_id": 1104}, "compound")] == ["pathbank_compound"]


def _pathway(d, sbml):
    d.mkdir(parents=True)
    (d / "final_payload.json").write_text(json.dumps({"entities": {"compounds": [{"name": "alpha", "chebi_id": "15377"}]}, "processes": {"reactions": [], "transports": []}}), encoding="utf-8")
    (d / "auto.svg").write_text(_svg(("compound", "compound:c1", "alpha [compound]")), encoding="utf-8")
    if sbml is not None:
        (d / "served.sbml").write_text(sbml, encoding="utf-8")


def test_an_empty_cut_off_or_speciesless_sbml_is_missing_and_does_not_stop_the_run(tmp_path):
    run = tmp_path / "run"
    good = ('<sbml xmlns="%s" xmlns:t2pw="urn:t2pw:clean-model:1" level="3" version="2"><model id="m"><listOfCompartments><compartment id="c" name="cyt"/></listOfCompartments>'
            '<listOfSpecies><species id="s_1" name="alpha" compartment="c"/></listOfSpecies></model></sbml>' % CORE)
    _pathway(run / "good", good)
    _pathway(run / "empty", "")
    _pathway(run / "cut", good[: len(good) // 2])
    _pathway(run / "nospecies", '<sbml xmlns="%s" level="3" version="2"><model id="m"/></sbml>' % CORE)
    _pathway(run / "nomodel", '<sbml xmlns="%s" level="3" version="2"/>' % CORE)
    ps = S.run_folder(run, {}, {}, None, ("auto",))
    assert not ps["good"]["missing"]
    for n in ("empty", "cut", "nospecies", "nomodel"):
        assert ps[n]["missing"] and "served.sbml" in ps[n]["missing"][0], n
    rep = {**S.summarise(ps, "r"), "pathways": ps}
    assert rep["criteria"]["A2"]["pass"] is False and rep["criteria"]["A3"]["pass"] is False and len(rep["incomplete"]) == 4
    assert "INCOMPLETE" in S.markdown(rep)


def test_a_drawing_with_no_node_is_missing(tmp_path):
    run = tmp_path / "run"
    _pathway(run / "toy", None)
    (run / "toy" / "auto.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"/></svg>', encoding="utf-8")
    (run / "toy" / "served.sbml").write_text('<sbml xmlns="%s" level="3" version="2"><model id="m"><listOfSpecies><species id="s" name="alpha"/></listOfSpecies></model></sbml>' % CORE, encoding="utf-8")
    ps = S.run_folder(run, {}, {}, None, ("auto",))
    assert ps["toy"]["missing"] == ["unreadable auto.svg"]
    assert S.summarise(ps, "r")["criteria"]["A3"]["pass"] is False


def test_a_name_ending_in_its_own_parenthesis_is_not_cut_to_a_shorter_name():
    # review 3: "Kdo-lipid A (LpxL product) [Compound]" went to the row "Kdo-lipid A"; the second molecule has no id and its node no mark
    payload = {"entities": {"compounds": [{"name": "Kdo-lipid A", "chebi_id": "58603"}, {"name": "Kdo-lipid A (LpxL product)"}]},
               "processes": {"reactions": [], "transports": []}}
    svg = _svg(("compound", "compound:c1", "Kdo-lipid A [Compound]"), ("compound", "compound:c2", "Kdo-lipid A (LpxL product) [Compound]"))
    p = S.count_pathway("toy", payload, None, {"auto": svg}, None, {})
    assert _species(p) == ["Kdo-lipid A", "Kdo-lipid A (LpxL product)"]
    second = next(e for e in p["elements"] if e["name"] == "Kdo-lipid A (LpxL product)")
    assert second["flagged_drawing"] is False and p["no_id_flagged_drawing"] == {"unflagged": 1}   # drawn, no mark: A3 must fail
    assert S.summarise({"toy": p}, "toy")["criteria"]["A3"]["pass_drawing"] is False


def test_a_name_drawn_twice_is_flagged_only_if_every_node_is():
    payload = {"entities": {"compounds": [{"name": "alpha"}]}, "processes": {"reactions": [], "transports": []}}
    for order in ((" noid", ""), ("", " noid")):
        svg = _svg(("compound" + order[0], "compound:c1", "alpha [compound]"), ("compound" + order[1], "compound:c1", "alpha [compound]"))
        p = S.count_pathway("toy", payload, None, {"auto": svg}, None, {})
        assert p["no_id_flagged_drawing"] == {"unflagged": 1}, order
