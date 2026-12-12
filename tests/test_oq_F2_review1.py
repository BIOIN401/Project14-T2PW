"""F2 review 1: multi-line node titles, ids the pipeline rejected, missing outputs must not pass, zero ids, tier 5 names."""
import json

from t2pw.vision.checks import source_count as S

CORE = "http://www.sbml.org/sbml/level3/version2/core"


def _lin(origin, sources=()):
    return {"stage": "x", "origin": origin, "support": "direct", "sources": list(sources)}


# ---- 1. OQ-60 titles run over several lines
def test_node_name_is_the_first_line_without_fold_notes():
    n = S._node_name
    assert n("ADH1\ndatabase name: Alcohol dehydrogenase 1\ngene: ADH1") == ("ADH1", "")
    assert n("H+\nadded from Rhea (RHEA:32883), not stated in the paper [compound]") == ("H+", "compound")
    assert n("AaDHAADH\ninferred: from the step [protein]") == ("AaDHAADH", "protein")
    assert n("L-serine (same compound as serine (shared chebi 17115); drawn as one node) [compound]") == ("L-serine", "compound")
    assert n("ATP (3 rows in data share this name; rows with different ids drawn as one node) [compound]") == ("ATP", "compound")
    assert n("mystery (name not in the entity list) [compound]") == ("mystery", "compound")
    assert n("irinotecan (CPT-11) [compound]") == ("irinotecan (CPT-11)", "compound")   # a parenthesis of the name itself stays
    assert n("SN-38 [compound]") == ("SN-38", "compound")


def test_a_multiline_drawn_node_is_the_payload_element_not_a_phantom():
    payload = {"entities": {"compounds": [{"name": "alpha", "chebi_id": "15377", "mapped_ids": {"chebi": "15377"}}]}, "processes": {"reactions": [], "transports": []}}
    svg = ('<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"><g class="nodes"><g class="n compound" data-ent="compound:c1" data-comp="x">'
           '<title>alpha\nadded from Rhea (RHEA:1), not stated in the paper [compound]</title><rect/></g></g></g></svg>')
    p = S.count_pathway("toy", payload, None, {"auto": svg}, None, {})
    sp = [e for e in p["elements"] if e["kind"] == "species"]
    assert [e["name"] for e in sp] == ["alpha"] and sp[0]["payload_row"] == "compounds/0" and sp[0]["sourced"]


# ---- 2. an id the pipeline rejected is not a source
def test_a_lineage_id_the_row_does_not_carry_is_not_a_source():
    rejected = {"name": "dimethylallyl pyrophosphate", "db_status": "identity_refused_review_required",
                "mapping_meta": {"rejected_mapped_ids": {"kegg": "C00235"}},
                "provenance_lineage": [_lin("database_grounded", [{"source_type": "kegg", "source_id": "C00235"}])]}
    assert S.db_sources(rejected, "compound") == []
    carried = {"name": "x", "mapped_ids": {"kegg": "C00235"}, "provenance_lineage": [_lin("database_grounded", [{"source_type": "kegg", "source_id": "C00235"}])]}
    assert {s["db"] for s in S.db_sources(carried, "compound")} == {"kegg"}
    # a protein: the same rule
    assert S.db_sources({"name": "P", "provenance_lineage": [_lin("database_grounded", [{"source_type": "uniprot", "source_id": "P12345"}])]}, "protein") == []
    assert S.db_sources({"name": "P", "uniprot": "P12345", "provenance_lineage": [_lin("database_grounded", [{"source_type": "uniprot", "source_id": "P12345"}])]}, "protein")


def test_the_compound_id_guard_decides_which_row_ids_count(monkeypatch):
    row = {"name": "Pi", "pathbank_compound_id": 629, "mapped_ids": {"pathbank_compound_id": "629", "chebi": "18367"}}
    assert {(s["db"]) for s in S.db_sources(row, "compound")} == {"pathbank_compound", "chebi"}      # the real guard lets a plain row through
    monkeypatch.setattr(S, "_guarded_ids", lambda r: {("chebi", "18367")})                           # the guard refused the PathBank id
    assert {(s["db"]) for s in S.db_sources(row, "compound")} == {"chebi"}
    monkeypatch.setattr(S, "_guarded_ids", lambda r: set())                                          # nothing grounded: no database source at all
    assert S.db_sources(row, "compound") == []
    assert S.db_sources(row, "protein")                                                              # the guard is for compounds only


def test_zero_ids_are_no_id():
    for db, v in (("chebi", "CHEBI:0"), ("chebi", "0"), ("chebi", "00"), ("rhea", "RHEA:0"), ("pubchem", "000")):
        assert S._valid(db, v) is None, (db, v)
    assert S._valid("chebi", "CHEBI:15377") == "CHEBI:15377" and S._valid("rhea", "RHEA:10") == "RHEA:10"
    assert not S.has_id([{"name": "x", "chebi_id": "CHEBI:0"}], "compound")["chebi"]


# ---- 3. tier 5 names a rule from the written list
def test_tier_5_needs_a_name_from_the_list(monkeypatch):
    row = {"name": "x", "provenance_lineage": [_lin("rule", [{"source_type": "named_rule", "source_id": "because the model says so"}])]}
    assert S.db_sources(row, "compound") == []
    monkeypatch.setattr(S, "RULE_NAMES", frozenset({"water is a solvent"}))
    assert S.db_sources(row, "compound") == []
    row["provenance_lineage"][0]["sources"][0]["source_id"] = "Water is a solvent"
    assert [s["tier"] for s in S.db_sources(row, "compound")] == [5]


# ---- 4. missing outputs never pass
def _pathway(d, payload=True, sbml=False, svg=False):
    d.mkdir(parents=True)
    if payload:
        (d / "final_payload.json").write_text(json.dumps({"entities": {"compounds": []}, "processes": {"reactions": [], "transports": []}}), encoding="utf-8")
    if sbml:
        (d / "served.sbml").write_text('<sbml xmlns="%s" level="3" version="2"><model id="m"/></sbml>' % CORE, encoding="utf-8")
    if svg:
        (d / "auto.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"/></svg>', encoding="utf-8")


def _report(run):
    ps = S.run_folder(run, {}, {}, None, ("auto",))
    rep = {**S.summarise(ps, "r"), "pathways": ps}
    return ps, rep


def test_a_folder_with_only_error_txt_is_listed_and_fails(tmp_path):
    run = tmp_path / "run"
    (run / "biotin").mkdir(parents=True)
    (run / "biotin" / "error.txt").write_text("Traceback\nTypeError: unhashable type: 'list'\n", encoding="utf-8")
    ps, rep = _report(run)
    assert ps["biotin"]["incomplete"] and ps["biotin"]["missing"] == ["final_payload.json", "served.sbml", "svg"] and "unhashable" in ps["biotin"]["error"]
    assert rep["criteria"]["A2"]["pass"] is False and rep["criteria"]["A3"]["pass"] is False and rep["incomplete"][0]["pathway"] == "biotin"
    md = S.markdown(rep)
    assert "INCOMPLETE" in md and "biotin" in md and "unhashable" in md
    assert json.dumps(rep)


def test_a_payload_without_sbml_and_svg_counts_zero_and_fails(tmp_path):
    run = tmp_path / "run"
    _pathway(run / "toy")
    ps, rep = _report(run)
    assert ps["toy"]["missing"] == ["served.sbml", "svg"]
    assert rep["totals"]["elements"] == 0 and rep["criteria"]["A2"]["pass"] is False and rep["criteria"]["A3"]["pass_sbml"] is False and rep["criteria"]["A3"]["pass_drawing"] is False


def test_an_empty_run_folder_and_a_zero_element_run_fail(tmp_path):
    (tmp_path / "empty").mkdir()
    _, rep = _report(tmp_path / "empty")
    assert rep["totals"].get("elements", 0) == 0 and rep["criteria"]["A2"]["pass"] is False and rep["criteria"]["A3"]["pass"] is False
    assert "NOTHING COUNTED" in S.markdown(rep)
    _pathway(tmp_path / "full" / "toy", sbml=True, svg=True)        # complete but 0 elements: still no pass
    _, rep = _report(tmp_path / "full")
    assert rep["totals"]["elements"] == 0 and rep["criteria"]["A2"]["pass"] is False and rep["criteria"]["A3"]["pass"] is False
