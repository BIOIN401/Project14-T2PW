"""VIS-37 phase 1a: the drawing model built from the kept payload, and a PWML refusal that blocks no other format."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2pw.vision import diagram, generate as G
from t2pw.vision.drawing_model import DIFFERENT_IDS, from_payload
from t2pw.vision.payload import build_big_payload
from t2pw.vision.view import DEFAULT

FIX = Path(__file__).parent / "data" / "vision" / "generate" / "run39_final_mapped.json"
OPTS = {"strict_db": True, "export_mode": "pathwhiz"}


def payload(**over):
    """A small payload with NO ids on any row: nothing the PWML exporter would accept, everything a drawing needs."""
    p = {"entities": {"compounds": [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}],
                      "proteins": [{"name": "EnzA"}], "protein_complexes": [{"name": "EnzA complex"}],
                      "subcellular_locations": [{"name": "cytoplasm"}, {"name": "extracellular"}]},
         "biological_states": [{"name": "cyto state", "subcellular_location": "cytoplasm"},
                               {"name": "outside", "subcellular_location": "extracellular", "aliases": ["the outside"]}],
         "processes": {"reactions": [{"name": "alpha to beta", "inputs": ["alpha"], "outputs": ["beta"],
                                      "enzymes": [{"entity": "EnzA complex", "entity_type": "protein_complex"}],
                                      "biological_state": "cyto state"}],
                       "transports": [{"name": "beta out", "cargo": "beta", "from_biological_state": "cyto state",
                                       "to_biological_state": "the outside"}], "interactions": []}}
    p.update(over)
    return p


def test_id_less_compounds_draw_and_selfcheck():
    dm, rep = from_payload(payload(), "A pathway")
    assert [e["key"] for e in dm["entities"]["compounds"]] == ["cmp_1", "cmp_2", "cmp_3"]
    assert dm["pathway"]["name"] == "A pathway" and rep["merged_named_rows"] == [] and rep["unresolved_names"] == []
    r = dm["processes"]["reactions"][0]
    assert r["left"] == [{"entity_type": "compound", "entity_key": "cmp_1"}] and r["enzymes"][0]["entity_key"] == "pc_1"
    assert r["payload_index"] == 0
    t = dm["processes"]["transports"][0]["transport_elements"][0]  # "the outside" is a state alias
    assert (t["left_biological_state_key"], t["right_biological_state_key"]) == ("bs_1", "bs_2")
    svg = diagram.render_svg(dm)
    assert svg.lstrip().startswith("<svg") and diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}


def test_alias_resolution_by_name_then_alias():
    p = payload()
    p["entities"]["compounds"][0]["synonyms"] = ["a-synonym"]
    p["processes"]["reactions"][0]["inputs"] = ["A-Synonym"]
    dm, rep = from_payload(p, "x")
    assert dm["processes"]["reactions"][0]["left"][0]["entity_key"] == "cmp_1" and rep["unresolved_names"] == []


def test_same_name_rows_fold_into_one_node_with_a_note_and_a_report_entry():
    p = payload()
    p["entities"]["compounds"].append({"name": "Alpha", "mapped_ids": {}})  # same name once normalised, no ids
    dm, rep = from_payload(p, "x")
    assert [e["name"] for e in dm["entities"]["compounds"]] == ["alpha", "beta", "gamma"]
    (fold,) = rep["merged_named_rows"]
    assert fold["kept"] == "/entities/compounds/0" and fold["folded"] == ["/entities/compounds/3"] and fold["different_ids"] is False
    assert dm["entities"]["compounds"][0]["fold_note"] == "2 rows in data share this name"
    svg = diagram.render_svg(dm)
    assert "alpha (2 rows in data share this name)" in svg and diagram.selfcheck(dm, svg)["ok"]
    assert DIFFERENT_IDS not in svg


def test_same_name_rows_with_different_ids_say_so_explicitly():
    p = payload()
    p["entities"]["compounds"][0]["db_id"] = 111
    p["entities"]["compounds"].append({"name": "ALPHA", "db_id": 222})
    dm, rep = from_payload(p, "x")
    (fold,) = rep["merged_named_rows"]
    assert fold["different_ids"] is True and DIFFERENT_IDS in fold["note"]
    assert DIFFERENT_IDS in dm["entities"]["compounds"][0]["fold_note"]
    assert DIFFERENT_IDS in diagram.render_svg(dm)
    p["entities"]["compounds"][3]["db_id"] = 111  # the same id twice is a fold, not a conflict
    assert from_payload(p, "x")[1]["merged_named_rows"][0]["different_ids"] is False


def test_unknown_names_are_listed_not_dropped_and_missing_states_default():
    p = payload()
    p["processes"]["reactions"][0]["outputs"] = ["betta"]  # a typo no entity carries
    p["processes"]["reactions"][0]["biological_state"] = "no such state"
    dm, rep = from_payload(p, "x")
    assert [u["name"] for u in rep["unresolved_names"]] == ["betta"] and rep["states_defaulted"] == ["no such state"]
    assert dm["processes"]["reactions"][0]["right"] and diagram.selfcheck(dm, diagram.render_svg(dm))["ok"]


def test_a_payload_with_no_states_draws_in_an_auto_state():
    p = payload()
    p.pop("biological_states")
    p["processes"].pop("transports")
    dm, _ = from_payload(p, "x")
    assert [s["name"] for s in dm["biological_states"]] == ["__auto_state__"]
    assert diagram.selfcheck(dm, diagram.render_svg(dm))["ok"]


# -- generate(): a refused PWML export blocks only PWML ---------------------------------------------------

@pytest.fixture(autouse=True)
def _fresh_memo():
    G._MEMO.clear()
    G._KEPT.clear()
    yield
    G._MEMO.clear()
    G._KEPT.clear()


def big():
    return build_big_payload(json.loads(FIX.read_text(encoding="utf-8")))


def gen(b, fmt, **kw):
    return G.generate(b, DEFAULT, fmt, export=OPTS, **kw)


def test_refused_pwml_leaves_every_other_format_intact(monkeypatch):
    b = big()
    ok = {f: gen(b, f) for f in G.FORMATS}  # PWML exports for this fixture: the reference bytes
    G._MEMO.clear()
    monkeypatch.setattr(G, "_export_pwml", lambda v, o: (None, {}, "PWML_IR_DUPLICATE_NAMED_ROW: refused"))
    with pytest.raises(G.GenerateError, match="PWML_IR_DUPLICATE_NAMED_ROW"):
        gen(b, "pwml")
    for f in ("sbml", "kgml", "json"):
        assert gen(b, f) == ok[f], f  # built from the kept payload alone, so the same bytes
    assert b"<sbgn" in gen(b, "sbgn")
    svg, html = gen(b, "svg"), gen(b, "html")
    assert svg.lstrip().startswith(b"<svg") and b"<html" in html
    assert b'<metadata id="t2pw-drawing">' in svg and b'<metadata id="t2pw-drawing">' in html
    assert b'"drawing_source": "payload"' in svg
    assert b"PWML" not in svg and b"PWML" not in html, "no PWML wording in the drawing, its legend or its metadata"


@pytest.mark.parametrize("error", [
    "quarantine boundary refused the view: nothing",
    "quarantine decision controls changed between the run and this export",
    "PWML export stopped by validation-only pre-export Stage 3 revalidation: gate failed",
    "Pre-freeze canonicalization failed: x",
    "the review step that unlocks PWML export was not reached",
    "boom: unexpected exception text",
])
def test_a_refusal_that_is_not_the_pwml_exporter_alone_gives_no_format(monkeypatch, error):
    monkeypatch.setattr(G, "_export_pwml", lambda v, o: (None, {}, error))
    b = big()
    for f in ("pwml", "sbml", "kgml", "sbgn", "svg", "html"):
        with pytest.raises(G.GenerateError):
            gen(b, f)
    assert json.loads(gen(b, "json"))


@pytest.mark.parametrize("error", ["PWML_IR_DUPLICATE_NAMED_ROW: 2 rows", "PWML IR validation failed.",
                                   "PWML required-field gate failed: protein without a name",  # F6: judges the PWML file only
                                   "PWML export stopped by the quarantine boundary: nothing",  # F6: strict-db decision; generate re-checks non-strict
                                   "PWML export failed: PWML IR validation failed before serialization: x"])
def test_a_pwml_ir_refusal_is_the_exporter_alone(monkeypatch, error):
    from t2pw.vision.refusal import pwml_only_refusal
    assert pwml_only_refusal(error)
    monkeypatch.setattr(G, "_export_pwml", lambda v, o: (None, {}, error))
    b = big()
    for f in ("sbml", "kgml", "sbgn", "svg", "html"):
        assert gen(b, f), f


def test_the_predicate_rejects_everything_else_at_the_pwml_stage():
    from t2pw.vision.refusal import pwml_only_refusal, pwml_only_result
    for m in ("", None, "PWML export failed: quarantine decision controls changed", "PWML export failed: Hard-gate validation failed",
              "PWML export failed: Pre-freeze canonicalization failed: PWML_IR"):
        assert not pwml_only_refusal(m), m
    res = {"status": "fail", "stage": "pwml_export", "message": "PWML export failed: PWML_IR_DUPLICATE_NAMED_ROW: x"}
    assert pwml_only_result(res)
    assert not pwml_only_result(dict(res, stage="extraction")) and not pwml_only_result(dict(res, status="pass"))
    assert not pwml_only_result(dict(res, message="PWML export failed: stopped by validation-only pre-export Stage 3 revalidation"))


def test_a_folded_rows_synonym_resolves_a_name_and_an_enzyme_that_is_a_compound_is_reported():
    p = payload()
    p["entities"]["compounds"].append({"name": "ALPHA", "synonyms": ["alfa"]})  # folds into "alpha"
    p["processes"]["reactions"][0]["inputs"] = ["alfa"]
    p["processes"]["reactions"][0]["enzymes"] = [{"entity": "beta"}]  # a compound named as the enzyme
    p["processes"]["transports"][0]["transporters"] = [{"name": "gamma"}]
    dm, rep = from_payload(p, "x")
    assert rep["unresolved_names"] == [] and dm["processes"]["reactions"][0]["left"][0]["entity_key"] == "cmp_1"
    assert dm["processes"]["reactions"][0]["enzymes"] == []
    # OQ-50: transports are resolved before reactions (a step's place can come from a transport's sides), so the report lists the
    # transporter first; the content is unchanged (was: [("enzyme", "beta"), ("transporter", "gamma")])
    assert sorted((a["role"], a["name"]) for a in rep["actors_not_proteins"]) == [("enzyme", "beta"), ("transporter", "gamma")]


def test_exported_pwml_draws_from_the_payload_too_the_ir_is_never_the_drawing_source(monkeypatch):
    """VIS-37 phase 1b: one drawing source. Even when PWML exported, svg and html come from the payload adapter."""
    b = big()
    assert gen(b, "pwml")  # PWML exported
    seen = []
    real = G._drawing
    monkeypatch.setattr(G, "_drawing", lambda *a: seen.append(a[1]) or real(*a))
    svg = gen(b, "svg")
    gen(b, "html")
    assert seen == ["svg", "html"] and svg.lstrip().startswith(b"<svg") and b"t2pw-drawing" in svg


@pytest.mark.parametrize("dup,different", [({"mapped_ids": {}}, False), ({"db_id": 222222}, True)])
def test_a_real_pwml_refusal_on_a_duplicate_row_still_builds_the_rest(dup, different):
    """The biotin case: two rows of one name make the PWML exporter refuse; every other format is still built."""
    raw = json.loads(FIX.read_text(encoding="utf-8"))
    raw["entities"]["compounds"][0]["db_id"] = 111111
    raw["entities"]["compounds"].append(dict(dup, name=raw["entities"]["compounds"][0]["name"]))
    b = build_big_payload(raw)
    with pytest.raises(G.GenerateError, match="PWML_IR_DUPLICATE_NAMED_ROW"):
        gen(b, "pwml")
    svg = gen(b, "svg")
    assert b"rows in data share this name" in svg and (DIFFERENT_IDS.encode() in svg) is different
    for f in ("sbml", "kgml", "sbgn", "html"):
        assert gen(b, f)


def test_quarantine_refusal_of_the_whole_view_still_raises_for_every_format_but_json(monkeypatch):
    b = big()

    def refuse(v, o, offline=True):
        raise G.GenerateError("quarantine boundary refused the view: nothing")

    monkeypatch.setattr(G, "_kept", refuse)
    monkeypatch.setattr(G, "_kept_pwml", refuse)  # F6: the strict-db stop is PWML-only, so the payload's own (non-strict) quarantine is what refuses
    monkeypatch.setattr(G, "_export_pwml", lambda v, o: (None, {}, "PWML export stopped by the quarantine boundary: nothing"))
    for f in ("pwml", "sbml", "kgml", "sbgn", "svg", "html"):
        with pytest.raises(G.GenerateError):
            gen(b, f)
    assert json.loads(gen(b, "json"))


def test_serve_remembers_per_format_refusals(tmp_path, monkeypatch):
    from t2pw.vision import serve, payload as P
    monkeypatch.setattr(serve, "_import_loaders", lambda: None)
    monkeypatch.setattr(P, "big_from_run", lambda d: {})

    def gen_(big_, spec, fmt, **kw):
        if fmt == "pwml":
            raise G.GenerateError("PWML_IR_DUPLICATE_NAMED_ROW: 2 rows share a name")
        return b"x"

    monkeypatch.setattr(G, "generate", gen_)
    run, out = tmp_path / "run", tmp_path / "out"
    run.mkdir()
    out.mkdir()
    assert serve._child(str(run), "default", str(out)) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(["default.%s" % f for f in serve.PUBLIC_FORMATS if f != "pwml"]
                                                           + ["default.pwml.refused"])
    cache = serve.cache_dir(run)
    cache.mkdir(parents=True)
    for p in out.iterdir():
        (cache / p.name).write_bytes(p.read_bytes())
    with pytest.raises(serve.Refused, match="PWML_IR_DUPLICATE_NAMED_ROW"):
        serve.run_generate(run, "default", "pwml")
    assert serve.run_generate(run, "default", "sbml").read_bytes() == b"x"
    assert list(serve.refusals(run, "default")) == ["pwml"]
    assert int(serve.CACHE_VERSION) >= 2
