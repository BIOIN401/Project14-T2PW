"""OQ-18: a ChEBI id ships only if ChEBI agrees with the compound (service/final_payload_chebi_check.py).

No database, no network, no LLM: ``FakeFetcher`` answers the ChEBI record URL; no route is a 404, an exception is a failed request."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from clean_model_fill_fakes import FakeFetcher, chebi, ols  # noqa: E402
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.clean_model.fill.http import FetchError  # noqa: E402
from t2pw.pwml import compound_resolution as cr  # noqa: E402
from t2pw.pwml.compound_resolution import NO_DB_RESOLVER, honoured_refused_ids  # noqa: E402
from t2pw.pwml.prefreeze_resolution import resolve_compounds_prefreeze  # noqa: E402
import t2pw.service.final_payload as fp  # noqa: E402
import t2pw.service.final_payload_stages as fps  # noqa: E402
from t2pw.service.final_payload_chebi_check import FLAG_REASON, STAGE_NAME, crosscheck_chebi  # noqa: E402

TODAY = "2026-12-10"
UREA = "1-[3-[4-(2-chloro-5-methoxyphenyl)-1-piperazinyl]propyl]-3-(4-methylphenyl)urea"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr("t2pw.clean_model.fill.cache.Cache._path", lambda self, key: None)  # memory only, never the on-disk cache
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "1")
    monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")
    monkeypatch.delenv("T2PW_OUTPUT_STAGES", raising=False)
    monkeypatch.setattr(fps, "STAGES", [(STAGE_NAME, crosscheck_chebi)])


def rec(cid, name, formula="C1", syn=()):
    d = chebi(cid, name, formula)
    d["names"] = {"IUPAC NAME": [{"name": "iupac"}], "SYNONYM": [{"name": s} for s in syn]}
    return d


def route(cid, record):
    return ("/compound/%s/" % cid, None, record)


WATER = route(15377, rec(15377, "water", "H2O"))


def mk_row(name, cid, *, raw=None, cand=None, syn=(), formula=None, kegg_xref=None, primary=None, enr_syn=(), pb=1):
    """A compound row as the mapping leaves it: ids at every tier, a candidate, a lineage source, a db_row, KEGG's record."""
    row: Dict[str, Any] = {"name": name, "pathbank_compound_id": pb, "kegg_id": "C%05d" % pb, "hmdb_id": "HMDB%07d" % pb,
                           "synonyms": list(syn),
                           "mapped_ids": {"kegg": "C%05d" % pb, "hmdb": "HMDB%07d" % pb, "pathbank_compound_id": str(pb)},
                           "mapping_meta": {"query": {"name": raw or name}, "pathbank_compound_id": pb, "resolved_name": cand or name,
                                            "candidates": [{"pathbank_compound_id": pb, "name": cand or name,
                                                            "mapped_ids": {"kegg": "C%05d" % pb, "pathbank_compound_id": str(pb)}}]},
                           "enrichment": {"compound": {"primary_name": primary or cand or name, "synonyms": list(enr_syn),
                                                       "formula": formula or "",
                                                       "kegg": {"cross_references": ({"chebi_id": str(kegg_xref)} if kegg_xref else {})}}},
                           "provenance_lineage": [{"stage": "identifier_mapping", "sources": [
                               {"source_id": "C%05d" % pb, "source_type": "kegg"}]}]}
    if raw:
        row["raw_name"] = raw
    if cid:
        row.update(chebi_id=str(cid), db_row={"id": pb, "chebi_id": str(cid), "kegg_id": "C%05d" % pb})
        row["mapped_ids"]["chebi"] = str(cid)
        row["mapping_meta"]["candidates"][0]["mapped_ids"]["chebi"] = "CHEBI:%s" % cid
        row["provenance_lineage"][0]["sources"].append({"source_id": "CHEBI:%s" % cid, "source_type": "chebi"})
    return row


def mk_payload(*rows):
    return {"entities": {"compounds": [copy.deepcopy(r) for r in rows], "proteins": [{"name": "TopoI", "uniprot": "P11387"}]},
            "processes": {"reactions": []}}


def run(payload, routes, **ctx):
    ctx.setdefault("fetcher", FakeFetcher([*routes, WATER]))  # a 404 is believed only after the canary (water) answered in the same run
    ctx.setdefault("cache", Cache(None))
    ctx.setdefault("today", TODAY)
    return crosscheck_chebi(payload, ctx)


def only(payload):
    return payload["entities"]["compounds"][0]


def has_chebi(row):
    ids = [row.get("chebi_id"), row.get("mapped_ids", {}).get("chebi"), row.get("db_row", {}).get("chebi_id")]
    for c in row.get("mapping_meta", {}).get("candidates", []):
        ids += [c.get("chebi"), c.get("mapped_ids", {}).get("chebi")]
    srcs = [s for e in row.get("provenance_lineage", []) for s in e.get("sources", []) if s.get("source_type") == "chebi"]
    return [x for x in ids if x] + srcs


# ---- the two known wrong ids and the right ones -------------------------------------------------------------------------------

def irinotecan(cid):
    return mk_row("irinotecan (CPT-11)", cid, cand="Irinotecan", formula="C33H38N4O6", kegg_xref=80630, pb=9230)


def test_irinotecan_wrong_id_is_dropped_everywhere_and_reported():
    p = mk_payload(irinotecan(105985))
    p["final_payload_fill"] = {"schema": 1, "written": 1, "by_field": {"compound.chebi_id": 1}, "entries": [
        {"kind": "compound", "entity": "irinotecan (CPT-11)", "field": "chebi_id", "accession": "105985"}]}
    rep = run(p, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    row = only(p)
    assert has_chebi(row) == [], has_chebi(row)  # top level, mapped_ids, candidate, db_row, lineage source: all gone
    assert row["pathbank_compound_id"] == 9230 and row["kegg_id"] == "C09230" and row["hmdb_id"] == "HMDB0009230"
    assert row["mapped_ids"]["kegg"] == "C09230" and row["mapped_ids"]["pathbank_compound_id"] == "9230"
    assert row["mapping_meta"]["rejected_mapped_ids"]["chebi"] == "CHEBI:105985"
    assert row["mapping_meta"]["chebi_crosscheck"] == {"id": "CHEBI:105985", "verdict": "dropped", "reason": "chebi_id_contradicted",
                                                       "chebi_name": UREA}
    assert [s["source_type"] for s in row["provenance_lineage"][0]["sources"]] == ["kegg"]
    assert p["final_payload_fill"]["entries"] == [] and p["final_payload_fill"]["written"] == 0  # a fill record may not claim the id
    assert "compound.chebi_id" not in p["final_payload_fill"]["by_field"]
    assert (rep["dropped"], rep["keep"], rep["keep_flagged"], rep["unchecked"]) == (1, 0, 0, 0)
    e = rep["entries"][0]
    assert (e["entity"], e["pathbank_compound_id"], e["chebi_id"], e["verdict"], e["reason"], e["action"]) == (
        "irinotecan (CPT-11)", 9230, "CHEBI:105985", "dropped", "chebi_id_contradicted", "removed")
    assert (e["chebi_name"], e["chebi_formula"], e["row_formula"], e["kegg_chebi_id"]) == (UREA, "C22H29ClN4O2", "C33H38N4O6", "80630")


def test_sn38_wrong_id_is_dropped():
    p = mk_payload(mk_row("SN-38", 161315, formula="C22H20N2O5", kegg_xref=8988, pb=40474))
    rep = run(p, [route(161315, rec(161315, "Cys-Glu-Gly", "C10H17N3O6S"))])
    assert has_chebi(only(p)) == [] and rep["dropped"] == 1
    assert only(p)["kegg_id"] == "C40474" and only(p)["mapping_meta"]["rejected_mapped_ids"]["chebi"] == "CHEBI:161315"


@pytest.mark.parametrize("name,cid,record,kw", [
    ("irinotecan (CPT-11)", 80630, rec(80630, "irinotecan", "C33H38N4O6"), {"formula": "C33H38N4O6", "kegg_xref": 80630}),
    ("SN-38", 8988, rec(8988, "SN-38", "C22H20N2O5"), {}),
    ("coenzyme A", 15346, rec(15346, "coenzyme A", "C21H36N7O16P3S"), {}),
])
def test_the_right_ids_are_kept_untouched(name, cid, record, kw):
    p = mk_payload(mk_row(name, cid, **kw))
    before = copy.deepcopy(p)
    rep = run(p, [route(cid, record)])
    assert p == before and rep["keep"] == 1 and rep["entries"] == []


# ---- the tiers one by one -----------------------------------------------------------------------------------------------------

def test_paper_name_in_a_chebi_synonym_is_a_plain_keep():
    p = mk_payload(mk_row("Vitamin B7", 15956, cand="Biotin"))
    before = copy.deepcopy(p)
    rep = run(p, [route(15956, rec(15956, "biotin", syn=["Vitamin B7"]))])
    assert p == before and rep["keep"] == 1 and not rep["entries"]


@pytest.mark.parametrize("chebi_name", ["<em>N</em>-acetyl-<small>L</small>-serine", "N-acetyl-L-serine(2−)", "N-acetyl-L-serine(2-)",
                                        "(2S,4R)-N-acetyl-L-serine"])
def test_html_charge_and_stereo_decoration_of_a_chebi_name_do_not_hide_a_match(chebi_name):
    p = mk_payload(mk_row("N-acetyl-L-serine", 45989))
    rep = run(p, [route(45989, rec(45989, chebi_name))])
    assert rep["keep"] == 1 and not rep["entries"] and only(p)["chebi_id"] == "45989"


def test_ketoconazole_agrees_with_its_stereo_prefixed_chebi_name():
    p = mk_payload(mk_row("ketoconazole", 47519))
    assert run(p, [route(47519, rec(47519, "(2S,4R)-ketoconazole"))])["keep"] == 1


def flagged(p, rep, via):
    (e,) = rep["entries"]
    assert (e["verdict"], e["reason"], e["action"]) == ("flagged", FLAG_REASON, "kept") and e["consistent_via"] == via, e
    row = only(p)
    assert row["chebi_id"] and row["mapping_meta"]["chebi_crosscheck"]["verdict"] == "flagged"  # nothing removed
    assert "rejected_mapped_ids" not in row["mapping_meta"]
    assert rep["keep_flagged"] == 1 and rep["dropped"] == 0


def test_flag_only_by_database_name():
    p = mk_payload(mk_row("dihydroartemisinic acid", 17242, cand="Dehydroascorbic acid", pb=977))
    rep = run(p, [route(17242, rec(17242, "dehydroascorbic acid", "C6H6O6"))])
    flagged(p, rep, ["database_name"])


def test_flag_only_by_formula_ignoring_hydrogen_and_charge_kdo_style():
    p = mk_payload(mk_row("Kdo", 85986, formula="C8H14O8"))
    rep = run(p, [route(85986, rec(85986, "3-deoxy-<small>D</small>-manno-oct-2-ulosonate", "C8H13O8"))])
    flagged(p, rep, ["formula"])


def test_flag_only_by_kegg_cross_reference():
    p = mk_payload(mk_row("UDP-Glc", 167608, kegg_xref=167608))
    rep = run(p, [route(167608, rec(167608, "Uridine 5'-diphosphoglucose", "C15H24N2O17P2"))])
    flagged(p, rep, ["kegg_cross_reference"])


def test_dhaa_in_the_artemisinin_paper_is_flagged_not_dropped_but_dhaa_in_its_own_paper_is_a_plain_keep():
    record = rec(17242, "dehydroascorbic acid", "C6H6O6", syn=["DHAA"])
    p = mk_payload(mk_row("dihydroartemisinic acid", 17242, cand="Dehydroascorbic acid", syn=["Dehydroascorbic acid"], pb=977))
    assert run(p, [route(17242, record)])["keep_flagged"] == 1  # the database's synonym is not the paper's name
    p = mk_payload(mk_row("dehydroascorbic acid", 17242, pb=977))
    rep = run(p, [route(17242, record)])
    assert rep["keep"] == 1 and "chebi_crosscheck" not in only(p)["mapping_meta"]


def test_mk_571_agrees_by_name_formula_and_kegg_with_a_wrong_id_and_is_flagged():
    p = mk_payload(mk_row("MK", 6619, cand="Melleolide K", primary="MK 571", formula="C26H27ClN2O3S2", kegg_xref=6619,
                          syn=["menaquinone", "MK", "MK 571", "Verlukast"], enr_syn=["Verlukast"], pb=15980))
    rep = run(p, [route(6619, rec(6619, "MK 571", "C26H27ClN2O3S2", syn=["Verlukast"]))])
    flagged(p, rep, ["database_name", "formula", "kegg_cross_reference"])


def test_coenzyme_a_id_that_does_not_exist_is_dropped_with_its_reason():
    p = mk_payload(mk_row("CoA-SH", 1146900, cand="Coenzyme A", pb=1099))
    rep = run(p, [])  # no route = 404
    row = only(p)
    assert has_chebi(row) == [] and row["kegg_id"] == "C01099"
    assert row["mapping_meta"]["chebi_crosscheck"]["reason"] == "chebi_id_not_in_chebi"
    assert rep["entries"][0]["reason"] == "chebi_id_not_in_chebi" and rep["entries"][0]["chebi_name"] is None and rep["dropped"] == 1


def test_a_candidate_tier_only_id_that_does_not_exist_is_cleaned():
    row = mk_row("CoA", None, cand="Coenzyme A", pb=1099)
    row["mapping_meta"]["candidates"][0]["mapped_ids"]["chebi"] = "CHEBI:1146900"
    p = mk_payload(row)
    rep = run(p, [])
    assert has_chebi(only(p)) == [] and rep["dropped"] == 1 and rep["entries"][0]["tiers"] == ["candidate"]


# ---- ChEBI unreachable ------------------------------------------------------------------------------------------------------------

class Refusing:
    """A budgeted fetcher whose time is spent: every request is refused and counted, as ``final_payload._Budget`` does."""
    circuit_open = False

    def __init__(self):
        self.refused, self.calls = 0, 0

    def get_json(self, url, params=None):
        self.calls += 1
        self.refused += 1
        raise FetchError("final payload fill time budget exhausted")


@pytest.mark.parametrize("make", [lambda: FakeFetcher([route(105985, FetchError("HTTP 500"))]), lambda: None, Refusing])
def test_unreachable_keeps_the_id_and_reports_it_unchecked(make):
    p = mk_payload(irinotecan(105985), irinotecan(105985))
    before = copy.deepcopy(p)
    f = make()
    rep = run(p, [], fetcher=f)
    assert p == before  # kept, nothing written on the row
    assert (rep["unchecked"], rep["dropped"], rep["keep"], rep["entries"]) == (2, 0, 0, [])
    assert [u["chebi_id"] for u in rep["unchecked_ids"]] == ["CHEBI:105985"] * 2
    if isinstance(f, Refusing):
        assert f.calls == 1 and rep["stopped"] == "fetcher_refused"  # one refusal stops the asking


def test_a_later_run_with_the_cache_gives_the_verdict_and_no_stale_result():
    cache = Cache(None)
    p1 = mk_payload(irinotecan(105985))
    assert run(p1, [], fetcher=Refusing(), cache=cache)["unchecked"] == 1 and has_chebi(only(p1))
    routes = [route(105985, rec(105985, UREA, "C22H29ClN4O2"))]
    p2 = mk_payload(irinotecan(105985))
    assert run(p2, routes, cache=cache)["dropped"] == 1 and has_chebi(only(p2)) == []
    p3 = mk_payload(irinotecan(105985))  # now from the cache alone, no fetcher
    rep3 = run(p3, [], fetcher=None, cache=cache)
    assert rep3["dropped"] == 1 and rep3["requests"] == 0 and rep3["cache_hits"] == 1 and has_chebi(only(p3)) == []


def test_a_404_is_a_verdict_not_unreachable_and_is_never_cached():
    cache = Cache(None)
    f = FakeFetcher([WATER])
    assert run(mk_payload(mk_row("CoA", 1146900)), [], fetcher=f, cache=cache)["dropped"] == 1
    assert run(mk_payload(mk_row("CoA", 1146900)), [], fetcher=None, cache=cache)["unchecked"] == 1  # nothing stale served


# ---- the rest of the rule -----------------------------------------------------------------------------------------------------------

def test_two_rows_with_the_same_wrong_id_are_each_handled_and_other_rows_proteins_and_idless_rows_are_untouched():
    idless = mk_row("water", None)
    good = mk_row("irinotecan", 80630, formula="C33H38N4O6")
    p = mk_payload(irinotecan(105985), mk_row("SN-38", 105985, pb=40474, formula="C22H20N2O5"), idless, good)
    before = copy.deepcopy(p)
    rep = run(p, [route(105985, rec(105985, UREA, "C22H29ClN4O2")), route(80630, rec(80630, "irinotecan", "C33H38N4O6"))])
    rows = p["entities"]["compounds"]
    assert [bool(has_chebi(r)) for r in rows] == [False, False, False, True]
    assert rows[2] == before["entities"]["compounds"][2] and rows[3] == before["entities"]["compounds"][3]
    assert p["entities"]["proteins"] == before["entities"]["proteins"]
    assert (rep["dropped"], rep["keep"], rep["rows_with_chebi_id"]) == (2, 1, 3) and rep["requests"] == 2  # one request per distinct id
    assert [r["kegg_id"] for r in rows[:2]] == ["C09230", "C40474"]  # an unrefused id of the same row survives


def test_an_id_refused_by_another_rule_is_not_judged_or_touched():
    row = irinotecan(105985)
    row["mapping_meta"]["rejected_mapped_ids"] = {"chebi": "CHEBI:105985"}
    row["mapping_meta"]["candidates"][0]["mapped_ids"].pop("chebi")  # OQ-15 already holds it
    p = mk_payload(row)
    before = copy.deepcopy(p)
    rep = run(p, [])
    assert p == before and rep["already_refused_skipped"] == 1 and rep["ids_judged"] == 0


def test_a_chebi_drop_is_a_refusal_the_oq15_reader_honours():
    p = mk_payload(irinotecan(105985))
    run(p, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    assert honoured_refused_ids(only(p)) == {"chebi": {"105985"}}


# ---- idempotence, replay, the seam --------------------------------------------------------------------------------------------------

def study_payload():
    return mk_payload(irinotecan(105985), mk_row("SN-38", 161315, pb=40474, formula="C22H20N2O5", kegg_xref=8988),
                      mk_row("dihydroartemisinic acid", 17242, cand="Dehydroascorbic acid", pb=977), mk_row("CoA", 1146900, pb=1099),
                      mk_row("irinotecan", 80630, formula="C33H38N4O6"))


STUDY_ROUTES = [route(105985, rec(105985, UREA, "C22H29ClN4O2")), route(161315, rec(161315, "Cys-Glu-Gly", "C10H17N3O6S")),
                route(17242, rec(17242, "dehydroascorbic acid", "C6H6O6")), route(80630, rec(80630, "irinotecan", "C33H38N4O6")), WATER]


def test_idempotent_second_pass_and_the_stage_list_check():
    ctx = {"fetcher": FakeFetcher(STUDY_ROUTES), "cache": Cache(None), "today": TODAY}
    p = study_payload()
    assert fps.non_idempotent_stages(p, ctx) == []
    first = copy.deepcopy(p)
    crosscheck_chebi(first, ctx)
    second = copy.deepcopy(first)
    crosscheck_chebi(second, {**ctx, "fetcher": FakeFetcher(STUDY_ROUTES)})
    assert second == first


def test_an_id_that_comes_back_on_a_row_this_stage_dropped_is_dropped_again():
    p = study_payload()
    run(p, STUDY_ROUTES)
    row = only(p)
    row["chebi_id"] = "105985"  # whatever restored it
    row["mapped_ids"]["chebi"] = "CHEBI:105985"
    others = [copy.deepcopy(r) for r in p["entities"]["compounds"][1:]]
    # No fetcher: not even ChEBI is needed, the stage's own record decides. (A FakeFetcher with no route would answer 404 for every
    # id, which is a real "this id does not exist" answer and rightly drops the two kept rows, 17242-flagged and 80630, as well.)
    rep = run(p, [], fetcher=None)
    assert has_chebi(row) == [] and rep["dropped"] == 1 and rep["entries"] == []
    assert rep["unchecked"] == 2 and p["entities"]["compounds"][1:] == others  # the other rows' ids are kept, unchecked
    p2 = study_payload()
    run(p2, STUDY_ROUTES)
    assert run(p2, [])["dropped"] == 2  # a 404 is an answer: the 17242 and 80630 rows lose their ids


def test_replay_of_a_resolved_payload_gives_the_live_verdicts():
    """Live a row's name is the paper's; after the resolver it is the database's and ``raw_name`` the paper's. Same verdict either way."""
    record = rec(58897, "1,4-dihydroxy-2-naphthoyl-CoA(4−)", "C32H38N7O19P3S")
    live = mk_row("DHNA-CoA", 58897, cand="1,4-dihydroxy-2-naphthoyl-CoA", pb=7)
    replay = mk_row("1,4-dihydroxy-2-naphthoyl-CoA", 58897, raw="DHNA-CoA", cand="1,4-dihydroxy-2-naphthoyl-CoA", pb=7)
    dhaa = rec(17242, "dehydroascorbic acid", "C6H6O6")
    dhaa_live = mk_row("dihydroartemisinic acid", 17242, cand="Dehydroascorbic acid", pb=977)
    dhaa_replay = mk_row("Dehydroascorbic acid", 17242, raw="dihydroartemisinic acid", cand="Dehydroascorbic acid", pb=977)
    wrong_live = mk_row("DHNA-CoA", 105985, cand="1,4-dihydroxy-2-naphthoyl-CoA", pb=7)
    wrong_replay = mk_row("1,4-dihydroxy-2-naphthoyl-CoA", 105985, raw="DHNA-CoA", cand="1,4-dihydroxy-2-naphthoyl-CoA", pb=7)
    out = {}
    for key, r, cid, rc in (("live", live, 58897, record), ("replay", replay, 58897, record),
                            ("dhaa_live", dhaa_live, 17242, dhaa), ("dhaa_replay", dhaa_replay, 17242, dhaa),
                            ("wrong_live", wrong_live, 105985, rec(105985, UREA, "C22H29ClN4O2")),
                            ("wrong_replay", wrong_replay, 105985, rec(105985, UREA, "C22H29ClN4O2"))):
        p = mk_payload(r)
        rep = run(p, [route(cid, rc)])
        out[key] = (rep["keep"], rep["keep_flagged"], rep["dropped"], [e["reason"] for e in rep["entries"]])
    assert out["live"] == out["replay"] == (0, 1, 0, [FLAG_REASON])
    # the database's canonical name (what a resolved row is called) never settles "keep" by itself, in either state
    assert out["dhaa_live"] == out["dhaa_replay"] == (0, 1, 0, [FLAG_REASON])
    assert out["wrong_live"] == out["wrong_replay"] == (0, 0, 1, ["chebi_id_contradicted"])


def test_registered_before_reaction_anchoring_and_idempotent_in_the_real_list(monkeypatch):
    monkeypatch.undo()  # the module's own list, not the test's
    # OQ-50 merge: resolve_states (merged states) runs first; OQ-41 adds reaction_consolidation after anchoring
    # F3: the source router's three stages are registered in the same list (relative to these, by name); the pin is on the other stages' own order
    assert [n for n, _ in fps.STAGES if not n.startswith("source_router_")] == ["resolve_states", "chebi_crosscheck", "reaction_anchoring", "reaction_consolidation"]


def seam_payload(*rows):
    return {"biological_states": [], "entities": {"species": [], "subcellular_locations": [], "compounds": [copy.deepcopy(r) for r in rows],
                                                   "proteins": [], "protein_complexes": []},
            "processes": {"reactions": [], "transports": [], "interactions": []}, "element_locations": {"compound_locations": []}}


def _resolve(p):
    return resolve_compounds_prefreeze(p, db_resolver=NO_DB_RESOLVER, name_index=None)


def test_the_live_seam_runs_the_stage_after_the_fill_and_before_the_resolver_and_the_id_stays_out():
    p = seam_payload(irinotecan(105985))
    f = FakeFetcher(STUDY_ROUTES)
    _res, rep = fp.prefreeze_with_final_fill(p, _resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=f, cache=Cache(None), today=TODAY)
    assert rep["output_stages"][STAGE_NAME]["dropped"] == 1 and "output_stages_rolled_back_after_resolver_error" not in rep
    row = p["entities"]["compounds"][0]
    assert has_chebi(row) == [] and row["kegg_id"] == "C09230" and row["mapping_meta"]["rejected_mapped_ids"]["chebi"] == "CHEBI:105985"
    assert "chebi_id" not in row and "chebi" not in row.get("mapped_ids", {})


def test_the_fill_does_not_write_a_refused_id_back_by_name():
    row = {"name": "irinotecan", "mapping_meta": {"rejected_mapped_ids": {"chebi": "CHEBI:105985"}}}
    p = seam_payload(row)
    f = FakeFetcher([("ols4/api/search", None, ols((105985, "irinotecan", []))), route(105985, rec(105985, "irinotecan", "C22H29ClN4O2"))])
    rep = fp.apply_final_id_fill(p, {"organism": "Homo sapiens"}, fetcher=f, cache=Cache(None), today=TODAY)
    assert rep["refused"].get("refused_id_value") == 1 and "chebi_id" not in p["entities"]["compounds"][0]


def test_the_pre_freeze_resolver_does_not_stamp_a_dropped_id_back(monkeypatch):
    class StubResolver:
        def __init__(self, db):
            pass

        def resolve(self, row):
            return {"status": "matched", "raw_name": row.get("name"), "chosen_rule": "exact_normalized_name", "confidence": 1.0, "candidates": [],
                    "chosen": {"id": 9230, "name": "Irinotecan", "hmdb_id": "HMDB0014900", "kegg_id": "C16641", "chebi_id": "105985"}}

    class StubDb:
        def available(self):
            return True

    p = mk_payload(irinotecan(105985))
    run(p, STUDY_ROUTES)
    monkeypatch.setattr(cr, "PathWhizCompoundResolver", StubResolver)
    (out,) = cr._resolve_compound_rows(copy.deepcopy(p["entities"]["compounds"]), db_resolver=StubDb(), strict_db=False, report={},
                                       pointer_prefix="/entities/compounds")
    assert not [k for k in ("chebi_id",) if out.get(k)] and "chebi" not in out.get("mapped_ids", {}), out.get("mapped_ids")
    assert out["name"] == "irinotecan (CPT-11)" and out.get("kegg_id") == "C09230"  # the paper's name and the row's own kegg stay


def test_a_raising_stage_is_rolled_back_by_the_seam(monkeypatch):
    def boom(payload, ctx):
        payload["entities"]["compounds"].clear()
        raise ValueError("nope")

    monkeypatch.setattr(fps, "STAGES", [("boom", boom), (STAGE_NAME, crosscheck_chebi)])
    p = study_payload()
    reps = fps.apply_output_stages(p, {"fetcher": FakeFetcher(STUDY_ROUTES), "cache": Cache(None), "today": TODAY})
    assert reps["boom"] == {"error": "ValueError: nope"} and reps[STAGE_NAME]["dropped"] == 3 and len(p["entities"]["compounds"]) == 5


# ---- review-1 should-fix (b): the ChEBI host's own circuit, not any host's -----------------------------------------------------

class HostCircuit(FakeFetcher):
    """What final_payload._Budget exposes: ``circuit_open`` is true when ANY host's circuit is open, ``open_hosts`` says which."""

    def __init__(self, routes, open_hosts):
        super().__init__(routes)
        self.open_hosts, self.refused = set(open_hosts), 0

    @property
    def circuit_open(self):
        return bool(self.open_hosts)


def test_another_hosts_open_circuit_does_not_skip_the_chebi_check():
    f = HostCircuit([route(105985, rec(105985, UREA, "C22H29ClN4O2")), WATER], {"eutils.ncbi.nlm.nih.gov"})
    assert f.circuit_open  # the old pre-check read exactly this and asked ChEBI nothing
    p = mk_payload(irinotecan(105985))
    rep = run(p, [], fetcher=f)
    assert (rep["dropped"], rep["unchecked"], rep["stopped"]) == (1, 0, "") and has_chebi(only(p)) == []


def test_the_real_budget_wrapper_with_another_hosts_circuit_open_still_asks_chebi():
    b = fp._Budget(FakeFetcher([route(105985, rec(105985, UREA, "C22H29ClN4O2")), WATER]), 100.0)
    b.open_hosts.add("rest.uniprot.org")
    assert b.circuit_open
    p = mk_payload(irinotecan(105985))
    rep = run(p, [], fetcher=b)
    assert rep["dropped"] == 1 and rep["unchecked"] == 0 and b.refused == 0


def test_chebis_own_open_circuit_keeps_the_ids_marks_them_unchecked_and_says_why():
    f = HostCircuit([route(105985, rec(105985, UREA, "C22H29ClN4O2")), WATER], {"www.ebi.ac.uk"})
    p = mk_payload(irinotecan(105985), mk_row("SN-38", 161315, pb=40474))
    before = copy.deepcopy(p)
    rep = run(p, [], fetcher=f)
    assert p == before and f.calls == []  # kept, nothing written, nothing asked
    assert (rep["dropped"], rep["unchecked"], rep["stopped"]) == (0, 2, "chebi_circuit_open")
    assert [(u["chebi_id"], u["reason"]) for u in rep["unchecked_ids"]] == [("CHEBI:105985", "chebi_circuit_open"),
                                                                           ("CHEBI:161315", "chebi_circuit_open")]


def test_the_real_budget_wrapper_with_chebis_circuit_opened_by_failures_keeps_the_rest():
    b = fp._Budget(FakeFetcher([route(i, FetchError("HTTP 503")) for i in (1, 2, 3, 4, 5)]), 100.0, breaker=2)
    p = mk_payload(*[mk_row("c%d" % i, i, pb=i) for i in (1, 2, 3, 4, 5)])
    before = copy.deepcopy(p)
    rep = run(p, [], fetcher=b)
    assert p == before and rep["dropped"] == 0 and rep["unchecked"] == 5 and rep["stopped"] in ("chebi_circuit_open", "fetch_errors", "fetcher_refused")
    assert {u["reason"] for u in rep["unchecked_ids"]} <= {"fetch_error", "chebi_circuit_open", "fetch_errors", "fetcher_refused"} and all(u["reason"] for u in rep["unchecked_ids"])


# ---- review-1 should-fix (c): a 404 counts only after the canary answered 200 in the same run -----------------------------------

def test_a_404_for_everything_is_not_a_verdict_when_the_canary_fails():
    p = mk_payload(irinotecan(105985), mk_row("CoA", 1146900, pb=1099), mk_row("irinotecan", 80630, formula="C33H38N4O6"))
    before = copy.deepcopy(p)
    f = FakeFetcher([])  # the route moved: every id, the canary included, answers 404
    rep = run(p, [], fetcher=f)
    assert p == before  # every id kept, nothing written
    assert (rep["dropped"], rep["keep"], rep["keep_flagged"], rep["unchecked"], rep["entries"]) == (0, 0, 0, 3, [])
    assert rep["canary"] == "failed" and rep["skipped"] == "chebi_canary_failed" and rep["stopped"] == "chebi_canary_failed"
    assert {u["reason"] for u in rep["unchecked_ids"]} == {"chebi_canary_failed"}
    assert sum("/15377/" in u for u, _ in f.calls) == 1 and len(f.calls) == 2  # the first id, then the canary once; no further request


def test_the_canary_must_answer_200_in_this_run_a_cached_water_record_does_not_count():
    cache = Cache(None)
    run(mk_payload(mk_row("water", 15377, formula="H2O", pb=2)), [route(15377, rec(15377, "water", "H2O"))], cache=cache)  # water now cached
    p = mk_payload(mk_row("CoA", 1146900, pb=1099))
    rep = run(p, [], fetcher=FakeFetcher([]), cache=cache)  # the service now 404s everything
    assert rep["dropped"] == 0 and rep["unchecked"] == 1 and rep["skipped"] == "chebi_canary_failed" and has_chebi(only(p))


@pytest.mark.parametrize("canary", [FetchError("HTTP 500"), {"id": "9", "name": "not a record"}, {"chebi_accession": "CHEBI:99", "name": "x"}])
def test_a_canary_that_errors_or_answers_garbage_is_not_proof(canary):
    p = mk_payload(mk_row("CoA", 1146900, pb=1099))
    rep = run(p, [], fetcher=FakeFetcher([route(15377, canary)]))
    assert rep["dropped"] == 0 and rep["unchecked"] == 1 and rep["canary"] == "failed" and has_chebi(only(p))


def test_a_404_after_the_canary_answered_is_a_verdict_and_the_canary_is_asked_once_and_only_when_needed():
    f = FakeFetcher([WATER])
    p = mk_payload(mk_row("CoA", 1146900, pb=1099), mk_row("CoA2", 1146901, pb=1100))
    rep = run(p, [], fetcher=f)
    assert (rep["dropped"], rep["canary"], rep["skipped"]) == (2, "ok", "") and has_chebi(p["entities"]["compounds"][0]) == []
    assert sum("/15377/" in u for u, _ in f.calls) == 1 and rep["requests"] == 3
    g = FakeFetcher([route(105985, rec(105985, UREA, "C22H29ClN4O2"))])  # no 404 at all: no canary request
    rep2 = run(mk_payload(irinotecan(105985)), [], fetcher=g)
    assert rep2["canary"] == "" and not any("/15377/" in u for u, _ in g.calls)


def test_a_canary_refusal_by_the_budget_reports_the_refusal():
    r = Refusing()
    rep = run(mk_payload(mk_row("CoA", 1146900, pb=1099)), [], fetcher=r)
    assert rep["unchecked"] == 1 and rep["stopped"] == "fetcher_refused" and rep["dropped"] == 0


# ---- review-1 should-fix (a): the ids the pre-freeze resolver stamps are checked too (live == replay) ---------------------------

def _stamping_resolver(monkeypatch, chebi_id, db_name="Irinotecan"):
    class StubResolver:
        def __init__(self, db):
            pass

        def resolve(self, row):
            return {"status": "matched", "raw_name": row.get("name"), "chosen_rule": "exact_normalized_name", "confidence": 1.0, "candidates": [],
                    "chosen": {"id": 9230, "name": db_name, "hmdb_id": "HMDB0014900", "kegg_id": "C16641", "chebi_id": str(chebi_id)}}

    class StubDb:
        def available(self):
            return True

    monkeypatch.setattr(cr, "PathWhizCompoundResolver", StubResolver)
    return lambda p: resolve_compounds_prefreeze(p, db_resolver=StubDb(), name_index=None)


def _live(p, resolve, routes):
    return fp.prefreeze_with_final_fill(p, resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=FakeFetcher([*routes, WATER]),
                                        cache=Cache(None), today=TODAY)


def test_a_wrong_chebi_id_the_resolver_stamps_after_the_first_pass_is_checked_and_dropped(monkeypatch):
    resolve = _stamping_resolver(monkeypatch, 105985)
    p = seam_payload({"name": "irinotecan"})
    _res, rep = _live(p, resolve, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    row = p["entities"]["compounds"][0]
    assert rep["output_stages"][STAGE_NAME]["ids_judged"] == 0  # the first pass cannot have seen it: it did not exist yet
    after = rep["output_stages"]["chebi_crosscheck_after_resolver"]
    assert (after["dropped"], after["ids_judged"]) == (1, 1) and has_chebi(row) == []
    assert row["kegg_id"] == "C16641" and row["mapping_meta"]["rejected_mapped_ids"]["chebi"] == "CHEBI:105985"


def test_a_right_chebi_id_the_resolver_stamps_is_kept_and_counted(monkeypatch):
    resolve = _stamping_resolver(monkeypatch, 80630)
    p = seam_payload({"name": "irinotecan"})
    _res, rep = _live(p, resolve, [route(80630, rec(80630, "irinotecan", "C33H38N4O6"))])
    after = rep["output_stages"]["chebi_crosscheck_after_resolver"]
    assert (after["keep"], after["dropped"], after["unchecked"]) == (1, 0, 0) and p["entities"]["compounds"][0]["chebi_id"] == "80630"


def test_every_shipped_chebi_id_is_judged_by_one_of_the_two_passes_even_with_no_network(monkeypatch):
    resolve = _stamping_resolver(monkeypatch, 105985)
    p = seam_payload({"name": "irinotecan"}, mk_row("SN-38", 161315, pb=40474))
    f = FakeFetcher([route(161315, FetchError("down"))])
    _res, rep = fp.prefreeze_with_final_fill(p, resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=f, cache=Cache(None), today=TODAY)
    shipped = [r["chebi_id"] for r in p["entities"]["compounds"] if r.get("chebi_id")]
    seen = [u["chebi_id"] for k in (STAGE_NAME, "chebi_crosscheck_after_resolver") for u in rep["output_stages"][k]["unchecked_ids"]]
    assert sorted("CHEBI:" + s for s in shipped) == sorted(set(seen)) == ["CHEBI:105985", "CHEBI:161315"]  # unchecked, not silently skipped


def test_the_second_pass_also_runs_when_the_resolver_refuses_once_and_the_stages_are_rolled_back(monkeypatch):
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError
    resolve_ok = _stamping_resolver(monkeypatch, 105985)
    calls = []

    def resolve(p):
        calls.append(1)
        if len(calls) == 1:
            raise PrefreezeResolutionError("c", "refused")
        return resolve_ok(p)

    p = seam_payload(irinotecan(105985))
    _res, rep = _live(p, resolve, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    assert "output_stages_rolled_back_after_resolver_error" in rep and len(calls) == 2
    assert rep["output_stages"]["chebi_crosscheck_after_resolver"]["ids_judged"] >= 1 and has_chebi(p["entities"]["compounds"][0]) == []


def test_the_last_resort_restore_path_is_checked_too(monkeypatch):
    """review-2 should-fix 1: the resolver raises twice (stage rollback retry fails too), the pre-fill payload is restored, and the
    third call succeeds and stamps a wrong PathBank id: that last resolve() is followed by the second pass as well."""
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError
    resolve_ok = _stamping_resolver(monkeypatch, 105985)
    calls = []

    def resolve(p):
        calls.append(1)
        if len(calls) < 3:
            raise PrefreezeResolutionError("c", "refused")
        return resolve_ok(p)

    p = seam_payload(irinotecan(105985))
    _res, rep = _live(p, resolve, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    assert len(calls) == 3 and "restored_after_resolver_error" in rep and "output_stages_rollback_retry_failed" in rep
    assert has_chebi(p["entities"]["compounds"][0]) == []  # dropped by the second pass, not shipped
    assert rep["output_stages"]["chebi_crosscheck_after_resolver"]["dropped"] == 1
    assert STAGE_NAME not in rep["output_stages"] and "chebi_crosscheck_before_restore" in rep["output_stages"]  # no stale first-pass report


def test_nine_ids_stamped_by_the_resolver_are_all_judged_by_the_second_pass(monkeypatch):
    """review-2 should-fix 2: the seam proof of (a) for the 9-of-128 case (the replay cannot prove it): nine rows with no id, a resolver
    that stamps a PathBank ChEBI id on each, and the second pass judges all nine (the first pass saw none)."""
    class StubResolver:  # one distinct database row per compound (a shared name would be an ambiguous rename)
        def __init__(self, db):
            pass

        def resolve(self, row):
            n = int(row["name"][3:])
            return {"status": "matched", "raw_name": row["name"], "chosen_rule": "exact_normalized_name", "confidence": 1.0, "candidates": [],
                    "chosen": {"id": 9000 + n, "name": row["name"], "hmdb_id": "HMDB%07d" % n, "kegg_id": "C%05d" % n, "chebi_id": "80630"}}

    class StubDb:
        def available(self):
            return True

    monkeypatch.setattr(cr, "PathWhizCompoundResolver", StubResolver)
    resolve = lambda p: resolve_compounds_prefreeze(p, db_resolver=StubDb(), name_index=None)  # noqa: E731
    p = seam_payload(*[{"name": "cmp%d" % i} for i in range(9)])
    _res, rep = _live(p, resolve, [route(80630, rec(80630, "irinotecan", "C33H38N4O6"))])
    after = rep["output_stages"]["chebi_crosscheck_after_resolver"]
    assert rep["output_stages"][STAGE_NAME]["ids_judged"] == 0 and after["ids_judged"] == 9
    assert after["unchecked"] == 0 and after["keep"] + after["keep_flagged"] + after["dropped"] == 9  # every one got a verdict


def test_the_canary_refused_by_the_budget_after_a_real_404_reports_the_refusal():
    class RefusesTheCanary:
        circuit_open = False

        def __init__(self):
            self.refused = 0

        def get_json(self, url, params=None):
            if "/15377/" in url:
                self.refused += 1
                raise FetchError("final payload fill time budget exhausted")
            return None  # a plain 404 for the id itself

    rep = run(mk_payload(mk_row("CoA", 1146900, pb=1099)), [], fetcher=RefusesTheCanary())
    assert (rep["dropped"], rep["unchecked"], rep["canary"], rep["stopped"], rep["skipped"]) == (0, 1, "failed", "fetcher_refused", "fetcher_refused")


def test_no_second_pass_when_the_stages_are_off(monkeypatch):
    monkeypatch.setenv("T2PW_OUTPUT_STAGES", "off")
    resolve = _stamping_resolver(monkeypatch, 105985)
    p = seam_payload({"name": "irinotecan"})
    _res, rep = _live(p, resolve, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    assert rep["output_stages"] == {} and p["entities"]["compounds"][0]["chebi_id"] == "105985"  # the documented switch still means off


# ---- review-1 nits ------------------------------------------------------------------------------------------------------------------

def test_a_fill_record_is_stripped_on_a_resolver_renamed_row_too():
    row = mk_row("Irinotecan", 105985, raw="irinotecan (CPT-11)", cand="Irinotecan", formula="C33H38N4O6", kegg_xref=80630, pb=9230)
    p = mk_payload(row)
    p["final_payload_fill"] = {"schema": 1, "written": 1, "by_field": {"compound.chebi_id": 1}, "entries": [
        {"kind": "compound", "entity": "irinotecan (CPT-11)", "field": "chebi_id", "accession": "105985"}]}
    run(p, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    assert p["final_payload_fill"]["entries"] == [] and "compound.chebi_id" not in p["final_payload_fill"]["by_field"]


def test_a_refusal_that_cannot_be_recorded_is_reported_not_silently_lost():
    row = irinotecan(105985)
    row["mapping_meta"]["rejected_mapped_ids"] = {"chebi": "CHEBI:1", "chebi_id": "CHEBI:2"}
    p = mk_payload(row)
    rep = run(p, [route(105985, rec(105985, UREA, "C22H29ClN4O2"))])
    assert has_chebi(only(p)) == [] and rep["entries"][0]["refusal_recorded"] is False
