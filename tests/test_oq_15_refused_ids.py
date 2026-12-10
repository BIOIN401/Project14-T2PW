"""OQ-15: one guarded ``_first_nonempty``; later steps honour refused ids. No database, no network, no LLM.

The fixtures set ``mapping_meta.rejected_mapped_ids`` directly, in the shape ``map_ids`` writes, so nothing here needs another
branch's diff."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from clean_model_fill_fakes import FakeFetcher, chebi, ols  # noqa: E402
from t2pw.clean_model.fill.cache import Cache  # noqa: E402
from t2pw.pwml import compound_resolution as cr  # noqa: E402
from t2pw.pwml import ir  # noqa: E402
from t2pw.pwml.compound_resolution import NO_DB_RESOLVER, honoured_refused_ids  # noqa: E402
from t2pw.pwml.prefreeze_resolution import resolve_compounds_prefreeze  # noqa: E402
from t2pw.service.final_payload import apply_final_id_fill  # noqa: E402

ID_FIELDS = ("db_id", "pathwhiz_id", "pathbank_compound_id", "pw_compound_id")


def _ambiguous(name, cands, **extra):
    """The artemisinin / urea ``Pi`` shape: a mapping that ended ambiguous, ids only in ``mapping_meta.candidates``."""
    cs = [{"pathbank_compound_id": pid, "name": cname, "short_name": "X", "score": 0.43,
           "mapped_ids": {"pathbank_compound_id": str(pid)}} for pid, cname in cands]
    row = {"name": name, "mapping_meta": {"candidates": cs, "resolution": {"status": "ambiguous"}}}
    row.update(extra)
    return row


def _resolve(*rows):
    payload = {"entities": {"compounds": [copy.deepcopy(r) for r in rows]}, "processes": {"reactions": []}}
    summary = resolve_compounds_prefreeze(payload, db_resolver=NO_DB_RESOLVER, name_index=None)
    return payload["entities"]["compounds"], summary


def _ids(row):
    return {k: row.get(k) for k in ID_FIELDS if row.get(k) is not None}


def test_one_first_nonempty():
    assert ir._first_nonempty is cr._first_nonempty and ir._db_id is cr._db_id


def test_artemisinin_unconfirmed_top_candidate_gives_no_id():
    (row,), summary = _resolve(_ambiguous("artemisinin", [(40648, "Dihydroartemisinin (DHA)")]))
    assert _ids(row) == {} and row.get("db_status") != "legacy_id_unverified"
    assert row.get("chosen_rule") != "legacy_pathwhiz_id_unverified"
    assert not summary["identity_projected"]


def test_urea_pi_gives_no_id_and_never_the_second_candidate():
    (row,), _ = _resolve(_ambiguous("Pi", [(629, "Pentacarboxylporphyrin I"), (1104, "Phosphate")]))
    assert _ids(row) == {} and 1104 not in _ids(row).values()


def test_confirmed_top_candidate_keeps_its_id():
    (row,), _ = _resolve(_ambiguous("ornithine", [(140, "Ornithine")]))
    assert row["db_id"] == 140 and row["pathbank_compound_id"] == 140 and row["db_status"] == "legacy_id_unverified"


def _refusal(row, ids, details=None):
    meta = row.setdefault("mapping_meta", {})
    meta["rejected_mapped_ids"] = dict(ids)
    if details is not None:
        meta["identity_admission"] = {"details": details}
    return row


def test_refused_id_at_every_tier_never_reaches_the_row_and_an_unrefused_id_stays():
    row = {"name": "widget", "pathbank_compound_id": 555, "kegg_id": "C00555", "hmdb_id": "HMDB0000009",
           "mapped_ids": {"chebi": "42280", "pathbank_compound_id": "555", "kegg": "C00555", "hmdb": "HMDB0000009"},
           "mapping_meta": {"pathbank_compound_id": 555, "chebi_id": "CHEBI:42280",
                            "candidates": [{"pathbank_compound_id": 555, "name": "widget", "short_name": "W",
                                            "mapped_ids": {"pathbank_compound_id": "555", "kegg": "C00555"}}]}}
    _refusal(row, {"pathbank_compound_id": "555", "chebi": "CHEBI:42280", "kegg": "C00555"})  # hmdb is NOT refused
    (out,), _ = _resolve(row)
    assert _ids(out) == {}
    assert "kegg_id" not in out and "chebi_id" not in out
    assert "chebi" not in out.get("mapped_ids", {}) and "kegg" not in out.get("mapped_ids", {})
    assert "pathbank_compound_id" not in out["mapping_meta"] and "chebi_id" not in out["mapping_meta"]
    top = out["mapping_meta"]["candidates"][0]
    assert "pathbank_compound_id" not in top and "pathbank_compound_id" not in top.get("mapped_ids", {})
    assert out["hmdb_id"] == "HMDB0000009" and out["mapped_ids"]["hmdb"] == "HMDB0000009"
    assert out["name"] == "widget" and out["mapping_meta"]["rejected_mapped_ids"]["pathbank_compound_id"] == "555"


def test_refused_top_candidate_is_not_used_even_when_it_would_confirm():
    row = _refusal(_ambiguous("ornithine", [(140, "Ornithine")]), {"pathbank_compound_id": "140"})
    (out,), summary = _resolve(row)
    assert _ids(out) == {}
    assert summary["resolution_report"]["unresolved"]["refused_identities_withheld"][0]["withheld"] == {"pathbank_compound_id": "140"}


def test_not_in_source_refusals_are_not_honoured_but_wrong_molecule_refusals_are():
    ids = {"pathbank_compound_id": "1932", "kegg": "C01909"}
    only = [{"rule": "identity_not_supported_by_source", "identifiers": dict(ids)}]
    assert honoured_refused_ids(_refusal({"name": "x"}, ids, only)) == {}
    both = only + [{"rule": "no_shared_meaningful_token", "identifiers": {"kegg": "C01909"}}]
    assert honoured_refused_ids(_refusal({"name": "x"}, ids, both)) == {"kegg": {"c01909"}}  # filed under a wrong-molecule rule too
    assert set(honoured_refused_ids(_refusal({"name": "x"}, ids))) == {"pathbank_compound_id", "kegg"}  # no detail: honoured
    row = {"name": "dethiobiotin", "pathbank_compound_id": 1932}
    (out,), _ = _resolve(_refusal(row, {"pathbank_compound_id": "1932"}, only))
    assert out["pathbank_compound_id"] == 1932  # the paper just spells it differently: the id looks right and stays


# ---- the D-W12 fill ---------------------------------------------------------------------------------------------------

TODAY = "2026-12-10"


def _fill(rows, routes):
    p = {"entities": {"species": [], "subcellular_locations": [], "compounds": copy.deepcopy(rows), "proteins": [],
                      "protein_complexes": []}, "biological_states": [], "processes": {"reactions": []}}
    rep = apply_final_id_fill(p, {"organism": "Escherichia coli"}, fetcher=FakeFetcher(routes), cache=Cache(None), today=TODAY)
    return {r["name"]: r for r in p["entities"]["compounds"]}, rep


def _pi_routes(name):
    return [("ols4", {"q": name}, ols((18367, "phosphate(3-)", [name]))),
            ("/compound/18367/", None, chebi(18367, "phosphate(3-)", "O4P", "NBIIXXVUZAFLBC-UHFFFAOYSA-K", "C00009", "HMDB0001429", "1-1-1"))]


def test_fill_refuses_a_name_match_for_a_refused_mixed_case_row():
    refused = _refusal({"name": "Pi"}, {"pathbank_compound_id": "629"})
    rows, rep = _fill([refused], _pi_routes("Pi"))
    assert rep["error"] is None and rep["written"] == 0
    assert not any(k in rows["Pi"] for k in ("chebi_id", "kegg_id", "hmdb_id", "cas"))
    assert rep["refused"].get("refused_row_synonym_match", 0) >= 2  # chebi_id and what derives from it
    assert "short_abbreviation_synonym" not in rep["refused"]  # "Pi" is not all capitals


def test_same_row_without_a_refusal_is_filled_as_before():
    rows, rep = _fill([{"name": "Pi"}], _pi_routes("Pi"))
    assert rows["Pi"]["chebi_id"] == "CHEBI:18367" and not rep["refused"]


def test_all_capitals_abbreviation_is_unchanged():
    rows, rep = _fill([{"name": "MK"}], [("ols4", {"q": "MK"}, ols((74706, "Met-Lys", ["MK"]))),
                                          ("/compound/74706/", None, chebi(74706, "Met-Lys", "C11H23N3O3S", "X-Y-Z", "C99999", "HMDB0011745", "1-2-3"))])
    assert "chebi_id" not in rows["MK"] and rep["refused"].get("short_abbreviation_synonym", 0) >= 2
    assert "refused_row_synonym_match" not in rep["refused"]


def test_fill_never_writes_a_value_the_row_refused():
    # an exact label hit (not a synonym) that carries the very ChEBI id the row refused
    refused = _refusal({"name": "phosphate(3-)"}, {"chebi": "CHEBI:18367"})
    rows, rep = _fill([refused], [("ols4", {"q": "phosphate(3-)"}, ols((18367, "phosphate(3-)", []))),
                                  ("/compound/18367/", None, chebi(18367, "phosphate(3-)", "O4P", "NBIIXXVUZAFLBC-UHFFFAOYSA-K", "C00009", "HMDB0001429"))])
    assert "chebi_id" not in rows["phosphate(3-)"] and rep["refused"].get("refused_id_value", 0) == 1
    assert rows["phosphate(3-)"]["kegg_id"] == "C00009"  # a different, unrefused id is still filled
