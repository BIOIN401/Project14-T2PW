"""OQ-11: the offline name index must never rename an entity on a record that
contradicts itself (biotin was renamed "glycogen" via compound id 20)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

from t2pw.mapping import build_pathwhiz_id_db as builder
from t2pw.pwml import compound_resolution as cr
from t2pw.pwml.name_index import PathwhizNameIndex

DATA = Path(__file__).resolve().parents[1] / "data" / "pathwhiz_id_db.json"
ID_KEYS = ("hmdb", "kegg", "chebi", "pubchem", "drugbank")


def _core(key: str, value: Any) -> str:
    """Independent oracle (does not use the guard): the bare identifier."""
    text = str(value or "").strip().upper()
    if key == "chebi":
        text = text.removeprefix("CHEBI:")
    if key == "hmdb":
        text = text.removeprefix("HMDB").lstrip("0")
    return text


def _carries(key: str, value: Any, record: Dict[str, Any]) -> bool:
    return bool(_core(key, value)) and _core(key, value) == _core(key, record.get(key))


def _data(record: Dict[str, str]) -> Dict[str, Any]:
    """An index whose HMDB/KEGG/ChEBI entries all lead to record 7."""
    return {
        "compounds": {
            "hmdb": {"HMDB0000030": 7},
            "kegg": {"C00120": 7},
            "chebi": {"15956": 7, "CHEBI:15956": 7},
            "pubchem": {},
            "drugbank": {},
            "by_id": {"7": record},
        }
    }


GOOD = {"name": "Biotin", "hmdb": "HMDB0000030", "kegg": "C00120", "chebi": "15956",
        "pubchem": "", "drugbank": ""}
BAD = {"name": "Not Biotin", "hmdb": "", "kegg": "", "chebi": "", "pubchem": "", "drugbank": ""}
IDS = {"hmdb_id": "HMDB0000030", "kegg_id": "C00120", "chebi_id": "CHEBI:15956"}


def test_guard_refuses_a_contradictory_record_and_reports_it() -> None:
    index = PathwhizNameIndex(_data(BAD))
    refusals: list = []
    assert index.compound_canonical(hmdb="HMDB0000030", kegg="C00120", chebi="15956", refusals=refusals) is None
    # one entry per refused identifier: "15956" and "CHEBI:15956" are the same one
    assert sorted(r["index"] for r in refusals) == ["chebi", "hmdb", "kegg"]
    assert all(r["record_id"] == 7 and r["record_name"] == "Not Biotin" for r in refusals)
    assert not hasattr(index, "refusals"), "nothing accumulates on the shared index object"


def test_guard_refuses_a_record_carrying_a_different_id() -> None:
    other = dict(GOOD, name="Other", kegg="C99999")
    index = PathwhizNameIndex(_data(other))
    # hmdb still agrees, so the hmdb lookup is accepted; a kegg-only lookup is refused
    assert index.compound_canonical(kegg="C00120") is None
    assert index.compound_canonical(hmdb="HMDB0000030")["name"] == "Other"


def test_consistent_record_still_renames() -> None:
    index = PathwhizNameIndex(_data(GOOD))
    refusals: list = []
    hit = index.compound_canonical(hmdb="HMDB0000030", refusals=refusals)
    assert hit["name"] == "Biotin" and hit["matched_on"] == "hmdb"
    assert index.compound_canonical(chebi="CHEBI:15956", refusals=refusals)["name"] == "Biotin"
    assert refusals == []


def test_resolver_does_not_rename_on_a_contradictory_record() -> None:
    index = PathwhizNameIndex(_data(BAD))
    row: Dict[str, Any] = {"name": "biotin", **IDS}
    report: Dict[str, Any] = {}
    cr._canonicalize_compound_offline(row, name_index=index, report=report)
    assert row["name"] == "biotin"
    assert "raw_name" not in row and "db_status" not in row and "db_row" not in row
    refused = report["name_canonicalization"]["compounds_refused"]
    assert refused and refused[0]["name"] == "biotin" and refused[0]["record_name"] == "Not Biotin"


def test_resolver_renames_on_a_consistent_record() -> None:
    row: Dict[str, Any] = {"name": "vitamin B7", **IDS}
    report: Dict[str, Any] = {}
    cr._canonicalize_compound_offline(row, name_index=PathwhizNameIndex(_data(GOOD)), report=report)
    assert row["name"] == "Biotin" and row["raw_name"] == "vitamin B7"
    assert "compounds_refused" not in report["name_canonicalization"]


def test_committed_file_every_index_entry_points_at_a_record_carrying_it() -> None:
    compounds = json.loads(DATA.read_text(encoding="utf-8"))["compounds"]
    by_id = compounds["by_id"]
    problems = []
    for key in ID_KEYS:
        for value, cid in compounds[key].items():
            record = by_id.get(str(cid))
            if record is None or not _carries(key, value, record):
                problems.append((key, value, cid, (record or {}).get("name")))
    assert not problems, problems


def test_committed_file_biotin_is_not_glycogen() -> None:
    index = PathwhizNameIndex(json.loads(DATA.read_text(encoding="utf-8")))
    assert index.compound_canonical(hmdb="HMDB0000030", kegg="C00120", chebi="15956") is None


_XML = """<root><pathway-visualization-context><pathway-visualization><compounds>
<compound><id>20</id><name>{name}</name><hmdb-id>{hmdb}</hmdb-id></compound>
</compounds></pathway-visualization></pathway-visualization-context></root>"""


def test_builder_reports_a_reused_id_and_keeps_the_first_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = tmp_path / "a.pwml", tmp_path / "b.pwml"
    first.write_text(_XML.format(name="biotin", hmdb="HMDB0000030"), encoding="utf-8")
    second.write_text(_XML.format(name="glycogen", hmdb=""), encoding="utf-8")
    db = builder.build_db(tmp_path)
    assert db["compounds"]["by_id"]["20"]["name"] == "biotin"
    assert "conflicts with an earlier record" in capsys.readouterr().err
    assert all(
        _carries("hmdb", v, db["compounds"]["by_id"][str(c)]) for v, c in db["compounds"]["hmdb"].items()
    )


def test_prefreeze_files_one_refusal_per_identifier_and_still_renames_a_good_row() -> None:
    """End to end through the fixed-point loop (several passes): no duplicate refusals."""
    from t2pw.pwml.compound_resolution import NO_DB_RESOLVER
    from t2pw.pwml.prefreeze_resolution import resolve_compounds_prefreeze

    data = _data(BAD)
    data["compounds"]["hmdb"]["HMDB0000059"] = 8
    data["compounds"]["by_id"]["8"] = {"name": "Hydrogen Ion", "hmdb": "HMDB0000059", "kegg": "",
                                       "chebi": "", "pubchem": "", "drugbank": ""}
    payload = {"entities": {"compounds": [
        {"name": "biotin", **IDS},
        {"name": "H+", "hmdb_id": "HMDB0000059"},
    ]}}
    summary = resolve_compounds_prefreeze(
        payload, db_resolver=NO_DB_RESOLVER, strict_db=False,
        name_index=PathwhizNameIndex(data), report={},
    )
    assert [r["name"] for r in payload["entities"]["compounds"]] == ["biotin", "Hydrogen Ion"]
    canon = summary["resolution_report"]["name_canonicalization"]
    assert [e["to"] for e in canon["compounds"]] == ["Hydrogen Ion"]
    refused = canon["compounds_refused"]
    keys = [(e["name"], e["index"], e["id_value"], e["record_id"]) for e in refused]
    assert sorted(keys) == sorted(set(keys)), "a refusal was filed more than once"
    assert sorted(k[1] for k in keys) == ["chebi", "hmdb", "kegg"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
