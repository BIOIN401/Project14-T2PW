"""VIS-13: a PathBank compound id matched on PathBank's short name alone is not written (no <id>, pwc-id, short-name or
the ids that came with it) when the short name means another compound: it is another compound's name / synonym, our
name matches only after dropping a Greek letter, or the record holds a tie of different rows sharing it. Real
abbreviations (a PathBank synonym, or a compound PathBank's curated pathways draw) and duplicate rows keep their id."""
from __future__ import annotations

import pytest

from test_pwml_writer import _build_pwml_for_ir, _minimal_pwml_ir_with_compounds
from t2pw.mapping import refresh_short_names
from t2pw.pwml import writer


def _rec(name: str, pid: int, full: str, short: str, ids: dict | None = None, key: str = "cmp_1", tie: tuple = (),
         **extra) -> dict:
    """A compound as the stored payloads carry it: legacy (unverified) PathBank id plus the mapping candidate; ``tie``
    adds candidates (id, name) with the same short name, as an ambiguous exact-name match leaves them."""
    ids = dict(ids or {})
    record = {
        "key": key, "name": name, "pathwhiz_id": pid, "pathbank_compound_id": pid, "db_status": "legacy_id_unverified",
        "mapped_ids": {**ids, "pathbank_compound_id": str(pid)},
        "mapping_meta": {"pathbank_compound_id": pid, "resolved_name": full, "resolution": {"status": "matched"},
                         "candidates": [{"pathbank_compound_id": pid, "name": full, "short_name": short, "mapped_ids": ids}]},
    }
    record["mapping_meta"]["candidates"] += [{"pathbank_compound_id": i, "name": n, "short_name": short} for i, n in tie]
    record.update(extra)
    return record


def _written(records: list[dict]) -> list[dict]:
    builder, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds(records))
    return [{"id": int(c.findtext("id")), "pwc": c.findtext("pwc-id"), "hmdb": c.findtext("hmdb-id") or None,
             "chebi": c.findtext("chebi-id") or None, "pubchem": c.findtext("pubchem-cid") or None,
             "short": c.findtext("short-name")} for c in root.findall(".//compounds/compound")]


MK_TIE = ((17369, "Momordicoside K"), (21742, "Melongoside K"), (22089, "Moracin K"))

# Every refused case is a wrong id in the VIS-13 audit (corpus + showcases), in the shape the corpus record has.
REFUSED = [
    ("MK", 15980, "Melleolide K", "MK", {"hmdb": "HMDB0035001", "pubchem": "9867602"}, MK_TIE),  # shared + record tie
    ("Mg2", 58034, "MG2(16:0/0:0/0:0)", "MG2", {}, ()),  # MG2 = Mg2+ (magnesium)
    ("UMP", 41234, "UDP-N-Acetylmuramoyl-L-alanyl-D-glutamyl-L-lysyl-D-alanyl-D-alanine", "UMP",
     {"chebi": "CHEBI:17277", "pubchem": "440448"}, ()),  # UMP = uridine monophosphate
    ("SAM", 14804, "(S)-2-Methylbutanoic acid", "SAM",
     {"hmdb": "HMDB0033742", "chebi": "CHEBI:38655", "pubchem": "448893"}, ()),  # SAM = S-adenosylmethionine
    ("Pi", 629, "Pentacarboxylporphyrin I", "PI", {"hmdb": "HMDB0000789"}, ()),  # Pi = phosphate
    ("α-KG", 6344, "Ketoprofen glucuronide", "KG", {"hmdb": "HMDB0010334", "pubchem": "131281"}, ()),  # Greek dropped
    ("CDG", 15706, "Cinncassiol D1 glucoside", "CDG", {"hmdb": "HMDB0034677"}, ((99001, "another CDG row"),)),
]

# Correct ids that must stay: audit-right, the reviewer's list (VIS-13 review round 1) and duplicate rows.
KEPT = [
    ("GTP", 986, "Guanosine triphosphate", "GTP", {"hmdb": "HMDB0001273"}),  # PathBank lists "GTP" as a synonym
    ("PRPP", 190, "Phosphoribosyl pyrophosphate", "PRPP", {"hmdb": "HMDB0000280"}),
    ("Neu5Ac", 155, "N-Acetylneuraminic acid", "Neu5Ac", {"hmdb": "HMDB0000230"}),
    ("O2", 1065, "Oxygen", "O2", {"hmdb": "HMDB0001377"}),
    ("UDP-Glc", 193, "Uridine diphosphate glucose", "UDPG", {"hmdb": "HMDB0000286"}),  # not a short-name match
    ("Kdo", 57926, "3-deoxy-D-manno-2-octulosonate", "3dDmanO", {}),
    ("lactate", 122, "L-Lactic acid", "Lactate", {"hmdb": "HMDB0000190"}),  # full name agrees (VIS-9 rule)
    ("Gln", 500, "L-Glutamine", "Gln", {"hmdb": "HMDB0000641"}),  # curated rows: PathBank's synonyms omit these
    ("L-Gln", 500, "L-Glutamine", "Gln", {"hmdb": "HMDB0000641"}),
    ("Pro", 106, "L-Proline", "Pro", {"hmdb": "HMDB0000162"}),
    ("Man", 111, "D-Mannose", "Man", {"hmdb": "HMDB0000169"}),
    ("S1P", 188, "Sphingosine 1-phosphate", "S1P", {"hmdb": "HMDB0000277"}),
    ("aKG", 134, "Oxoglutaric acid", "aKG", {"hmdb": "HMDB0000208"}),
    ("ACP", 104621, "Acyl-carrier protein", "ACP", {}),  # shared with adenosyl cobinamide phosphate; no tie held
    ("Arg", 281137, "Arginine", "Arg", {}),  # duplicate rows of a curated compound
    ("Orn", 108676, "ORNITHINE", "ORN", {}),
    ("cAMP", 284410, "Cyclic Adenosine Monophosphate", "cAMP", {}),
    ("CoA", 112813, "CoenzymeA", "CoA", {}),
    ("PRPP", 108758, "5-Phospho-alpha-D-ribose 1-diphosphate", "PRPP", {}),
]


@pytest.mark.parametrize("name, pid, full, short, ids, tie", REFUSED)
def test_short_name_only_match_writes_no_id(name, pid, full, short, ids, tie) -> None:
    (out,) = _written([_rec(name, pid, full, short, ids, tie=tie)])
    assert out["id"] != pid and out["id"] >= 20000  # a local id, not the PathBank one
    assert out["pwc"] is None and out["short"] is None
    assert out["hmdb"] is None and out["pubchem"] is None and out["chebi"] is None  # the wrong row's ids go too


@pytest.mark.parametrize("name, pid, full, short, ids", KEPT)
def test_real_abbreviations_and_full_names_keep_their_id(name, pid, full, short, ids) -> None:
    (out,) = _written([_rec(name, pid, full, short, ids)])
    assert out["id"] == pid and out["hmdb"] == ids.get("hmdb")


def test_a_shared_short_name_needs_the_tie_in_the_record() -> None:
    assert _written([_rec("MK", 15980, "Melleolide K", "MK")])[0]["id"] == 15980  # no evidence held: kept


def test_a_synonym_that_agrees_with_the_full_name_confirms() -> None:
    (out,) = _written([_rec("SAM", 14804, "(S)-2-Methylbutanoic acid", "SAM", synonyms=["(S)-2-methylbutanoic acid"])])
    assert out["id"] == 14804


def test_an_independent_id_of_a_refused_record_stays() -> None:
    record = _rec("MK", 15980, "Melleolide K", "MK", {"hmdb": "HMDB0035001"}, tie=MK_TIE, kegg_id="C00828")
    builder, root = _build_pwml_for_ir(_minimal_pwml_ir_with_compounds([record]))
    compound = root.find(".//compounds/compound")
    assert compound.findtext("kegg-id") == "C00828" and not compound.findtext("hmdb-id")


def test_other_compounds_keep_their_local_ids() -> None:
    novel = {"key": "cmp_0", "name": "novel compound X"}
    refused = _rec("UMP", 41234, "UDP-MurNAc-pentapeptide", "UMP", key="cmp_1")
    out = _written([novel, refused, {"key": "cmp_2", "name": "novel Y"}])
    assert [o["id"] for o in out] == [20000, 20002, 20001]  # the refused record takes the next local id last


@pytest.mark.parametrize("content", [
    None, "", "not json", "[]", '{"other": [1]}', '{"not_synonym": 5}', '{"not_synonym": [986]}',
    '{"not_synonym": [], "owned": [], "shared": [], "curated": []}',
    '{"not_synonym": ["x"], "owned": [], "shared": [], "curated": [1]}',
])
def test_missing_or_malformed_list_refuses_every_short_name_only_match(monkeypatch, tmp_path, caplog, content) -> None:
    path = tmp_path / "pathbank_short_names.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(writer, "_SHORT_NAMES_PATH", path)
    writer._short_name_lists.cache_clear()
    try:
        with caplog.at_level("WARNING", logger=writer.__name__):
            assert _written([_rec("GTP", 986, "Guanosine triphosphate", "GTP")])[0]["id"] != 986
            assert _written([_rec("lactate", 122, "L-Lactic acid", "Lactate")])[0]["id"] == 122  # full name confirms
        assert sum("no short-name-only PathBank id" in r.getMessage() for r in caplog.records) == 1
    finally:
        writer._short_name_lists.cache_clear()


class _FakeDb:
    def __init__(self, answers, error=""):
        self.answers, self.last_error = list(answers), error

    def _query(self, sql, args):
        return self.answers.pop(0)


def test_refresh_short_names_builds_fails_closed_and_guards_shrinking(tmp_path) -> None:
    rows = [{"id": 1, "name": "L-Glutamine", "short_name": "Gln", "synonyms": "Glutamine", "hmdb_id": "HMDB1"},
            {"id": 2, "name": "Uridine monophosphate", "short_name": "UMP", "synonyms": "UMP", "hmdb_id": "HMDB2"},
            {"id": 3, "name": "UDP-MurNAc-pentapeptide", "short_name": "UMP", "synonyms": "", "hmdb_id": "HMDB3"},
            {"id": 4, "name": "Guanosine triphosphate", "short_name": "GTP", "synonyms": "GTP"}]
    assert refresh_short_names.build(rows, [1]) == {"not_synonym": [1, 3], "owned": [3], "shared": [3], "curated": [1]}
    out = tmp_path / "s.json"
    assert refresh_short_names.refresh(out, db=_FakeDb([rows, [{"id": 1}]]))["owned"] == [3]
    with pytest.raises(RuntimeError) as err:  # never repeats the resolver's message (it can name the DB host)
        refresh_short_names.refresh(out, db=_FakeDb([[]], error="db_query_failed: somehost"))
    assert "somehost" not in str(err.value)
    with pytest.raises(RuntimeError, match="no rows"):
        refresh_short_names.refresh(out, db=_FakeDb([[]]))
    with pytest.raises(RuntimeError, match="shrank"):
        refresh_short_names.refresh(out, db=_FakeDb([rows[1:], [{"id": 1}]]))
    assert refresh_short_names.refresh(out, db=_FakeDb([rows[1:], [{"id": 1}]]), allow_shrink=True)["not_synonym"] == [3]
