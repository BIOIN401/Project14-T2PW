"""Add a refresh_pathbank_names test (fake DB; build, fail closed, shrink guard)."""
from pathlib import Path
P = Path("C:/t/vis18/tests/test_vis18_accurate_fallback.py")
s = P.read_text(encoding="utf-8")
s = s.rstrip() + '''


class _FakeDb:
    def __init__(self, rows, error=""):
        self.rows, self.last_error = rows, error

    def _query(self, sql, params):
        return self.rows


def test_refresh_pathbank_names_builds_and_fails_closed(tmp_path) -> None:
    from t2pw.mapping import refresh_pathbank_names as R
    rows = [{"id": 40972, "name": "2-dehydropantoate", "synonyms": "Ketopantoate, 2-ketopantoate"},
            {"id": 7, "name": "x" * 200, "synonyms": None}]
    names = R.build(rows)
    assert "|2ketopantoate" in names["40972"] and "|ketopantoate" in names["40972"] and "7" not in names  # too long
    out = tmp_path / "names.json.gz"
    assert len(R.refresh(out, db=_FakeDb(rows))) == 1
    for db in (_FakeDb([], ""), _FakeDb(rows, "OperationalError: (2003, host)")):
        with pytest.raises(RuntimeError):
            R.refresh(tmp_path / "other.json.gz", db=db)
    big = [{"id": i, "name": f"compound {i}", "synonyms": ""} for i in range(1, 21)]
    R.refresh(out, db=_FakeDb(big))
    with pytest.raises(RuntimeError, match="shrank"):
        R.refresh(out, db=_FakeDb(big[:5]))
    assert len(R.refresh(out, db=_FakeDb(big[:5]), allow_shrink=True)) == 5
'''
P.write_text(s + "\n", encoding="utf-8")
print("ok")
