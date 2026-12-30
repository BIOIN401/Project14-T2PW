"""Job 304: a stored "not found" is asked again after NOT_FOUND_DAYS; an answer is kept."""
from t2pw_slim.lookup.cache import NOT_FOUND_DAYS, expired


def entry(value, retrieved="2026-12-20"):
    return {"url": "u", "params": {}, "retrieved": retrieved, "value": value}


def test_old_not_found_expires():
    assert NOT_FOUND_DAYS == 7
    assert not expired(entry(None), "2026-12-26")
    assert expired(entry(None), "2026-12-27")


def test_an_answer_never_expires():
    for value in ({"id": 1}, "", [], {}, 0):
        assert not expired(entry(value), "2027-12-20")


def test_unreadable_date_is_left_alone():
    assert not expired(entry(None, ""), "2026-12-30")
    assert not expired({"value": None}, "2026-12-30")
    assert not expired(entry(None), "d")
