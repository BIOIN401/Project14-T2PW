"""Job 134: request spacing shared through the cache folder, and no more requests to a database that answers 403."""
import msvcrt
import os

import pytest

from t2pw_slim.lookup.cache import Cache, CachedFetcher
from t2pw_slim.lookup.http import FetchError, Throttle, UrllibFetcher
from t2pw_slim.lookup.limit import LOCK_TRIES


def refusing():
    sent = []
    return sent, UrllibFetcher(Throttle(0), opener=lambda u, h, t: sent.append(u) or (403, {}, b""))


def test_a_database_403_ends_requests_to_that_host_and_caches_nothing(tmp_path):
    sent, inner = refusing()
    f = CachedFetcher(inner, Cache(str(tmp_path)), "2026-12-23")
    for path in ("a", "b"):
        with pytest.raises(FetchError, match="refused this machine") as e:
            f.get_text("https://rest.uniprot.org/uniprotkb/" + path)
        assert e.value.status == 403
    assert len(sent) == 1 and not list(tmp_path.rglob("*.json"))


@pytest.mark.parametrize("url,kind", [("https://publisher.example/x", "get_text"),
                                      ("https://api.core.ac.uk/v3/search/works", "get_json"),
                                      ("https://www.ebi.ac.uk/europepmc/webservices/rest/PMC1/fullTextXML", "get_text"),
                                      ("https://rest.uniprot.org/1.pdf", "get_bytes")])
def test_other_403s_keep_their_meaning(url, kind):
    sent, f = refusing()
    for _ in range(2):
        with pytest.raises(FetchError, match="HTTP 403 for"):
            getattr(f, kind)(url)
    assert len(sent) == 2


def throttle(folder, now, interval=0.34):
    slept = []
    return slept, Throttle(interval, clock=lambda: now, sleep=slept.append, folder=str(folder))


def test_two_processes_share_the_spacing_but_not_a_longer_interval(tmp_path):
    a, b = throttle(tmp_path, 100.0, 1.36)[1], throttle(tmp_path, 100.0, 1.36)[1]
    assert a.wait("h.org") == 0.0
    assert b.wait("h.org") == pytest.approx(0.34)
    assert b.wait("other.org") == 0.0


@pytest.mark.parametrize("saved", [b"999999.0", b"not a time", b"nan", b""])
def test_a_stale_or_damaged_file_costs_nothing(tmp_path, saved):
    (tmp_path / "host_h.org_8080").write_bytes(saved)
    assert throttle(tmp_path, 100.0)[1].wait("H.org:8080") == 0.0


def test_a_held_lock_costs_a_bounded_wait_then_the_request_goes_on(tmp_path):
    fd = os.open(str(tmp_path / "host_h.org"), os.O_RDWR | os.O_CREAT)
    try:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        slept, t = throttle(tmp_path, 100.0)
        assert t.wait("h.org") == 0.0 and len(slept) == LOCK_TRIES - 1
    finally:
        os.close(fd)


def test_no_folder_or_an_unusable_one_spaces_as_before(tmp_path):
    (tmp_path / "file").write_text("x")
    for folder in (None, str(tmp_path / "file")):
        t = Throttle(0.34, clock=lambda: 5.0, sleep=lambda s: None, folder=folder)
        assert [t.wait("h.org"), t.wait("h.org")] == [0.0, pytest.approx(0.34)]
