"""F13: NCBI PMC fallback when Europe PMC fullTextXML fails."""
from types import SimpleNamespace

from t2pw.mapping import map_ids
from t2pw.mapping.map_ids import _europepmc_full_text

ITEM = {"source": "MED", "id": "1", "pmcid": "PMC3381939"}
JATS = "<article><front><abstract><p>abs</p></abstract></front>{body}</article>"


class Fake:
    def __init__(self, epmc, ncbi):
        self.epmc, self.ncbi, self.urls = epmc, ncbi, []

    def get(self, url, params=None):
        self.urls.append((url, params))
        r = self.epmc if "europepmc" in url else self.ncbi
        if isinstance(r, Exception):
            raise r
        return r


def _r(code, text=""):
    return SimpleNamespace(status_code=code, text=text)


def test_flag_unset_no_ncbi_call(monkeypatch):
    monkeypatch.delenv("T2PW_NCBI_FULLTEXT", raising=False)
    body = JATS.format(body="<body><p>glucose to pyruvate</p></body>")
    c = Fake(_r(500), _r(200, body))
    assert _europepmc_full_text(c, ITEM) == ""
    assert all("europepmc" in u for u, _ in c.urls)


def test_f13(monkeypatch):
    monkeypatch.setenv("T2PW_NCBI_FULLTEXT", "1")
    monkeypatch.setattr(map_ids, "_ncbi_throttle", lambda: None)
    body = JATS.format(body="<body><p>glucose to pyruvate</p></body>")
    c = Fake(_r(500), _r(200, body))
    assert "glucose to pyruvate" in _europepmc_full_text(c, ITEM)
    assert c.urls[-1][1]["db"] == "pmc" and c.urls[-1][1]["id"] == "3381939"
    assert _europepmc_full_text(Fake(_r(500), TimeoutError()), ITEM) == ""
    assert _europepmc_full_text(Fake(_r(500), _r(200, JATS.format(body=""))), ITEM) == ""
