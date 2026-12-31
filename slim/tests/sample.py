"""A small Pathway shared by the unit tests."""
from t2pw_slim.model import (Check, Compound, Evidence, Participant, Pathway, Place, Protein,
                             Reaction, Regulation, Transport)


def make() -> Pathway:
    ev = [Evidence(kind="paper", paper="PMID:1", quote="A makes B")]
    pw = Pathway(name="Test", organism="Homo sapiens", taxon=9606, lineage="Eukaryota")
    pw.places.append(Place(key="cytosol", name="Cytosol", go="GO:0005829", evidence=ev))
    pw.compounds += [Compound(id="c1", name="A", chebi="CHEBI:1", evidence=ev),
                     Compound(id="c2", name="B", evidence=ev)]
    pw.proteins.append(Protein(id="p1", name="enzyme A", ec=["1.1.1.1"], evidence=ev))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2", 2.0)],
                                 enzymes=["p1"], place="cytosol", evidence=ev))
    pw.transports.append(Transport(id="t1", cargo=["c2"], from_place="cytosol", to_place=None, evidence=ev))
    pw.regulations.append(Regulation(id="g1", regulator="c2", target="r1", effect="inhibits", evidence=ev))
    pw.checks.append(Check(name="chebi_agrees", about="c1", verdict="pass", source="chebi", field="chebi"))
    pw.note("pathway", "info", "hello")
    return pw


def settings(tmp_path, **extra):
    """Settings for tests: no .env file is read, and the cache sits in tmp_path."""
    from pathlib import Path

    from t2pw_slim import config
    env = {"OPENROUTER_API_KEY": "sk-or-test", "SLIM_CACHE_DIR": str(tmp_path / "cache"),
           "SLIM_OUT_DIR": str(tmp_path / "runs"), "NCBI_EMAIL": "test@example.org", "UNPAYWALL_EMAIL": "unpaywall-test"}
    env.update({k: str(v) for k, v in extra.items()})
    return config.load(env_file=Path(tmp_path) / "no.env", environ=env)


class FakeFetcher:
    """Answers lookups from a dict of url-substring -> reply. Anything else returns None (as if not found)."""

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.calls = []
        self.headers = []  # the extra headers of every call (None when none)

    def _find(self, url, params, headers=None):
        key = url + " " + str(sorted((params or {}).items()))
        self.calls.append(key)
        self.headers.append(headers)
        for sub, val in self.replies.items():
            if sub in key:
                if isinstance(val, Exception):
                    raise val
                return val
        return None

    def get_json(self, url, params=None, headers=None):
        return self._find(url, params, headers)

    def get_text(self, url, params=None):
        return self._find(url, params)

    def get_bytes(self, url, params=None):
        return self._find(url, params)


class FakeLLM:
    """ask_json returns the reply for the first prompt_version prefix that matches."""

    def __init__(self, replies):
        from t2pw_slim.llm.client import Reply
        self.Reply = Reply
        self.replies = replies
        self.asked = []
        self.last_provider, self.last_model = "fake", "fake-model"

    def ask_json(self, system, user, prompt_version, require=None, fresh=False, schema=None):
        self.asked.append((prompt_version, user[:200]))
        for k, v in self.replies.items():
            if prompt_version.startswith(k):
                data = v(user) if callable(v) else v
                return self.Reply(data=data, raw="", provider="fake", model="fake-model")
        return self.Reply(data=None, raw="", provider="fake", model="fake-model", problems=["no fake reply"])
