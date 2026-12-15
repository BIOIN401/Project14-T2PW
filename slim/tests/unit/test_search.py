"""Search by name: no keyword screen, the relevance call decides, a zero-pass search gives reasons."""
import json

from sample import FakeFetcher, FakeLLM, settings

from t2pw_slim.inputs.search import find_papers

EPMC = {"resultList": {"result": [
    {"pmid": "111", "title": "Carnitine biosynthesis enzymes", "abstractText": "TMLD converts trimethyllysine ...",
     "pubYear": "2020"},
    {"pmid": "222", "title": "Carnitine and heart failure", "abstractText": "We gave patients carnitine ...",
     "pubYear": "2021"},
    {"title": "no pmid preprint"}]}}
ESEARCH = {"esearchresult": {"idlist": ["111", "333"]}}
EFETCH = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>333</PMID><Article><ArticleTitle>Carnitine in yeast
</ArticleTitle><Abstract><AbstractText>Yeast makes carnitine from lysine by four steps.</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def _llm(table):
    def reply(user):
        for k, v in table.items():
            if k in user:
                return v
        return {"states_steps": False, "steps_seen": 0, "organism": None, "why": "x"}
    return FakeLLM({"relevance": reply})


def test_relevance_keeps_step_papers_only(tmp_path):
    f = FakeFetcher({"europepmc": EPMC, "esearch": ESEARCH, "efetch": EFETCH})
    llm = _llm({"TMLD": {"states_steps": True, "steps_seen": 4, "organism": "Homo sapiens", "why": "names TMLD"},
                "Yeast makes": {"states_steps": True, "steps_seen": 4, "organism": "Saccharomyces cerevisiae",
                                "why": "yeast"}})
    res = find_papers(f, llm, settings(tmp_path), "carnitine biosynthesis", "Homo sapiens", tmp_path)
    assert res.pmids == ["111"]
    saved = json.loads((tmp_path / "search.json").read_text())
    assert {c["pmid"] for c in saved["candidates"]} == {"111", "222", "333"}
    assert 'TITLE_ABS:"carnitine biosynthesis"' in saved["queries"]["europepmc"]
    assert len(llm.asked) == 3  # one call per paper, no keyword screen before it


def test_zero_pass_gives_reasons(tmp_path):
    f = FakeFetcher({"europepmc": EPMC, "esearch": {"esearchresult": {"idlist": []}}})
    res = find_papers(f, _llm({}), settings(tmp_path), "carnitine biosynthesis", "Homo sapiens", None)
    assert res.pmids == []
    assert any("none names steps" in r for r in res.reasons)
    assert any("PubMed returned no paper" in r for r in res.reasons)
