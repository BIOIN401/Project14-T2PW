"""Job 404 part B: the rows of received.json, built from literal input."""
from t2pw_slim.model import Evidence, Note, Paper, Pathway, Reaction
from t2pw_slim.out.received import build


def _pw():
    pw = Pathway(name="x", organism="Homo sapiens")
    pw.papers = [Paper(id="PMID:111", text_source="abstract_only", chars=900, found_by="search")]
    pw.reactions = [Reaction(id="r1", inputs=[], outputs=[], status="filled", ec=["1.1.1.21"],
                             evidence=[Evidence(kind="db", db="KEGG", accession="R00001"),
                                       Evidence(kind="paper", paper="PMID:111", quote="q")])]
    pw.notes = [Note(about="pathway", level="warn", text="PMID:5 part 0: one step was dropped because it was malformed: "
                                                         "transport without cargo: SECRET QUOTE TEXT")]
    return pw


SEARCH = {"kept": ["111"], "reasons": ["OpenAlex could not be reached"], "candidates": [
    {"pmid": "111", "states_steps": True, "organism_score": 1.0},
    {"pmid": "222", "states_steps": False, "organism_score": 1.0},
    {"pmid": "333", "states_steps": None},
    {"pmid": "444", "states_steps": True, "organism_score": 1.0},
    {"pmid": "555", "states_steps": True, "organism_score": 0.0},
    {"pmid": "666", "states_steps": False, "why": "no abstract to judge"},
    {"pmid": "777", "states_steps": None, "why": "no readable reply"}]}
AGENT = [{"turn": 1, "call": 1, "tool": "kegg", "args": {"q": "SECRET"}, "ok": True, "error": "", "ids": ["R00001", "R00002"]},
         {"turn": 2, "tool": "kegg", "args": {"q": "SECRET"}, "repeat": True, "of_call": 1},
         {"turn": 3, "error": "6 searches in a row added nothing"}]
LOG = [("rest.kegg.jp", "/get/R00001+R00002", False, "answered"), ("rest.kegg.jp", "/get/R00001", False, "answered"),
       ("rest.uniprot.org", "/uniprotkb/P12345.json", False, "down"), ("rest.uniprot.org", "/uniprotkb/search", True, "answered"),
       ("www.rhea-db.org", "/rhea/99999.json", False, "none"),
       ("rest.kegg.jp", "/get/ec:1.1.1.21", False, "answered"), ("rest.kegg.jp", "/get/rn00010/kgml", False, "answered"),
       ("pubchem.ncbi.nlm.nih.gov", "/rest/pug/compound/name/glucose/JSON", False, "answered")]


def test_rows_and_counts():
    got = build(_pw(), SEARCH, AGENT, LOG)
    why = {(r["what"], r["id"]): r for r in got["rows"]}
    assert why["paper", "PMID:111"]["used"] and "1 step(s) cite it, 1 of them solid" in why["paper", "PMID:111"]["why"]
    assert why["paper", "PMID:222"]["why"] == "relevance no"
    assert "not judged" in why["paper", "PMID:333"]["why"] and "over the limit" in why["paper", "PMID:444"]["why"]
    assert "another organism" in why["paper", "PMID:555"]["why"]
    assert why["record", "R00001"]["used"] and why["record", "R00002"]["why"] == "answered, nothing took it"
    assert why["record", "P12345"]["why"] == "refused or down" and why["record", "99999"]["why"] == "no answer"
    assert why["record", "(search)"]["used"] is False
    assert why["model step", ""]["why"] == "transport without cargo"
    c = got["counts"]
    assert c["records"] == 7 and c["records_used"] == 2  # R00001 once though asked twice; ec:1.1.1.21 taken; kgml names the map; JSON is a search
    assert c["search_calls"] == 2 and c["search_calls_repeated"] == 1 and c["ids_taken_by_no_step"] == 1
    assert why["record", "ec:1.1.1.21"]["used"] and why["record", "rn00010"]["why"] == "answered, nothing took it"
    assert why["paper", "PMID:666"]["why"] == "no abstract to judge" and why["paper", "PMID:777"]["why"] == "no readable reply"
    assert "R00002" in why["search call", "call 1"]["why"]


def test_nothing_secret_is_written():
    text = str(build(_pw(), SEARCH, AGENT, LOG))
    assert "SECRET" not in text and "api_key" not in text and "email=" not in text


def test_empty_run():
    got = build(Pathway(name="", organism="x"), {}, [], [])
    assert got["rows"] == [] and got["counts"]["papers"] == 0


def test_second_loop_and_url_cut():
    agent = [{"turn": 1, "call": 1, "tool": "kegg", "ids": [], "error": "HTTP 500 for https://x.org/a?api_key=SECRET", "loop": "nopaper "}]
    got = build(Pathway(name="", organism="x"), {"reasons": ["down https://y.org/q?email=a@b.c now"]}, agent, [])
    text = str(got)
    assert got["counts"]["search_calls"] == 1 and "nopaper call 1" in text and "SECRET" not in text and "a@b.c" not in text
