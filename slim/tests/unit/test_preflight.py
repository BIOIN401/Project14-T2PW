"""Pre-flight (ERRORS.md A5) and the target-aware name search (A6). Offline: a fake fetcher, no LLM."""
import json
import re
from pathlib import Path

from sample import FakeFetcher, FakeLLM, settings
from test_oa_pdf import BLOCK_XML, RECORD, fake

from t2pw_slim import cli
from t2pw_slim.inputs import preflight
from t2pw_slim.inputs.search import find_papers
from t2pw_slim.inputs.target import names_in, search_names, target_names, target_of

OLS = {"response": {"docs": [{"obo_id": "CHEBI:15756", "label": "hexadecanoic acid",
                              "synonym": ["palmitic acid", "n-hexadecanoic acid"]}]}}
CHEBI = {"chebi_accession": "CHEBI:15756", "id": 15756, "name": "hexadecanoic acid",
         "names": {"SYNONYM": [{"name": "1-pentadecanecarboxylic acid"}, {"name": "C16 fatty acid"},
                               {"name": "Cetyl acid"}, {"name": "<small>L</small>-x"}, {"name": "cetylic acid"},
                               {"name": "n-hexadecanoic acid"}, {"name": "palmitic acid"}, {"name": "PA"}]}}
FULL_XML = ("<article><body><sec><title>Results</title><p>" + "Palmitic acid is made by fatty acid synthase. " * 30 +
            "</p></sec></body></article>")
ABSTRACT_REC = RECORD.replace("Short abstract.", "Hexadecanoic acid is made in plastids.")


def _chebi(extra=None):
    return {"ols4": OLS, "compound/15756": CHEBI, **(extra or {})}


def test_target_and_synonyms():
    f = FakeFetcher(_chebi())
    assert target_of("Hexadecanoic acid biosynthesis") == "hexadecanoic acid"
    target, names = target_names(f, "Hexadecanoic acid biosynthesis")
    assert target == "hexadecanoic acid" and "palmitic acid" in names
    assert not any("<" in n for n in names)
    sn = search_names(target, names, 6)  # for the query: the label, the -ate forms, palmitic acid; no digits, no repeats
    assert sn[0] == "hexadecanoic acid" and {"palmitic acid", "palmitate", "hexadecanoate"} <= set(sn[:6])
    assert not any(re.search(r"\d", n) for n in sn) and "n-hexadecanoic acid" not in sn
    assert "PA" not in names  # 3 letters or fewer are abbreviations, too easy to hit by accident
    assert names_in("Palmitic acid was measured", names) == ["palmitic acid"]
    assert names_in("palmiticacid and hexadecanoic-acidic", names) == []  # whole words only


def test_publisher_blocked_row_lands_in_pdf_list(tmp_path):
    """22303266: the publisher blocks the XML, so the row is abstract only and the DOI link is listed."""
    f = fake(_chebi({"openalex": None, "unpaywall": None}))
    rep = preflight.preflight(f, settings(tmp_path), [("7", "22303266", "Histidine biosynthesis", "Arabidopsis thaliana")])
    row, = rep["rows"]
    assert row["text_source"] == "abstract_only" and row["fetch_reason"] == "publisher_blocks"
    pdf, = rep["pdfs"]
    assert pdf["doi_link"] == "https://doi.org/10.1199/tab.0141" and pdf["save_as"] == "22303266.pdf"
    assert pdf["pmc_link"].endswith("PMC3266711/")


def test_full_text_row_needs_no_pdf_and_names_its_target(tmp_path):
    f = FakeFetcher(_chebi({"'pubmed'": RECORD, "europepmc": FULL_XML}))
    rep = preflight.preflight(f, settings(tmp_path), [("1", "36762506", "Hexadecanoic acid biosynthesis", "Arabidopsis")])
    row, = rep["rows"]
    assert row["full_text"] and row["text_source"] == "europepmc_fulltext" and rep["pdfs"] == []
    assert row["warn"] == "" and row["target_named"] == ["palmitic acid"]  # named only by a synonym: no warning


def test_wrong_paper_warns(tmp_path):
    """A5: a text that never names the target or a synonym (the melon and camelina cases) is warned about."""
    f = FakeFetcher(_chebi({"'pubmed'": RECORD, "europepmc": FULL_XML.replace("Palmitic acid", "Sucrose")}))
    rep = preflight.preflight(f, settings(tmp_path), [("4", "20065117", "Hexadecanoic acid biosynthesis", "Cucumis melo")])
    assert 'never names "hexadecanoic acid"' in rep["rows"][0]["warn"]
    f = fake(_chebi({"'pubmed'": ABSTRACT_REC, "openalex": None, "unpaywall": None}), ABSTRACT_REC)
    rep = preflight.preflight(f, settings(tmp_path), [("4", "1", "Hexadecanoic acid biosynthesis", "Cucumis melo")])
    assert rep["rows"][0]["warn"] == "" and "abstract" in json.dumps(rep["pdfs"] and "abstract")


def test_cli_prints_and_writes_json(tmp_path, capsys, monkeypatch):
    batch = tmp_path / "batch.txt"
    batch.write_text("1|22303266|Histidine biosynthesis|Arabidopsis thaliana\n\n# c\n2|abc|X|Y\n", encoding="utf-8")
    f = fake(_chebi({"openalex": None, "unpaywall": None}))
    monkeypatch.setattr("t2pw_slim.lookup.net.fetcher", lambda cache_dir, inner=None, **kw: f)
    s = settings(tmp_path)
    monkeypatch.setattr(cli.config, "load", lambda env_file=None: s)
    assert cli.main(["preflight", str(batch)]) == 0
    out = capsys.readouterr().out
    assert "abstract only: the publisher blocks" in out and "https://doi.org/10.1199/tab.0141" in out
    assert "save as 22303266.pdf" in out and "nothing fetched" in out
    saved = json.loads(Path(str(batch) + ".preflight.json").read_text())
    assert len(saved["rows"]) == 2 and saved["rows"][1]["problems"] == ['"abc" is not a PubMed id']


EPMC = {"resultList": {"result": [
    {"pmid": "111", "title": "Palmitate synthesis", "abstractText": "FAS makes palmitic acid ...", "pubYear": "2020",
     "isOpenAccess": "N", "inPMC": "N", "hasPDF": "N"},
    {"pmid": "222", "title": "Hexadecanoic acid in plastids", "abstractText": "KAS steps ...", "pubYear": "2021",
     "isOpenAccess": "Y", "inPMC": "Y", "hasPDF": "Y"}]}}


def test_search_uses_target_queries_and_ranks_full_text_first(tmp_path):
    f = FakeFetcher(_chebi({"europepmc": EPMC, "esearch": {"esearchresult": {"idlist": []}}}))
    llm = FakeLLM({"relevance": {"states_steps": True, "steps_seen": 3, "organism": "Arabidopsis thaliana", "why": "x"}})
    res = find_papers(f, llm, settings(tmp_path), "Hexadecanoic acid biosynthesis", "Arabidopsis thaliana", tmp_path)
    assert res.pmids == ["222", "111"]  # 111 would win on the pmid tie-break alone; the open-access paper goes first
    q = json.loads((tmp_path / "search.json").read_text())["queries"]
    assert 'TITLE_ABS:"hexadecanoic acid" OR TITLE_ABS:"hexadecanoate"' in q["europepmc_target"]
    assert 'TITLE_ABS:"palmitic acid"' in q["europepmc_target"] and "<" not in q["europepmc_target"]
    assert '"palmitic acid"[tiab]' in q["pubmed_target"] and q["pubmed_target"].endswith("Arabidopsis thaliana[Organism]")
    assert any("TITLE_ABS" in c and "palmitic acid" in c for c in f.calls)  # the target query was really sent


def test_run_exit_code_abstract_only_is_success(tmp_path, monkeypatch):
    from types import SimpleNamespace
    s = settings(tmp_path)
    monkeypatch.setattr(cli.config, "load", lambda env_file=None: s)
    for status, code in (("ok", 0), ("abstract_only", 0), ("failed", 1)):
        monkeypatch.setattr("t2pw_slim.run.run", lambda *a, _s=status, **k: SimpleNamespace(status=_s, message="m", run_dir="d"))
        assert cli.main(["run", "--pmid", "1", "--organism", "x"]) == code


def test_one_pdf_per_pmid_and_palmitate(tmp_path):
    f = fake(_chebi({"openalex": None, "unpaywall": None}))
    rows = [("12", "22303266", "Histidine biosynthesis", "x"), ("44", "22303266", "Histidine biosynthesis", "x")]
    rep = preflight.preflight(f, settings(tmp_path), rows)
    assert len(rep["pdfs"]) == 1 and rep["pdfs"][0]["n"] == "12, 44"
    _, names = target_names(FakeFetcher(_chebi()), "Hexadecanoic acid biosynthesis")
    assert "palmitate" in names and names_in("Palmitate and 14:0 were measured", names) == ["palmitate"]


def test_hyphenated_name_keeps_its_punctuation_for_chebi():
    """Live row 26 (22025724): "indole 3 acetic acid" found nothing in ChEBI, so the row warned for no reason."""
    ols = {"response": {"docs": [{"obo_id": "CHEBI:16411", "label": "indole-3-acetic acid", "synonym": ["IAA", "auxin"]}]}}
    chebi = {"chebi_accession": "CHEBI:16411", "id": 16411, "name": "indole-3-acetic acid",
             "names": {"SYNONYM": [{"name": "auxin"}]}}
    f = FakeFetcher({"ols4": ols, "compound/16411": chebi})
    assert target_of("Indole-3-acetic acid biosynthesis") == "indole-3-acetic acid"
    target, names = target_names(f, "Indole-3-acetic acid biosynthesis")
    assert any("('q', 'indole-3-acetic acid')" in c for c in f.calls)
    assert "auxin" in names and names_in("Auxin (indole-3-acetic acid, IAA) was measured", names)
    assert search_names(target, names, 6)[0] == "indole-3-acetic acid"  # the target stays even with a digit in it
    _, names = target_names(f, "1H-Indole-3-acetic acid biosynthesis")  # the name PathBank uses
    assert "indole-3-acetic acid" in names and "auxin" in names
