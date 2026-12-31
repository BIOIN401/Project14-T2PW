"""Offline end to end: pasted text -> pathway.json, SBML, drawing, checks; and the stops."""
import json

from sample import FakeFetcher, FakeLLM, settings

from t2pw_slim.lookup.http import FetchError
from t2pw_slim.run import Request, run

TEXT = ("Shikimate kinase (SK1) phosphorylates shikimate to shikimate 3-phosphate in the chloroplast. "
        "EPSP synthase converts shikimate 3-phosphate to EPSP.")
EXTRACT = {"steps": [
    {"kind": "reaction", "inputs": [{"name": "shikimate", "coef": None}],
     "outputs": [{"name": "shikimate 3-phosphate", "coef": None}],
     "enzymes": [{"name": "shikimate kinase", "gene": "SK1", "ec": "2.7.1.71"}], "place": "chloroplast",
     "from_place": None, "to_place": None, "cargo": [], "reversible": None, "certainty": "stated",
     "quote": "Shikimate kinase (SK1) phosphorylates shikimate to shikimate 3-phosphate in the chloroplast"},
    {"kind": "reaction", "inputs": [{"name": "shikimate 3-phosphate", "coef": None}],
     "outputs": [{"name": "EPSP", "coef": None}], "enzymes": [{"name": "EPSP synthase", "gene": None, "ec": None}],
     "place": None, "from_place": None, "to_place": None, "cargo": [], "reversible": None, "certainty": "stated",
     "quote": "EPSP synthase converts shikimate 3-phosphate to EPSP"}],
    "regulations": [], "synonyms": [], "organism_in_text": "Arabidopsis thaliana"}


def test_offline_run_writes_everything(tmp_path):
    # every database is down: the run still finishes, with unknown verdicts and notes, nothing dropped
    f = FakeFetcher({"http": FetchError("offline")})
    res = run(Request(texts=[TEXT], pathway_name="shikimate pathway", organism="Arabidopsis thaliana"),
              settings(tmp_path), out_dir=tmp_path / "out", fetcher=f, llm=FakeLLM({"extract": EXTRACT}))
    assert res.status == "ok", res.message
    rd = res.run_dir
    for n in ("pathway.json", "pathway.sbml", "summary.json", "checks.md", "notes.md"):
        assert (rd / n).exists(), n
    pw = json.loads((rd / "pathway.json").read_text())
    assert len(pw["reactions"]) == 2 and len(pw["compounds"]) == 3
    assert any(c["verdict"] == "unknown" for c in pw["checks"])
    assert json.loads((rd / "summary.json").read_text())["status"] == "ok"


def test_empty_extraction_stops_with_reason(tmp_path):
    res = run(Request(texts=[TEXT], pathway_name="x", organism="Arabidopsis thaliana"), settings(tmp_path),
              out_dir=tmp_path / "out", fetcher=FakeFetcher(), llm=FakeLLM({"extract": {"steps": []}}))
    assert res.status == "failed" and "steps" in res.message
    assert json.loads((res.run_dir / "summary.json").read_text())["status"] == "failed"


def test_no_input_stops(tmp_path):
    res = run(Request(organism="Homo sapiens"), settings(tmp_path), out_dir=tmp_path / "out", fetcher=FakeFetcher(), llm=FakeLLM({}))
    assert res.status == "failed" and "PubMed ids" in res.message


def test_drawing_survives_rhea_added_participants(tmp_path):
    # a participant that Rhea added must reach the drawing code as {"source": "rhea"}, never a bool
    from t2pw_slim.model import Pathway
    from t2pw_slim.out import drawing
    f = FakeFetcher({"http": FetchError("offline")})
    res = run(Request(texts=[TEXT], pathway_name="shikimate pathway", organism="Arabidopsis thaliana"),
              settings(tmp_path), out_dir=tmp_path / "out", fetcher=f, llm=FakeLLM({"extract": EXTRACT}))
    assert res.status == "ok", res.message
    pw = Pathway.load(res.run_dir / "pathway.json")
    r = pw.reactions[0]
    pw.run["rhea_added"] = {r.id: [r.inputs[0].ref]}
    assert drawing._added(pw, r.id, r.inputs[0].ref) == {"source": "rhea"}
    assert drawing._added(pw, r.id, r.outputs[0].ref) is None
    out = tmp_path / "draw"
    out.mkdir()
    assert drawing.draw(pw, out) == []
    assert (out / "pathway.svg").stat().st_size > 0
    assert (out / "pathway.html").exists()
