"""Gap search (ERRORS.md B1 to B3): a missing step is looked for in other papers, on the route to the target only.

The case is the abscisic acid route of the old build, which has no step from all-trans-neoxanthin to 9-cis-neoxanthin.
Everything is offline: a fake fetcher (search, PubMed record, full text), a fake LLM and a fake embedding server."""
import json
import urllib.error

from sample import FakeFetcher, FakeLLM, settings

from t2pw_slim.build.merge import merge
from t2pw_slim.llm import gap_papers as G
from t2pw_slim.llm.gap_papers import fill_gaps, route_gaps
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.model import Paper, Pathway
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.run import Request, run

QUOTE = "all-trans-neoxanthin is converted to 9-cis-neoxanthin by neoxanthin isomerase before cleavage by NCED"
FULL = ("## Results\nIn chloroplasts of the leaf, " + QUOTE + ". The cleavage product xanthoxin leaves the plastid. "
        + "Filler sentence about light. " * 20)
STEP = {"kind": "reaction", "inputs": [{"name": "all-trans-neoxanthin"}], "outputs": [{"name": "9-cis-neoxanthin"}],
        "enzymes": [{"name": "neoxanthin isomerase"}], "place": "chloroplast", "quote": QUOTE}


def step(ins, outs, enz, quote="q"):
    return {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
            "enzymes": [{"name": enz}], "place": "chloroplast", "quote": quote}


# the given paper has the route with a hole between all-trans-neoxanthin and 9-cis-neoxanthin
ABA = [step(["zeaxanthin"], ["antheraxanthin"], "ZEP"), step(["antheraxanthin"], ["violaxanthin"], "ZEP"),
       step(["violaxanthin"], ["all-trans-neoxanthin"], "NSY"), step(["9-cis-neoxanthin"], ["xanthoxin"], "NCED"),
       step(["xanthoxin"], ["abscisic aldehyde"], "ABA2"), step(["abscisic aldehyde"], ["abscisic acid"], "AAO3")]


def build(steps=ABA, name="Abscisic acid biosynthesis", organism="Arabidopsis thaliana"):
    pw = merge(Pathway(name=name, organism=organism), parse_extraction({"steps": steps}))
    pw.papers.append(Paper(id="PMID:1", found_by="user"))
    return pw


def record(pmid, pmc=True):
    ids = f'<ArticleId IdType="pmc">PMC{pmid}01</ArticleId>' if pmc else ""
    return (f"<PubmedArticleSet><PubmedArticle><MedlineCitation><Article><Journal><Title>J</Title></Journal>"
            f"<ArticleTitle>Paper {pmid}</ArticleTitle><Abstract><AbstractText>abstract {pmid}</AbstractText></Abstract>"
            f"</Article></MedlineCitation><PubmedData><ArticleIdList>{ids}</ArticleIdList></PubmedData>"
            f"</PubmedArticle></PubmedArticleSet>")


def jats(text):
    return f"<article><body><sec><title>Results</title><p>{text}</p></sec></body></article>"


def cand(pmid):
    return {"pmid": str(pmid), "title": f"Neoxanthin paper {pmid}", "abstractText": f"abstract {pmid}",
            "pubYear": "2012", "isOpenAccess": "Y"}


def world(pmids, text=FULL, no_text=(), extra=None):
    """Replies for a fetcher: Europe PMC finds ``pmids``, PubMed finds none; each has a record and a JATS body."""
    r = dict(extra or {})
    for p in pmids:
        r[f"PMC{p}01/fullTextXML"] = jats(text)
        r[f"('id', '{p}')"] = record(p, pmc=p not in no_text)
    r["rest/search"] = {"resultList": {"result": [cand(p) for p in pmids]}}
    r["esearch"] = {"esearchresult": {"idlist": []}}
    return r


def llm_for(organisms=None, gap_reply=None):
    """Relevance: every paper states steps; its organism comes from ``organisms`` (pmid -> species)."""
    organisms = organisms or {}

    def relevance(user):
        pmid = next((p for p in organisms if f"paper {p}" in user.lower()), None)
        return {"states_steps": True, "steps_seen": 2, "organism": organisms.get(pmid, "Arabidopsis thaliana"),
                "why": "names the step"}
    return FakeLLM({"relevance": relevance, "gap-": gap_reply if gap_reply is not None else {"steps": [STEP]}})


def embedder(down=False):
    def post(url, body):
        if down:
            raise urllib.error.URLError("refused")
        return {"data": [{"index": i, "embedding": [float("neoxanthin" in t), 1.0]} for i, t in enumerate(body["input"])]}
    return post


def go(tmp_path, pw, replies, llm, post=None, papers=None):
    papers = [] if papers is None else papers
    n = fill_gaps(pw, FakeFetcher(replies), llm, settings(tmp_path), tmp_path, papers, post=post or embedder())
    return n, papers


def notes(pw):
    return " || ".join(n.text for n in pw.notes)


def test_abscisic_acid_gap_is_filled_from_a_second_paper(tmp_path):
    pw = build()
    llm = llm_for()
    n, papers = go(tmp_path, pw, world([900]), llm)
    assert n == 1 and len(pw.reactions) == 7
    r = pw.reactions[-1]
    assert [pw.compound(p.ref).name for p in r.inputs + r.outputs] == ["all-trans-neoxanthin", "9-cis-neoxanthin"]
    assert r.status == "stated" and r.evidence[0].paper == "PMID:900" and r.evidence[0].quote.startswith("all-trans")
    assert "from another paper" in r.evidence[0].note
    paper = next(p for p in pw.papers if p.id == "PMID:900")
    assert paper.found_by == "gap_search" and paper.text_source == "europepmc_fulltext"
    assert [p[0] for p in papers] == ["PMID:900"] and QUOTE in papers[0][2]  # the checks will read it
    assert (tmp_path / "papers" / "pmid-900.txt").exists() and (tmp_path / "llm" / "gap_search_1.json").exists()
    # the query is logged, with both molecules, the enzyme and the organism
    assert 'TITLE_ABS:"9-cis-neoxanthin" AND (TITLE_ABS:"xanthoxin" OR TITLE_ABS:"NCED") AND "Arabidopsis thaliana"' \
        in notes(pw)
    # one ask: the second gap (all-trans-neoxanthin) was closed by the same step, so it was not searched
    assert [v for v, _ in llm.asked if v.startswith("gap-")] == ["gap-1"]
    assert "all-trans-neoxanthin is no longer a gap" in notes(pw)
    st = pw.run["gap_search"]
    assert st["added"] == 1 and st["asks"] == 1 and st["batches"] == 1 and st["papers"]["PMID:900"]["same_species"]
    assert pw.check() == []
    # the drawing marks the step
    names = [rx["name"] for rx in to_drawing_model(pw)["processes"]["reactions"]]
    assert sum("[from another paper: PMID:900]" in x for x in names) == 1


def test_off_route_gaps_are_not_searched(tmp_path):
    # start -> mid -> late + by-product; junction -> target. The route breaks where nothing makes the junction.
    steps = [step(["start acid"], ["mid acid"], "E1"), step(["mid acid"], ["late acid", "by-product"], "E2"),
             step(["late acid"], ["end acid"], "E3"), step(["junction acid"], ["target acid"], "E4")]
    pw = build(steps, name="target acid biosynthesis")
    from t2pw_slim.llm.second_look import gaps
    assert {pw.compound(c).name for c in sum(gaps(pw), [])} == {"junction acid", "end acid", "by-product"}
    # the by-product is a loose end next to an output that goes on, so it is no gap on the route
    assert [pw.compound(g.cid).name for g in route_gaps(pw)] == ["junction acid", "end acid"]
    llm = llm_for(gap_reply={"steps": []})
    f = FakeFetcher(world([900]))
    fill_gaps(pw, f, llm, settings(tmp_path), tmp_path, [], post=embedder())
    assert pw.run["gap_search"]["gaps"] == ["junction acid", "end acid"]


def test_complete_route_searches_nothing(tmp_path):
    pw = build([step(["start acid"], ["mid acid", "by-product"], "E1"), step(["mid acid"], ["target acid"], "E2")],
               name="target acid biosynthesis")
    f = FakeFetcher(world([900]))
    llm = llm_for()
    assert fill_gaps(pw, f, llm, settings(tmp_path), tmp_path, [], post=embedder()) == 0
    assert llm.asked == [] and not any("rest/search" in c for c in f.calls) and "no gap lies on the route" in notes(pw)


def test_a_quote_not_in_the_passage_is_refused(tmp_path):
    fake = dict(STEP, quote="all-trans-neoxanthin becomes 9-cis-neoxanthin through a spontaneous reaction in the dark")
    pw = build()
    n, papers = go(tmp_path, pw, world([900]), llm_for(gap_reply={"steps": [fake]}))
    assert n == 0 and len(pw.reactions) == 6 and papers == []
    assert "Gap search: a step was thrown away because its quote is not in the text" in notes(pw)
    assert not any(p.found_by == "gap_search" for p in pw.papers)  # a paper that gave nothing does not join the run


def test_cap_of_three_extra_papers(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "PAPERS_PER_GAP", 10)
    monkeypatch.setattr(G, "JUDGED_PER_SEARCH", 10)
    pw = build()
    f = FakeFetcher(world([910, 911, 912, 913, 914]))
    llm = llm_for(gap_reply={"steps": []})
    fill_gaps(pw, f, llm, settings(tmp_path), tmp_path, [], post=embedder())
    fetched = {c.split("fullTextXML")[0][-9:] for c in f.calls if "fullTextXML" in c}
    assert len(fetched) == G.MAX_EXTRA_PAPERS == 3, fetched
    assert "cap of 3 extra papers" in notes(pw)
    asked = next(u for v, u in llm.asked if v.startswith("gap-"))
    assert asked.startswith("Paper PMID:91")


def test_other_species_only_when_the_run_species_has_nothing(tmp_path):
    reps = world([920], extra={"Arabidopsis thaliana": {"resultList": {"result": []}}})
    reps = {"Arabidopsis thaliana": {"resultList": {"result": []}}, **{k: v for k, v in reps.items()}}
    pw = build()
    llm = llm_for(organisms={"920": "Zea mays"})
    n, _ = go(tmp_path, pw, reps, llm)
    assert n == 1 and pw.run["gap_search"]["batches"] == 2
    assert "(run species)" in notes(pw) and "(any species)" in notes(pw)
    r = pw.reactions[-1]
    assert "another species (Zea mays)" in r.evidence[0].note
    assert any(n_.about == r.id and "Zea mays, not Arabidopsis thaliana" in n_.text for n_ in pw.notes)
    assert pw.run["gap_search"]["papers"]["PMID:920"] == {"organism": "Zea mays", "same_species": False}
    names = [rx["name"] for rx in to_drawing_model(pw)["processes"]["reactions"]]
    assert sum("[from another paper: PMID:920, Zea mays]" in x for x in names) == 1


def test_same_species_paper_is_used_before_another_species(tmp_path):
    pw = build()
    llm = llm_for(organisms={"930": "Zea mays", "931": "Arabidopsis thaliana"})
    n, _ = go(tmp_path, pw, world([930, 931]), llm)
    assert n == 1 and pw.run["gap_search"]["batches"] == 1 and pw.reactions[-1].evidence[0].paper == "PMID:931"
    assert pw.run["gap_search"]["papers"] == {"PMID:931": {"organism": "Arabidopsis thaliana", "same_species": True}}
    assert not any(c for c in llm.asked if "Paper PMID:930" in c[1])  # the maize paper was never shown


def test_embedding_server_down_falls_back_to_names(tmp_path):
    pw = build()
    n, _ = go(tmp_path, pw, world([900]), llm_for(), post=embedder(down=True))
    assert n == 1 and "did not answer" in notes(pw) and "ranked by how many of the gap's names" in notes(pw)


def test_abstract_only_paper_is_refused(tmp_path):
    pw = build()
    llm = llm_for()
    n, papers = go(tmp_path, pw, world([940], no_text=(940,)), llm)
    assert n == 0 and papers == [] and "refused because only its abstract" in notes(pw)
    assert [v for v, _ in llm.asked if v.startswith("gap-")] == []


def test_wired_into_the_run(tmp_path, monkeypatch):
    """stage_extract calls the gap search after the second look; the new paper reaches the checks and the files."""
    from t2pw_slim.rag.embed import RagError

    def down(*a, **k):
        raise RagError("RAG is on but the embedding server did not answer")
    monkeypatch.setattr(G, "embed", down)
    text = " ".join(f"{s['quote']}." for s in ABA) + " Zeaxanthin is made first."
    extract = {"steps": [dict(s, certainty="stated") for s in ABA]}
    llm = FakeLLM({"extract": extract, "relevance": {"states_steps": True, "steps_seen": 2,
                   "organism": "Arabidopsis thaliana", "why": "x"},
                   "gap-": lambda user: {"steps": [STEP]} if "Paper PMID:900" in user else {"steps": []}})
    res = run(Request(texts=[text], pathway_name="Abscisic acid biosynthesis", organism="Arabidopsis thaliana"),
              settings(tmp_path), out_dir=tmp_path / "out", fetcher=FakeFetcher(world([900])), llm=llm)
    assert res.status == "ok", res.message
    d = json.loads((res.run_dir / "pathway.json").read_text())
    new = [r for r in d["reactions"] if r["evidence"][0]["paper"] == "PMID:900"]
    assert len(new) == 1 and any(p["id"] == "PMID:900" and p["found_by"] == "gap_search" for p in d["papers"])
    assert (res.run_dir / "papers" / "pmid-900.txt").exists()
    assert "from another paper: PMID:900" in (res.run_dir / "pathway.svg").read_text(encoding="utf-8")


def test_target_is_found_by_stereo_prefix_or_synonym():
    # the real runs name "L-serine" for "Serine biosynthesis" and "palmitic acid" for "Hexadecanoic acid"
    steps = [step(["start acid"], ["mid acid"], "E1"), step(["junction acid"], ["L-serine"], "E2")]
    assert route_gaps(build(steps, name="Serine biosynthesis"))  # "L-serine" is the target, so the route is broken
    steps = [step(["start acid"], ["mid acid"], "E1"), step(["junction acid"], ["palmitic acid"], "E2")]
    pw = build(steps, name="Hexadecanoic acid biosynthesis")
    assert route_gaps(pw) == [] and [pw.compound(g.cid).name for g in route_gaps(pw, ["palmitic acid"])] == [
        "junction acid", "mid acid"]


def test_a_quote_that_joins_a_possible_step_adopts_its_paper(tmp_path):
    # the given paper calls the step possible; the other paper states it. The step is not new, but it cites PMID:900
    steps = [dict(s, certainty="possible") if s["inputs"][0]["name"] == "all-trans-neoxanthin" else s for s in ABA]
    steps.insert(4, dict(STEP, certainty="possible", quote="neoxanthin may be isomerized to 9-cis-neoxanthin"))
    pw = build(steps)
    from t2pw_slim.llm.second_look import gaps
    assert [r for r in pw.reactions if r.status == "possible"]
    n, papers = go(tmp_path, pw, world([900]), llm_for())
    r = next(r for r in pw.reactions if r.status == "possible")
    assert n == 0 and len(pw.reactions) == 7 and r.status == "possible"
    assert any(e.paper == "PMID:900" for e in r.evidence)
    assert any(p.id == "PMID:900" and p.found_by == "gap_search" for p in pw.papers)
    assert [p[0] for p in papers] == ["PMID:900"] and (tmp_path / "papers" / "pmid-900.txt").exists()
    assert any(x.about == r.id and "PMID:900 also states this step" in x.text and "stays possible" in x.text for x in pw.notes)
    assert "gave no step" not in notes(pw) and "the paper was read again" not in notes(pw)
    assert any(e.paper == "PMID:900" and e.note == "from another paper" for e in r.evidence)


def test_a_failed_relevance_call_ends_only_that_gap_search(tmp_path):
    from t2pw_slim.llm.client import LLMError

    class Down(FakeLLM):
        def ask_json(self, system, user, version, **kw):
            if version.startswith("relevance"):
                raise LLMError("no answer")
            return super().ask_json(system, user, version, **kw)
    pw = build()
    n, _ = go(tmp_path, pw, world([900]), Down({}))
    assert n == 0 and "a relevance call failed" in notes(pw) and pw.run["gap_search"]["batches"] == 2  # each gap tried once, none went on to any species
