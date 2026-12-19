"""KEGG frame for a blocked paper (ERRORS.md A7). Offline: the KEGG answers below are short real excerpts from
rest.kegg.jp (histidine biosynthesis, module M00026, read 2026-12-17), trimmed to two of its ten reactions."""
import json

import pytest
from sample import FakeFetcher, FakeLLM, settings
from test_gap_papers import llm_for, world
from test_run import EXTRACT

from t2pw_slim.inputs import pubmed
from t2pw_slim.llm.kegg_papers import add_open_evidence
from t2pw_slim.lookup import kegg as K
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.model import Pathway
from t2pw_slim.run import Request, run

FIND_MODULE = """M00026\tHistidine biosynthesis, PRPP => histidine
M00045\tHistidine degradation, histidine => N-formiminoglutamate => glutamate
M00949\tStaphylopine biosynthesis, L-histidine => staphylopine
"""
MODULE = """ENTRY       M00026            Pathway   Module
NAME        Histidine biosynthesis, PRPP => histidine
DEFINITION  (K00765-K02502) ((K01523 K01496),K11755,K14152)
ORTHOLOGY   K00765,K02502  ATP phosphoribosyltransferase [EC:2.4.2.17] [RN:R01071]
            K01523,K11755,K14152  phosphoribosyl-ATP pyrophosphohydrolase [EC:3.6.1.31] [RN:R04035]
COMPLETE    pdam  Pocillopora damicornis (lace coral)
            ath  Arabidopsis thaliana (thale cress)
REACTION    R01071  C00119 -> C02739
            R04035  C02739 -> C02741
COMPOUND    C00119  5-Phospho-alpha-D-ribose 1-diphosphate
///
"""
REACTIONS = """ENTRY       R01071                      Reaction
NAME        1-(5-phospho-D-ribosyl)-ATP:diphosphate phospho-alpha-D-ribosyl-transferase
EQUATION    C02739 + C00013 <=> C00002 + C00119
ENZYME      2.4.2.17
MODULE      M00026  Histidine biosynthesis, PRPP => histidine
///
ENTRY       R04035                      Reaction
NAME        phosphoribosyl-ATP pyrophosphohydrolase
EQUATION    C02739 + C00001 <=> C02741 + C00013
ENZYME      3.6.1.31
MODULE      M00026  Histidine biosynthesis, PRPP => histidine
///
"""
COMPOUNDS = """ENTRY       C00001                      Compound
NAME        H2O;
            Water
///
ENTRY       C00002                      Compound
NAME        ATP;
            Adenosine 5'-triphosphate
///
ENTRY       C00013                      Compound
NAME        Diphosphate;
            Diphosphoric acid;
            Pyrophosphate
///
ENTRY       C00119                      Compound
NAME        5-Phospho-alpha-D-ribose 1-diphosphate;
            5-Phosphoribosyl diphosphate;
            5-Phosphoribosyl 1-pyrophosphate;
            PRPP
///
ENTRY       C02739                      Compound
NAME        1-(5-Phospho-D-ribosyl)-ATP;
            Phosphoribosyl-ATP;
            N1-(5-Phospho-D-ribosyl)-ATP
///
ENTRY       C02741                      Compound
NAME        Phosphoribosyl-AMP;
            N1-(5-Phospho-D-ribosyl)-AMP
///
"""
GENOMES = "T00041\tath; Arabidopsis thaliana (thale cress)\n"
GENES = "ec:2.4.2.17\tath:AT1G09795\nec:2.4.2.17\tath:AT1G58080\nec:3.6.1.31\tath:AT1G31860\n"
KEGG = {"find/module/histidine": FIND_MODULE, "get/M00026": MODULE, "get/rn:": REACTIONS, "get/cpd:": COMPOUNDS,
        "find/genome/Arabidopsis+thaliana": GENOMES, "link/ath/ec:": GENES}
PMID = "22303266"


def blocked(monkeypatch):
    monkeypatch.setattr(pubmed, "fetch", lambda f, s, pmid: pubmed.Fetched(
        pmid=pmid, title="Histidine biosynthesis", abstract="short abstract", year=2012, text="short abstract",
        text_source="abstract_only", fetch_reason="publisher_blocks"))


def go(tmp_path, replies, extract):
    res = run(Request(pmids=[PMID], pathway_name="Histidine biosynthesis", organism="Arabidopsis thaliana"),
              settings(tmp_path), out_dir=tmp_path / "out", fetcher=FakeFetcher(replies),
              llm=FakeLLM({"extract": extract}))
    return res, res.pathway


def names(pw, parts):
    return [pw.compound(p.ref).name for p in parts]


def test_pick_and_organism_code():
    rows = [ln.split("\t") for ln in FIND_MODULE.splitlines()]
    assert K.pick_module(rows, "Histidine biosynthesis") == ("M00026", "Histidine biosynthesis, PRPP => histidine")
    assert K.pick_module(rows, "Histidine degradation")[0] == "M00045"
    assert K.pick_module(rows, "Glycine biosynthesis") is None
    assert K.organism_code(FakeFetcher({"find/genome": GENOMES}), "Arabidopsis thaliana") == "ath"
    assert K.organism_code(FakeFetcher({"find/genome": "T00007\teco; Escherichia coli K-12 MG1655\n"}),
                           "Escherichia coli") == "eco"


def test_histidine_blocked_with_no_abstract_steps_builds_the_module(tmp_path, monkeypatch):
    blocked(monkeypatch)
    res, pw = go(tmp_path, KEGG, {"steps": []})
    assert res.status == "abstract_only", res.message  # the status stays: it still needs the PDF
    assert [r.status for r in pw.reactions] == ["filled", "filled"]
    r1, r2 = pw.reactions
    # in route order, and turned the way the module goes (KEGG writes R01071 the other way round)
    assert names(pw, r1.inputs) == ["5-Phospho-alpha-D-ribose 1-diphosphate", "ATP"]
    assert names(pw, r1.outputs) == ["1-(5-Phospho-D-ribosyl)-ATP", "Diphosphate"]
    assert names(pw, r2.inputs) == ["1-(5-Phospho-D-ribosyl)-ATP", "H2O"] and r2.inputs[0].ref == r1.outputs[0].ref
    ev = r1.evidence[0]
    assert (ev.kind, ev.db, ev.accession) == ("db", "KEGG", "R01071") and "M00026" in ev.note
    assert "ath genes for EC 2.4.2.17: AT1G09795, AT1G58080" in ev.note
    assert [pw.protein(e).name for e in r1.enzymes] == ["ATP phosphoribosyltransferase"] and r1.ec == ["2.4.2.17"]
    assert pw.protein(r2.enzymes[0]).gene == "AT1G31860"  # one gene for the EC: kept; two genes (r1) are not
    assert pw.protein(r1.enzymes[0]).gene is None
    assert pw.compound(r1.inputs[0].ref).kegg == "C00119" and pw.compound(r1.outputs[1].ref).side
    assert any("came from KEGG module M00026" in n.text for n in pw.notes)
    assert pw.run["kegg"]["added"] == 2
    assert "<reaction " in (res.run_dir / "pathway.sbml").read_text(encoding="utf-8")  # filled steps are in the SBML
    saved = json.loads((res.run_dir / "pathway.json").read_text())
    assert [x["status"] for x in saved["reactions"]] == ["filled", "filled"]
    # the paper-support check does not flag a KEGG step as if a paper sentence was lost
    assert {c.verdict for c in pw.checks if c.name == "paper_supports_reaction"} == {"unknown"}
    from t2pw_slim.out.drawing import to_drawing_model
    rx = to_drawing_model(pw)["processes"]["reactions"]
    assert rx[0]["db_step"]["source"] == "KEGG" and "completion" not in rx[0]


def test_abstract_step_is_kept_and_not_duplicated(tmp_path, monkeypatch):
    blocked(monkeypatch)
    abstract = {"steps": [{"kind": "reaction", "inputs": [{"name": "PRPP"}], "outputs": [{"name": "Phosphoribosyl-ATP"}],
                           "enzymes": [{"name": "HISN1"}], "place": "chloroplast", "certainty": "stated",
                           "quote": "HISN1 converts PRPP to phosphoribosyl-ATP in the chloroplast of leaves"}]}
    res, pw = go(tmp_path, KEGG, abstract)
    assert len(pw.reactions) == 2 and res.status == "abstract_only"
    first = pw.reactions[0]
    assert first.status == "stated" and pw.place(first.place).name == "Plastid"  # the paper's place stays
    assert [pw.protein(e).name for e in first.enzymes] == ["HISN1"]  # and its enzyme: KEGG does not add a second one
    assert [(e.kind, e.db) for e in first.evidence] == [("paper", None), ("db", "KEGG")]
    assert names(pw, first.inputs)[0] == "PRPP" and pw.reactions[1].status == "filled"
    assert pw.run["kegg"] == {**pw.run["kegg"], "added": 1, "joined": 1}


def test_kegg_down_is_a_note_and_the_old_stop_stays(tmp_path, monkeypatch):
    blocked(monkeypatch)
    down = {"rest.kegg.jp": FetchError("HTTP 500")}
    res, pw = go(tmp_path, down, EXTRACT)  # the abstract gave steps: the run goes on without KEGG
    assert res.status == "abstract_only" and len(pw.reactions) == 2
    assert any("KEGG could not be reached" in n.text and n.level == "warn" for n in pw.notes)
    res, pw = go(tmp_path, down, {"steps": []})  # nothing from the abstract and nothing from KEGG: the old Stop
    assert res.status == "failed" and res.message.startswith("The model returned no steps")
    res, pw = go(tmp_path, {}, {"steps": []})  # KEGG answers but knows nothing
    assert res.status == "failed" and any("no module or map" in n.text for n in pw.notes)


def test_full_text_papers_take_the_database_backbone_too(tmp_path):  # job 29: the old Stop is rescued by KEGG
    res = run(Request(texts=["Some text."], pathway_name="Histidine biosynthesis", organism="Arabidopsis thaliana"),
              settings(tmp_path, SLIM_AGENT_CALLS=0), out_dir=tmp_path / "out", fetcher=FakeFetcher(KEGG),
              llm=FakeLLM({"extract": {"steps": []}}))
    assert res.status == "ok" and len(res.pathway.reactions) == 2 and res.pathway.run["kegg"]["kind"] == "module"
    assert res.pathway.run["backbone"]["KEGG"]["steps"] == 2
    assert any("Every step below comes from KEGG" in n.text for n in res.pathway.notes)


def test_no_module_falls_back_to_the_map_and_a_map_named_for_a_class_is_the_pathway(tmp_path, monkeypatch):
    blocked(monkeypatch)
    maps = {**KEGG, "find/module/histidine": "", "find/pathway/histidine": "map00340\tHistidine metabolism\n",
            "link/rn/map00340": "path:map00340\trn:R01071\npath:map00340\trn:R04035\n"}
    res, pw = go(tmp_path, maps, {"steps": []})
    # job 29: no compound of these two reactions is histidine, so the map (named for it) is the pathway: both steps are filled
    assert res.status == "abstract_only" and [r.status for r in pw.reactions] == ["filled", "filled"]
    assert pw.reactions[0].evidence[0].db == "KEGG" and "map map00340" in pw.reactions[0].evidence[0].note
    assert pw.run["kegg"]["kind"] == "map" and pw.run["kegg"]["on_route"] == ["R01071", "R04035"]
    assert "<reaction " in (res.run_dir / "pathway.sbml").read_text(encoding="utf-8")


SENT = ("In the chloroplast of leaves, ATP phosphoribosyltransferase converts 5-phospho-alpha-D-ribose 1-diphosphate "
        "to 1-(5-phospho-D-ribosyl)-ATP and diphosphate. Filler sentence about light and the growth of leaves.")


def test_open_paper_sentence_becomes_evidence(tmp_path):
    pw = Pathway(name="Histidine biosynthesis", organism="Arabidopsis thaliana")
    f = FakeFetcher(world([900], text=SENT, extra=KEGG))
    K.frame(pw, f)
    papers: list = []
    n = add_open_evidence(pw, f, llm_for(), settings(tmp_path), tmp_path, papers)
    assert n == 1
    r1, r2 = pw.reactions
    ev = [e for e in r1.evidence if e.kind == "paper"]
    assert len(ev) == 1 and ev[0].paper == "PMID:900" and ev[0].quote.startswith("In the chloroplast of leaves, ATP")
    assert [e.kind for e in r2.evidence] == ["db"]  # no sentence names its compounds: it stays KEGG-only
    assert next(p for p in pw.papers if p.id == "PMID:900").found_by == "kegg_frame"
    assert [p[0] for p in papers] == ["PMID:900"] and (tmp_path / "papers" / "pmid-900.txt").exists()
    assert pw.run["kegg"]["open_papers"]["steps_with_sentence"] == 1
    assert any("KEGG frame, open papers: searched Europe PMC" in n.text for n in pw.notes)


def test_open_paper_only_abstract_is_refused(tmp_path):
    pw = Pathway(name="Histidine biosynthesis", organism="Arabidopsis thaliana")
    f = FakeFetcher(world([900], text=SENT, no_text=[900], extra=KEGG))
    K.frame(pw, f)
    assert add_open_evidence(pw, f, llm_for(), settings(tmp_path), tmp_path, []) == 0
    assert all(e.kind == "db" for r in pw.reactions for e in r.evidence)


@pytest.mark.parametrize("bad", ["", "ENTRY x\n"])
def test_unreadable_module_is_a_note(bad):
    pw = Pathway(name="Histidine biosynthesis", organism="")
    assert K.frame(pw, FakeFetcher({**KEGG, "get/M00026": bad})) == {}
    assert not pw.reactions and any("no module or map" in n.text for n in pw.notes)


def test_alternative_reactions_keep_only_the_shared_molecules():
    # M00023 lists "R00985,R00986" for chorismate -> anthranilate: the ammonia form and the glutamine form
    module = ("ENTRY       M00023            Pathway   Module\nNAME        Tryptophan biosynthesis, chorismate => tryptophan\n"
              "ORTHOLOGY   K01657  anthranilate synthase [EC:4.1.3.27] [RN:R00985 R00986]\n"
              "REACTION    R00985,R00986  C00251 -> C00108\n///\n")
    rns = ("ENTRY       R00985                      Reaction\nEQUATION    C00251 + C00014 <=> C00108 + C00022 + C00001\n"
           "ENZYME      4.1.3.27\n///\nENTRY       R00986                      Reaction\n"
           "EQUATION    C00251 + C00064 <=> C00108 + C00022 + C00025\nENZYME      4.1.3.27\n///\n")
    cpds = "".join(f"ENTRY       {c}                      Compound\nNAME        {n};\n///\n" for c, n in (
        ("C00251", "Chorismate"), ("C00108", "Anthranilate"), ("C00022", "Pyruvate"), ("C00014", "Ammonia"),
        ("C00064", "L-Glutamine"), ("C00025", "L-Glutamate"), ("C00001", "H2O")))
    pw = Pathway(name="Tryptophan biosynthesis", organism="")
    f = FakeFetcher({"find/module/tryptophan": "M00023\tTryptophan biosynthesis, chorismate => tryptophan\n",
                     "get/M00023": module, "get/rn:": rns, "get/cpd:": cpds})
    assert K.frame(pw, f)["added"] == 1
    [r] = pw.reactions
    assert names(pw, r.inputs) == ["Chorismate"] and names(pw, r.outputs) == ["Anthranilate", "Pyruvate"]
    assert "R00986" in r.evidence[0].note and r.ec == ["4.1.3.27"]
    assert any("R00985, R00986 are alternatives" in n.text for n in pw.notes)
