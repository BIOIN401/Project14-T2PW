"""Job 129: a solid paper step that one KEGG reaction confirms carries that record. The KEGG lookups are proved by the replays."""
from t2pw_slim.build.scope import dash_unconfirmed
from t2pw_slim.lookup.quote_confirm import _backwards, _contradicts, one_reaction
from t2pw_slim.lookup.quote_org import kegg_lines
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def entry(equation: str, ec: str) -> dict:
    return {"EQUATION": [equation], "ENZYME": [ec]}


def test_a_step_run_against_its_enzyme_class_is_not_that_reaction():
    hydrolysis = entry("C00550 + C00001 <=> C00195 + C00588", "3.1.4.12")
    assert _backwards(hydrolysis, {"C00550"})  # it would make water
    assert not _backwards(hydrolysis, {"C00195"})
    oxygenase = entry("2 C00062 + 4 C00007 <=> 2 C00533 + 2 C00327", "1.14.13.39")
    assert _backwards(oxygenase, {"C00062"})  # it would make oxygen
    assert not _backwards(oxygenase, {"C00327"})
    assert not _backwards(entry("C00267 + C00002 <=> C00668 + C00008", "2.7.1.1"), {"C00267"})


def pathway(*ids, **step) -> Pathway:
    pw = Pathway(name="x", organism="Homo sapiens")
    pw.compounds = [Compound(id=f"c{i}", name=f"compound {i}", kegg=k) for i, k in enumerate(ids)]
    kw = {"status": "stated", "evidence": [Evidence(kind="paper", paper="p", quote="q")], **step}
    pw.reactions = [Reaction(id="r1", inputs=[Participant(ref="c0")], outputs=[Participant(ref=c.id) for c in pw.compounds[1:]], **kw)]
    return pw


def test_every_main_compound_needs_its_own_kegg_id():  # decided before any lookup: no fetcher is given
    for ids in (("C11111", "C22222", None), ("C11111", "C22222", "C22222"), ("C11111", "C11111")):
        pw = pathway(*ids)
        assert one_reaction(pw, None, "hsa", pw.reactions[0]) == ("", "", False)


def test_only_a_solid_paper_step_without_a_record_is_looked_up():  # a lookup would fail on the missing fetcher
    paper = Evidence(kind="paper", paper="p", quote="q")
    for step in ({"status": "possible"}, {"scope": "neighbour"}, {"rhea": "RHEA:1"}, {"summary_of": ["r2"]},
                 {"evidence": [paper, Evidence(kind="db", db="Reactome", accession="R-1")]}, {"evidence": [Evidence(kind="common_sense")]}):
        pw = pathway("C11111", "C22222", **step)
        assert kegg_lines(pw, None, "hsa") == []


def test_a_stated_cofactor_pair_the_record_does_not_have():
    transaminase = entry("C00041 + C00026 <=> C00022 + C00025", "2.6.1.2")
    dehydrogenase = entry("C00041 + C00001 + C00003 <=> C00022 + C00014 + C00004 + C00080", "1.4.1.1")
    pw = pathway("C00022", "C00041", "C00004")
    pw.compounds[2].name = "NADH"  # the step writes it
    assert _contradicts(pw, pw.reactions[0], transaminase)
    assert not _contradicts(pw, pw.reactions[0], dehydrogenase)
    left_out = pathway("C00022", "C00041")
    assert not _contradicts(left_out, left_out.reactions[0], transaminase)


def test_a_step_that_could_not_be_checked_says_so():
    pw = pathway("C11111", "C22222")
    assert kegg_lines(pw, None, None) == [] and pw.run["kegg_unchecked"] == ["r1"]
    assert dash_unconfirmed(pw) == ["r1"]
    assert any(n.about == "r1" and n.text.startswith("KEGG could not be reached") for n in pw.notes)
