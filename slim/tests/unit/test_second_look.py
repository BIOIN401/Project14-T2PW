"""Fix 8: a second LLM look at the paper text for stated steps that close gaps, each kept only with a verbatim quote."""
from t2pw_slim.build.merge import merge
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.llm.second_look import gaps, second_look
from t2pw_slim.model import Pathway

from sample import FakeLLM


def step(ins, outs, enz, quote="q"):
    return {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
            "enzymes": [{"name": enz}], "place": "plastid", "quote": quote}


# octadecanoic (PMID 32425958): the first reading made no KAS rows (report section 4)
FIRST = [step(["acetyl-CoA"], ["malonyl-CoA"], "ACCase"), step(["malonyl-CoA"], ["malonyl-ACP"], "MCAT"),
         step(["18:0-ACP"], ["18:1-ACP"], "SAD"), step(["16:0-ACP"], ["16:0"], "FAT")]
TEXT = ("## Key Fatty Acid Synthetic Enzymes and Their Regulation\n## 3-Ketoacyl-ACP Synthases\n"
        "KASIII condenses acetyl-CoA with malonyl-ACP to form acetoacetyl-ACP. "
        "KASI condenses 14:0-ACP with malonyl-ACP to form 3-oxo-16:0-ACP in the last cycle. "
        "Finally KASII elongates stearoyl-ACP precursor 16:0-ACP with malonyl-ACP to 18:0-ACP. "
        "In seeds, oleosin coats the oil bodies.")
KAS = {"steps": [
    step(["acetyl-CoA", "malonyl-ACP"], ["acetoacetyl-ACP"], "KASIII", "KASIII condenses acetyl-CoA with malonyl-ACP to form acetoacetyl-ACP"),
    step(["14:0-ACP", "malonyl-ACP"], ["3-oxo-16:0-ACP"], "KASI", "KASI condenses 14:0-ACP with malonyl-ACP to form 3-oxo-16:0-ACP"),
    step(["16:0-ACP", "malonyl-ACP"], ["stearoyl-ACP"], "KASII", "KASII elongates stearoyl-ACP precursor 16:0-ACP with malonyl-ACP to 18:0-ACP"),
    step(["18:1-ACP"], ["18:2-ACP"], "FAD2", "FAD2 desaturates oleate to linoleate in the ER"),       # not in the text
    step(["oleosin precursor"], ["oleosin"], "X", "In seeds, oleosin coats the oil bodies"),           # closes no gap
    step(["18:1-ACP"], ["18:2-ACP"], "FAD2", "In seeds, oleosin coats the oil bodies"),               # quote is in the text, names nothing
    step(["pyruvate"], ["acetyl-CoA"], "PDH", "KASIII condenses acetyl-CoA with malonyl-ACP to form acetoacetyl-ACP"),  # the start is no gap
    step(["16:0-ACP"], ["18:0-ACP"], "KASII", "ACP to 18 0"),                                       # too short
], "synonyms": [["stearoyl-ACP", "18:0-ACP"]]}


def first():
    return merge(Pathway(name="Octadecanoic acid biosynthesis", organism="Arabidopsis thaliana"),
                 parse_extraction({"steps": FIRST}))


def test_gaps_lists_unmade_and_unused_main_compounds():
    pw = first()
    unmade, unused = gaps(pw)
    names = lambda ids: [pw.compound(i).name for i in ids]  # noqa: E731
    assert names(unmade) == ["18:0-ACP", "16:0-ACP"]  # acetyl-CoA starts the pathway: no gap
    assert names(unused) == ["malonyl-ACP", "18:1-ACP", "16:0"]
    pw.compounds[-1].name = "octadecanoic acid"  # the pathway's own product is no gap either
    assert gaps(pw)[1] == [c.id for c in pw.compounds if c.name in ("malonyl-ACP", "18:1-ACP")]


def test_octadecanoic_gets_kas_rows_from_the_kas_sentence(tmp_path):
    pw = first()
    llm = FakeLLM({"gap-": KAS})
    assert second_look(pw, [("PMID:32425958", "t", TEXT)], llm, 2000, tmp_path) == 3
    assert [v for v, _ in llm.asked] == ["gap-1"] and "3-Ketoacyl-ACP Synthases" in llm.asked[0][1]
    kas = {pw.protein(r.enzymes[0]).name for r in pw.reactions[4:]}
    assert kas == {"KASIII", "KASI", "KASII"} and len(pw.reactions) == 7
    assert all(r.status == "stated" and r.evidence[0].paper == "PMID:32425958" for r in pw.reactions[4:])
    assert any("nothing makes it" in n.text and n.about == pw.reactions[6].id for n in pw.notes)  # KASII makes 18:0-ACP
    assert sum("quote is not in the text" in n.text for n in pw.notes) == 2  # FAD2 made up, and the 4-word quote
    assert sum("closes no gap" in n.text for n in pw.notes) == 2  # oleosin, and PDH making the start compound
    assert sum("does not name its compounds" in n.text for n in pw.notes) == 1
    assert pw.compound(pw.reactions[6].inputs[0].ref).name == "16:0-ACP"  # joined to the existing compound
    assert pw.compound(pw.reactions[6].outputs[0].ref).name == "18:0-ACP"  # stearoyl-ACP joined by the reply's synonym
    assert [pw.compound(c).name for c in gaps(pw)[0]] == ["16:0-ACP", "14:0-ACP"]  # 18:0-ACP is made now
    assert (tmp_path / "second_look.json").exists() and pw.check() == []


def test_no_gaps_or_no_text_means_no_call():
    pw = merge(Pathway(name="x", organism="y"), parse_extraction({"steps": [step(["A"], ["B"], "E")]}))
    llm = FakeLLM({"gap-": KAS})
    assert second_look(pw, [("P", "t", "nothing relevant here at all")], llm, 2000) == 0
    assert llm.asked == [] and any("not asked" in n.text for n in pw.notes)


def test_unreadable_reply_adds_nothing():
    pw = first()
    assert second_look(pw, [("P", "t", TEXT)], FakeLLM({}), 2000) == 0
    assert len(pw.reactions) == 4


def test_a_repeat_of_a_possible_step_stays_possible():
    steps = FIRST + [dict(step(["16:0-ACP", "malonyl-ACP"], ["18:0-ACP"], "KASII"), certainty="possible")]
    pw = merge(Pathway(name="Octadecanoic acid biosynthesis", organism="Arabidopsis thaliana"),
               parse_extraction({"steps": steps}))
    second_look(pw, [("P", "t", TEXT)], FakeLLM({"gap-": {"steps": [KAS["steps"][2]], "synonyms": [["stearoyl-ACP", "18:0-ACP"]]}}), 2000)
    r = pw.reactions[4]
    assert r.status == "possible" and len(pw.reactions) == 5
    assert any(n.about == r.id and "stays possible" in n.text for n in pw.notes)
