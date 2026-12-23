"""Job 133: an EC the organism does not have gets no enzyme label beside one it has; the step keeps the EC."""
from t2pw_slim.build.merge import Merger
from t2pw_slim.build.summary import mark
from t2pw_slim.llm.schema import Enzyme, Part, Step
from t2pw_slim.lookup.kegg_look import keep_ecs, unlabelled
from t2pw_slim.lookup.kegg_split import _add
from t2pw_slim.model import Evidence, Pathway


def test_no_fetch_no_removal():
    pw = Pathway(name="x", organism="o", taxon="1")
    gene = {"1.1.1.1": ["g"]}
    assert unlabelled(pw, None, ["2.2.2.2"], gene) == set()  # no EC of the reaction has a gene
    assert unlabelled(pw, None, ["1.1.1.1", "3.3.3.-"], gene) == set()  # a partial EC cannot be asked
    assert unlabelled(Pathway(name="x", organism="o"), None, ["1.1.1.1", "2.2.2.2"], gene) == set()  # no taxon


def step(ins, outs, ecs, certainty="possible"):
    return Step(kind="reaction", inputs=[Part(x) for x in ins], outputs=[Part(x) for x in outs],
                enzymes=[Enzyme(f"EC {x}", None, x) for x in ecs], certainty=certainty, place=None, from_place=None, to_place=None,
                cargo=[], reversible=None, quote="")


def test_a_joined_step_gets_a_hidden_ec_only_from_a_record_it_took():
    m = Merger(Pathway(name="x", organism="o"), [])
    ev = lambda a: Evidence(kind="db", db="KEGG", accession=a)  # noqa: E731
    first = m.add_step(step(["ethanol", "NAD+"], ["acetaldehyde", "NADH"], ["1.1.1.1"]), ev("R1"))
    for cofactors, want in ((("NADP+", "NADPH"), ["1.1.1.1"]), (("NAD+", "NADH"), ["1.1.1.1", "3.3.3.3"])):
        record = step(["ethanol", cofactors[0]], ["acetaldehyde", cofactors[1]], ["1.1.1.1"])
        got = m.add_step(record, ev("R2"))
        keep_ecs(m, got, record, ev("R2"), ["1.1.1.1", "3.3.3.3"], {"3.3.3.3"}, False)
        assert got is first and got.ec == want
    keep_ecs(m, got, record, ev("R2"), ["3.3.3.3", "1.1.1.1"], {"3.3.3.3"}, True)
    assert got.ec == ["3.3.3.3", "1.1.1.1"]  # a new step: KEGG's order


def test_a_split_keeps_the_enzyme_a_paper_names_and_the_lump_stays_a_summary():
    pw = Pathway(name="x", organism="o")
    lump = Merger(pw, []).add_step(Step(kind="reaction", inputs=[Part("aa")], outputs=[Part("cc")],
                                        enzymes=[Enzyme("named ase", None, "2.2.2.2")], certainty="stated", place=None,
                                        from_place=None, to_place=None, cargo=[], reversible=None, quote=""))
    ids = dict(zip(("C00001x", "C00002x", "C00003x"), ("aa", "bb", "cc")))
    part = lambda a, b, ecs, genes: {"rid": "R" + a, "from": a, "to": b, "lf": [(a, None)], "rt": [(b, None)],  # noqa: E731
                                     "ecs": ecs, "genes": genes, "ko": [], "hide": {"2.2.2.2"} & set(ecs)}
    a, b, c = ids
    plan = {"broad": lump.id, "a": a, "c": c, "nodes": [a, b, c], "names": {k: [v] for k, v in ids.items()}, "share": True, "via": [],
            "steps": [part(a, b, ["1.1.1.1", "2.2.2.2"], {"1.1.1.1": ["g1"]}), part(b, c, ["4.4.4.4"], {"4.4.4.4": ["g2"]})]}
    _add(pw, [plan], "xyz", [])
    sub = pw.reactions[1]
    assert "named ase" in [pw.protein(e).name for e in sub.enzymes] and sub.ec == ["1.1.1.1", "2.2.2.2"]
    assert mark(pw) == [lump.id]
