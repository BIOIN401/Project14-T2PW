"""Job 148: a dashed step of a neighbouring KEGG map goes solid when it joins a step that belongs. Literal pathways and arrows."""
from t2pw_slim.build.scope import raise_joined
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

NOTE = "KEGG map map00999 (Other things), reaction R0000{}, EC 2.6.1.1; hsa genes for EC 2.6.1.1: 1"
NAMES = {"c1": "alanine", "c2": "b", "c3": "c", "c4": "d", "c5": "Protein histidine", "c6": "Protein phosphohistidine"}
OWN = [Evidence(kind="paper", paper="TEXT:1", quote="q")]


def step(i, ins, outs, status="possible", ev=None, n=1):
    return Reaction(id=i, inputs=[Participant(c) for c in ins.split()], outputs=[Participant(c) for c in outs.split()], status=status,
                    evidence=list(ev or [Evidence(kind="db", db="KEGG", accession=f"R0000{n}", note=NOTE.format(n))]))


def path(*reactions, **compounds):
    return Pathway(name="alanine metabolism", organism="Homo sapiens", reactions=list(reactions),
                   compounds=[Compound(id=i, name=n, **compounds.get(i, {"kegg": "C0000" + i[1:]})) for i, n in NAMES.items()])


BASE = step("r1", "c1", "c2", "stated", OWN)  # holds the subject


NO_WAY = {"R00001": []}  # KEGG draws the record and no arrow speaks against it


def raised(*reactions, arrow=None, **compounds):
    return raise_joined(path(*reactions, **compounds), arrow or NO_WAY, {})


def test_a_step_that_uses_or_makes_a_compound_of_a_belonging_step_goes_solid_in_one_round():
    pw = path(BASE, step("r2", "c2", "c3"), step("r3", "c3", "c4"), step("r4", "c4", "c2"))
    assert raise_joined(pw, NO_WAY, {}) == ["r2"]  # r3 joins only the raised r2; r4 makes what r1 makes, which joins neither way
    r2 = pw.reactions[1]
    assert (r2.status, r2.reversible) == ("filled", None) and "it uses b, which step r1 makes" in r2.why
    assert "it makes b, which step r1 uses" in raised_why(path(step("r1", "c2", "c1", "stated", OWN), step("r2", "c3", "c2")))


def raised_why(pw):
    raise_joined(pw, NO_WAY, {})
    return pw.reactions[1].why


def test_what_is_never_raised():
    paper_first = step("r2", "c2", "c3", ev=OWN + step("x", "c2", "c3").evidence)
    doubted = step("r2", "c2", "c3")
    doubted.evidence[0].note += "; so it is only possible"
    assert raised(BASE, paper_first) == raised(BASE, doubted) == []
    assert raise_joined(path(BASE, step("r2", "c2", "c3")), {}, {}) == []  # no arrow data for its record
    assert raised(BASE, step("r2", "c2 c3", "c4 c3")) == []  # c3 on both sides
    assert raised(BASE, step("r2", "c2 c5", "c3 c6")) == []  # half a reaction on a protein
    assert raised(BASE, step("r2", "c2", "c1")) == []  # the belonging step run the other way
    against = {"R00001": [("irreversible", {"C00003"}, {"C00002"})]}
    assert raised(BASE, step("r2", "c2", "c3"), arrow=against) == []
    assert raised(step("r1", "c3", "c4", "stated", OWN), step("r2", "c4", "c2")) == []  # nothing has the subject


def test_another_stereo_name_without_a_kegg_id_is_the_same_compound():
    key = "ABCDEFGHIJKLMN"
    ids = {"c3": {"kegg": "C00003", "inchikey": key + "-UHFFFAOYSA-N"}, "c4": {"inchikey": key + "-WHFBIAKZSA-N"}}
    assert raised(BASE, step("r2", "c2", "c4", "filled"), step("r3", "c2", "c3"), **ids) == []
    two = {"c3": {"kegg": "C00003", "inchikey": key + "-AAAAAAAASA-N"}, "c4": {"kegg": "C00004", "inchikey": key + "-BBBBBBBBSA-N"}}
    assert raised(BASE, step("r2", "c2", "c4", "filled"), step("r3", "c2", "c3"), **two) == ["r3"]  # two epimers, two compounds
