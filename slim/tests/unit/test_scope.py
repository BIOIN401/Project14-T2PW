"""Fix 6: steps are labelled core or neighbour, both are kept, neighbour steps are drawn faded and marked in the SBML."""
from t2pw_slim.build.merge import merge
from t2pw_slim.llm.schema import parse_extraction
from t2pw_slim.model import Pathway
from t2pw_slim.out.drawing import to_drawing_model
from t2pw_slim.out.report import summary


def step(ins, outs, scope=None, enz="E"):
    s = {"kind": "reaction", "inputs": [{"name": n} for n in ins], "outputs": [{"name": n} for n in outs],
         "enzymes": [{"name": enz}], "place": "cytosol", "quote": "q"}
    if scope:
        s["scope"] = scope
    return s


# serine (PMID 28615699): the phosphorylated pathway has 3 steps; the run also listed 8 steps of other pathways
CORE = [step(["3-phosphoglycerate"], ["3-phosphohydroxypyruvate"], "core", "PGDH"),
        step(["3-phosphohydroxypyruvate"], ["3-phosphoserine"], "core", "PSAT"),
        step(["3-phosphoserine"], ["serine"], "core", "PSP")]
NEIGHBOURS = [step([f"n{i}"], [f"n{i + 1}"], "neighbor" if i % 2 else "neighbour", f"N{i}") for i in range(8)]


def serine():
    return merge(Pathway(name="Serine biosynthesis", organism="Arabidopsis thaliana"),
                 parse_extraction({"steps": CORE + NEIGHBOURS}))


def test_serine_three_core_eight_neighbour_all_kept():
    pw = serine()
    assert len(pw.reactions) == 11 and pw.check() == []
    assert sum(r.scope == "core" for r in pw.reactions) == 3
    assert sum(r.scope == "neighbour" for r in pw.reactions) == 8
    assert summary(pw, "ok", "done", "", {})["counts"]["neighbour_steps"] == 8


def test_missing_or_odd_scope_means_core():
    ex = parse_extraction({"steps": [step(["A"], ["B"]), step(["B"], ["C"], "maybe")]})
    assert [s.scope for s in ex.steps] == ["core", "core"]


def test_one_core_copy_makes_the_joined_step_core():
    pw = merge(Pathway(name="t", organism="x"),
               parse_extraction({"steps": [step(["A"], ["B"], "neighbour"), step(["A"], ["B"], "core")]}))
    assert len(pw.reactions) == 1 and pw.reactions[0].scope == "core"


def test_scope_survives_pathway_json():
    pw = serine()
    back = Pathway.from_dict(pw.to_dict())
    assert [r.scope for r in back.reactions] == [r.scope for r in pw.reactions]


def _edges(svg):
    import re
    out = {}
    for cls, proc in re.findall(r'<path class="(e [^"]*)" data-p="([RT]\d+)"', svg):
        out.setdefault(proc, set()).add("nb" in cls.split())
    return out


def test_neighbour_steps_drawn_faded_core_steps_not():
    from t2pw_slim.vendor import diagram
    pw = serine()
    dm = to_drawing_model(pw)
    assert [bool(r.get("neighbour")) for r in dm["processes"]["reactions"]] == [False] * 3 + [True] * 8
    svg = diagram.render_svg(dm)
    edges = _edges(svg)
    assert all(edges[f"R{i}"] == {False} for i in (1, 2, 3))  # every line of a core step plain
    assert all(edges[f"R{i}"] == {True} for i in range(4, 12))  # every line of a neighbour step faded, enzyme too
    assert svg.count('<g class="nbwrap">') >= 8 + 8  # neighbour-only enzymes and compounds faded
    assert "neighbour step" in svg  # legend line


def test_drawn_duplicate_is_faded_only_when_every_copy_is_neighbour():
    from t2pw_slim.vendor import diagram
    pw = serine()
    a = pw.reactions[3]
    for scope in ("core", "neighbour"):
        twin = Pathway.from_dict(pw.to_dict())
        dm = to_drawing_model(twin)
        copy = dict(dm["processes"]["reactions"][3], key="rxn_r99")
        copy["enzymes"] = [{"entity_type": "protein", "entity_key": "p1"}]  # a second enzyme on the drawn copy
        copy.pop("neighbour", None)
        if scope == "neighbour":
            copy["neighbour"] = True
        dm["processes"]["reactions"].append(copy)
        edges = _edges(diagram.render_svg(dm))
        assert edges[f"R{a.id[1:]}"] == ({False} if scope == "core" else {True})


def test_neighbour_transport_faded_and_kept():
    from t2pw_slim.vendor import diagram
    tr = {"kind": "transport", "inputs": [], "outputs": [], "cargo": ["serine"], "from_place": "chloroplast",
          "to_place": "cytosol", "enzymes": [{"name": "SerT"}], "quote": "q", "scope": "neighbour"}
    pw = merge(Pathway(name="Serine biosynthesis", organism="Arabidopsis thaliana"),
               parse_extraction({"steps": CORE + [tr]}))
    assert len(pw.transports) == 1 and pw.transports[0].scope == "neighbour"
    dm = to_drawing_model(pw)
    assert dm["processes"]["transports"][0].get("neighbour") is True
    edges = _edges(diagram.render_svg(dm))
    assert edges["T1"] == {True} and edges["R1"] == {False}
