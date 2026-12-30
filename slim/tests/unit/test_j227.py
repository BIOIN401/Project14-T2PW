"""Jobs 227, 252: overview.svg is the confirmed steps as plain chains: its order, where it wraps, and what is named at each step."""
import re
import xml.etree.ElementTree as ET

from t2pw_slim.model import Compound, Participant, Pathway, Protein, Reaction, Transport
from t2pw_slim.out.describe_terms import _Text
from t2pw_slim.out.overview import amounts, chains, ends, further, route_steps, sides, svg

NS = "{http://www.w3.org/2000/svg}"


def _r(i, ins, outs, **kw):
    return Reaction(id=i, inputs=[Participant(c) for c in ins.split()], outputs=[Participant(c) for c in outs.split()], **kw)


def _pw(steps, routes, shape="line", names=None):
    ids = dict.fromkeys(p.ref for r in steps for p in r.inputs + r.outputs)
    comps = [Compound(c, (names or {}).get(c, f"mol {c}"), formula="C") for c in ids]
    return Pathway(name="p", organism="o", compounds=comps, reactions=steps, run={"main_route": {"routes": routes, "shape": shape}})


def _chain(n, **kw):
    return [_r(f"r{i}", f"m{i} atp", f"m{i + 1} adp", **kw) for i in range(n)]


def _texts(pw, routes):
    root = ET.fromstring(svg(pw, routes, "cap"))
    return root, [t.text for t in root.iter(NS + "text")]


def test_overview_needs_2_confirmed_steps_and_takes_the_first_route():
    assert route_steps(_pw(_chain(1), [["r0"]])) is None
    assert route_steps(_pw(_chain(2, status="possible"), [["r0", "r1"]])) is None
    routes, cap = route_steps(_pw(_chain(4), [["r2", "gone", "r3"], ["r0"]]))
    assert routes == [["r2", "r3"]]
    assert cap.startswith("All 4 confirmed steps: 2 on the main route, 2 off it.")


def test_chain_is_in_route_order_and_joins_by_what_the_next_step_takes():
    pw = _pw([_r("r1", "atp a", "adp b"), _r("r2", "b atp", "adp c")], [["r1", "r2"]], names={"atp": "ATP", "adp": "ADP"})
    [[(steps, mols, closed)]] = chains(pw, [["r1", "r2"]])
    assert ([r.id for r in steps], mols, closed) == (["r1", "r2"], ["a", "b", "c"], False)
    assert sides(steps[0], "a", "b") == [("+", "atp", None), ("-", "adp", None)]


def test_a_reversible_step_is_read_the_way_the_route_runs():
    pw = _pw([_r("r1", "a", "b"), _r("r2", "c", "b", reversible=True)], [["r1", "r2"]])
    [[(steps, mols, _)]] = chains(pw, [["r1", "r2"]])
    assert mols == ["a", "b", "c"]
    assert [p.ref for p in steps[1].inputs] == ["b"]


def test_a_break_starts_a_new_chain_and_says_so():
    pw = _pw([_r("r1", "a", "b"), _r("r2", "x", "y")], [["r1", "r2"]])
    assert [m for _, m, _ in chains(pw, [["r1", "r2"]])[0]] == [["a", "b"], ["x", "y"]]
    assert "No molecule joins R1 to R2: a new start." in _texts(pw, [["r1", "r2"]])[1]


def test_nine_steps_wrap_into_rows_that_repeat_the_last_molecule():
    pw = _pw(_chain(9), [[f"r{i}" for i in range(9)]])
    root, texts = _texts(pw, [[f"r{i}" for i in range(9)]])
    boxes = [g.get("data-mol") for g in root.findall(NS + "g") if g.get("class") == "mol"]
    assert boxes == ["m0", "m1", "m2", "m3", "m3", "m4", "m5", "m6", "m6", "m7", "m8", "m9"]
    assert texts.count("carried on from above") == 2 and texts.count("continues below") == 2
    assert [g.get("data-k") for g in root.findall(NS + "g") if g.get("class") == "step"] == [f"rxn_r{i}" for i in range(9)]


def test_every_other_input_and_output_is_named_and_long_names_are_whole_and_escaped():
    long = "1-(5'-Phosphoribosyl)-5-amino-4-(N-succinocarboxamide)-imidazole <b> & more"
    steps = [Reaction(id="r1", inputs=[Participant("a"), Participant("atp", 2), Participant("w")],
                      outputs=[Participant("b"), Participant("c")], status="possible"), _r("r2", "b", "d", reversible=True)]
    pw = _pw(steps, [["r1", "r2"]], names={"c": long})
    root, texts = _texts(pw, [["r1", "r2"]])
    step = next(g for g in root.iter(NS + "g") if g.get("data-k") == "rxn_r1")
    said = {g.get("data-ref"): "".join(t.text for t in g.findall(NS + "text")) for g in step.findall(NS + "g")}
    assert said["atp"] == "+ 2 mol atp" and said["w"] == "+ mol w"
    assert re.sub(r"\s", "", said["c"]) == re.sub(r"\s", "", "- " + long)
    assert "dash" in step.find(NS + "path").get("class") and "not confirmed" in texts
    both = next(g for g in root.iter(NS + "g") if g.get("data-k") == "rxn_r2")
    assert len(both.findall(NS + "path")) == 3  # the line and a head at each end
    assert any("two heads" in s for s in texts)


def test_every_confirmed_step_is_drawn_once_and_a_further_chain_says_where_it_meets():
    pw = _pw([_r("r1", "a", "b"), _r("r2", "b", "c"), _r("r3", "c", "d"), _r("r4", "b", "e"), _r("r5", "x", "y"),
              _r("r6", "y", "z"), _r("r7", "q", "s"), _r("r8", "s", "w", status="possible")], [["r1", "r2", "r3"], ["r4"]])
    pw.transports = [Transport("t1", ["d"], "cy", "mi")]
    assert further(pw, ["r1", "r2", "r3"]) == [["r5", "r6"], ["r4"], ["r7"]]
    root, texts = _texts(pw, [["r1", "r2", "r3"], ["r4"]])
    assert sorted(g.get("data-k") for g in root.findall(NS + "g") if g.get("class") == "step") == [
        f"rxn_{i}" for i in ("r1", "r2", "r3", "r4", "r5", "r6", "r7", "t1")]
    assert "Other confirmed steps: mol x to mol z (R5 and R6)" in texts
    assert "from mol b, made in R1" in texts and "from mol d, made in R3" in texts
    assert "moves from cy to mi" in texts
    assert not any("Route 1" in s for s in texts)


def test_an_end_box_holds_the_molecule_with_carbon():
    pw = _pw([_r("r1", "h2o2 a", "po4 b"), _r("r2", "b", "o2 c"), ], [["r1", "r2"]])
    formulas = {"h2o2": "H2O2", "a": "C3H4O3", "po4": "H3PO4", "b": "C2H4O", "o2": "O2"}
    for c in pw.compounds:
        c.formula = formulas.get(c.id)
    [[(_, mols, _)]] = chains(pw, [["r1", "r2"]])
    assert mols == ["a", "b", "o2"]  # c has no formula, so no carbon is known on that side: left as it is
    t = _Text(pw)
    assert ends(t, [Participant("o2")]) == ["o2"]
    assert ends(t, [Participant("po4"), Participant("a")]) == ["a"]


def test_a_cycle_ends_on_the_molecule_it_returns_to():
    pw = _pw([_r("r1", "a x", "b"), _r("r2", "b", "c"), _r("r3", "c", "a")], [["r1", "r2", "r3"]], shape="cycle")
    [[(_, mols, closed)]] = chains(pw, [["r1", "r2", "r3"]])
    assert (mols, closed) == (["a", "b", "c", "a"], True)
    assert "back to the first box (cycle): mol a" in _texts(pw, [["r1", "r2", "r3"]])[1]


def test_the_one_enzyme_shown_is_a_name_before_a_number():
    pw = _pw([_r("r1", "a", "b", enzymes=["p1", "p2", "p3"]), _r("r2", "b", "c")], [["r1", "r2"]])
    pw.proteins = [Protein("p1", "EC 2.3.1.-"), Protein("p2", "EC 4.2.1.59"), Protein("p3", "dehydratase")]
    texts = _texts(pw, [["r1", "r2"]])[1]
    assert "dehydratase" in texts and "+2 more" in texts and "EC 2.3.1.-" not in texts


def test_the_amount_of_a_boxed_molecule_is_said_on_either_side():
    step = Reaction(id="r1", inputs=[Participant("a", 4), Participant("w", 1)], outputs=[Participant("b", 2), Participant("a")])
    assert amounts(step, "a", "b") == [("uses", "a", 4), ("makes", "b", 2)]
    assert amounts(step, "w", "a") == []
    pw = _pw([step, _r("r2", "b", "c")], [["r1", "r2"]])
    pw.run["needs_pdf"] = {"1": {}}
    texts = _texts(pw, [["r1", "r2"]])[1]
    assert "(amount: uses 4 mol a)" in texts and "(amount: makes 2 mol b)" in texts
    assert "p [confirmed steps] [ABSTRACT ONLY, needs PDF: PMID 1]" in texts
    assert not any("two heads" in s for s in texts)


def test_the_title_molecule_is_marked_at_its_box_or_said_to_be_missing():
    pw = _pw(_chain(2), [["r0", "r1"]], names={"m2": "serine"})
    pw.name = "Serine biosynthesis"
    root, texts = _texts(pw, [["r0", "r1"]])
    box = next(g for g in root.findall(NS + "g") if g.get("data-mol") == "m2")
    assert "named in the title" in [t.text for t in box.findall(NS + "text")]
    pw.name = "Glycine biosynthesis"
    pw.compounds.append(Compound("g", "glycine", formula="C"))
    assert "No confirmed step here makes or uses glycine, named in the title." in _texts(pw, [["r0", "r1"]])[1]
    pw = _pw([_r("r1", "a", "b"), _r("r2", "b w", "c"), _r("r3", "c", "d")], [["r1", "r2", "r3"]], names={"w": "serine"})
    pw.name = "Serine biosynthesis"
    said = _texts(pw, [["r1", "r2", "r3"]])[1]
    assert "serine, named in the title, has no box of its own: it goes in at R2." in said
    assert "No confirmed step here makes serine, named in the title." in said


def test_a_piece_that_joins_nothing_says_so_and_a_shared_molecule_is_found_by_the_reader():
    pw = _pw([_r("r1", "a", "b"), _r("r2", "b", "c"), _r("r3", "x b", "y"), _r("r4", "y", "z"), _r("r5", "q", "s")], [["r1", "r2"]])
    texts = _texts(pw, [["r1", "r2"]])[1]
    assert "mol b goes in at R3, made in R1" in texts
    assert "Shares no main molecule with the steps drawn above." in texts


def test_an_end_box_holds_no_carrier_beside_a_main_molecule():
    pw = _pw([_r("r1", "a", "atp coa")], [], names={"atp": "ATP", "coa": "Coenzyme Q"})
    t = _Text(pw)
    assert ends(t, pw.reactions[0].outputs) == ["coa"]
    assert ends(t, [Participant("atp")]) == ["atp"]


def test_a_currency_molecule_in_a_box_counts_as_shared_and_a_move_makes_nothing():
    names = {"amp": "AMP", "b": "beta"}
    pw = _pw([_r("r1", "a", "amp"), _r("r2", "amp", "c"), _r("r3", "x", "b")], [["r1"]], names=names)
    assert "from AMP, made in R1" in _texts(pw, [["r1"]])[1]
    pw.transports = [Transport("t1", ["b"], "cy", "mi"), Transport("t2", ["b"], "mi", "nu")]
    texts = _texts(pw, [["r1"]])[1]
    assert "from beta, made in R3" in texts and not any("made in T" in s or "R3, T1" in s for s in texts)


def test_no_line_about_the_title_that_could_be_wrong():
    def said(title, names, synonyms=()):
        pw = _pw([_r("r1", "a", "b")] + [_r("r2", "b", "c")], [["r1", "r2"]], names=names)
        pw.name = title
        pw.compounds.append(Compound("x", title.split()[0] if "biosynthesis" in title else title, formula="C"))
        pw.compounds[0].synonyms = list(synonyms)
        return [s for s in _texts(pw, [["r1", "r2"]])[1] if "in the title" in s]

    assert said("Galactose biosynthesis", {}) == ["No confirmed step here makes or uses Galactose, named in the title."]
    assert said("Galactose biosynthesis", {"b": "D-Galactose"}) == []  # the name stands in a molecule of the picture
    assert said("Galactose biosynthesis", {}, ["UDP-galactose"]) == []
    assert said("Gluconeogenesis", {}) == []  # a compound that is just the title

    def made(product):
        pw = _pw([_r("r1", "u", "b"), _r("r2", "b", "c")], [["r1", "r2"]], names={"u": "uridine", "c": product})
        pw.name = "Uridine biosynthesis"
        return "No confirmed step here makes uridine, named in the title." in _texts(pw, [["r1", "r2"]])[1]

    assert made("uridine 5'-monophosphate") and not made("beta-uridine")  # another molecule, against a form of the same one
    pw = _pw(_chain(2), [["r0", "r1"]], names={"m2": "D-Serine", "m1": "L-Serine"})
    pw.name = "Serine biosynthesis"
    root, texts = _texts(pw, [["r0", "r1"]])
    marked = [g.get("data-mol") for g in root.findall(NS + "g") if "named in the title" in [t.text for t in g.findall(NS + "text")]]
    assert marked == ["m1"]
