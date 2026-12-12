"""OQ-13: the drawing keeps non-catalyst modifiers, draws identical transports once, and shows regulation by default (D-OQ3).
Small hand-made payloads, offline."""
from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET

import pytest

from t2pw.vision import diagram
from t2pw.vision.diagram import render as R
from t2pw.vision.drawing_model import from_payload

NS = "{http://www.w3.org/2000/svg}"


def payload(**over):
    p = {"entities": {"compounds": [{"name": "alpha"}, {"name": "beta"}, {"name": "gamma"}, {"name": "citrate"}],
                      "proteins": [{"name": "EnzA"}, {"name": "Kinase K"}, {"name": "TransP"}, {"name": "TransQ"}],
                      "protein_complexes": [{"name": "EnzA complex"}, {"name": "Rep complex"}],
                      "subcellular_locations": [{"name": "cytoplasm"}, {"name": "extracellular"}]},
         "biological_states": [{"name": "cyto state", "subcellular_location": "cytoplasm"},
                               {"name": "outside", "subcellular_location": "extracellular"}],
         "processes": {"reactions": [
             {"name": "alpha to beta", "inputs": ["alpha"], "outputs": ["beta"],
              "enzymes": [{"entity": "EnzA complex", "entity_type": "protein_complex"}],
              "modifiers": [{"entity": "EnzA complex", "entity_type": "protein_complex", "role": "catalyst"},
                            {"entity": "Kinase K", "entity_type": "protein", "role": "activator", "evidence": "K activates"},
                            {"entity": "citrate", "entity_type": "compound", "role": "inhibitor"},
                            {"entity": "Rep complex", "entity_type": "protein_complex", "role": "cofactor"},
                            {"entity": "Ghost protein", "entity_type": "protein", "role": "activator"}],
              "biological_state": "cyto state"},
             {"name": "beta to gamma", "inputs": ["beta"], "outputs": ["gamma"], "enzymes": [{"entity": "EnzA"}],
              "biological_state": "cyto state"}],
             "transports": [
                 {"name": "beta out 1", "cargo": "beta", "from_biological_state": "cyto state", "to_biological_state": "outside",
                  "transporters": [{"protein": "TransP"}]},
                 {"name": "beta out 2", "cargo": "beta", "from_biological_state": "cyto state", "to_biological_state": "outside",
                  "transporters": [{"protein": "TransQ"}]},
                 {"name": "beta out 3", "cargo": "beta", "from_biological_state": "cyto state", "to_biological_state": "outside"},
                 {"name": "beta in", "cargo": "beta", "from_biological_state": "outside", "to_biological_state": "cyto state"}],
             "interactions": []}}
    p.update(over)
    return p


def drawn(dm, style="bands"):
    st, svg, m, lay = diagram._draw(dm, style)
    return svg, m


def edges(svg):
    return [e for e in ET.fromstring(svg).iter(NS + "path") if e.get("data-ik") is not None]


def view(svg, name):
    return next(g for g in ET.fromstring(svg).iter(NS + "g") if name in (g.get("class") or "").split())


# ---------------------------------------------------------------- 1. modifiers
def test_modifiers_that_are_not_catalysts_become_links_onto_the_step_and_the_rest_is_listed():
    dm, rep = from_payload(payload(), "T")
    r = dm["processes"]["reactions"][0]
    assert [e["entity_key"] for e in r["enzymes"]] == ["pc_1"]  # the catalyst modifier is still the enzyme, not a regulator
    assert [(g["key"], g["role"]) for g in r["regulators"]] == [("rxn_1.m1", "activator"), ("rxn_1.m2", "inhibitor"), ("rxn_1.m3", "cofactor")]
    (gone,) = rep["modifiers_not_drawn"]  # a name that is no entity is listed, never invented
    assert gone["name"] == "Ghost protein" and gone["role"] == "activator" and gone["reaction"] == "alpha to beta"
    assert not any(e["name"] == "Ghost protein" for b in dm["entities"].values() for e in b)
    for style in ("bands", "cell", "spine"):
        svg, m = drawn(dm, style)
        by = {e.get("data-ik"): e for e in edges(svg)}
        assert [set((by[k].get("class") or "").split()) & {"act", "inh", "assoc"} for k in ("rxn_1.m1", "rxn_1.m2", "rxn_1.m3")] == [{"act"}, {"inh"}, {"assoc"}]
        assert by["rxn_1.m1"].get("data-ea") == "protein:prot_2" and by["rxn_1.m1"].get("data-eb") == "step:R1"
        assert ">cofactor<" in svg  # the labelled modifier
        assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}, style


def test_a_modifier_with_no_role_is_a_labelled_modifier_and_an_enzyme_row_with_a_role_is_a_regulator():
    p = payload()
    p["processes"]["reactions"][1]["modifiers"] = [{"entity": "citrate", "entity_type": "compound"}]
    p["processes"]["reactions"][1]["enzymes"].append({"entity": "Kinase K", "role": "inhibitor"})
    dm, _ = from_payload(p, "T")
    assert [(g["role"], g["entity_key"]) for g in dm["processes"]["reactions"][1]["regulators"]] == [("inhibitor", "prot_2"), ("modifier", "cmp_4")]  # enzyme rows first
    assert [e["entity_key"] for e in dm["processes"]["reactions"][1]["enzymes"]] == ["prot_1"]


def test_identical_reactions_drawn_once_keep_every_modifier_of_every_copy():
    p = payload()
    rx = copy.deepcopy(p["processes"]["reactions"][0])
    rx["name"] = "alpha to beta again"
    rx["modifiers"] = [{"entity": "citrate", "entity_type": "compound", "role": "inhibitor"}]
    p["processes"]["reactions"].append(rx)
    dm, _ = from_payload(p, "T")
    svg, m = drawn(dm)
    lines = [e.get("data-ik") for e in edges(svg) if e.get("data-ik", "").startswith("rxn_")]
    assert sorted(lines) == ["rxn_1.m1", "rxn_1.m2 rxn_3.m1", "rxn_1.m3"]  # the inhibitor both copies state is one line carrying both keys
    assert {e.get("data-eb") for e in edges(svg) if e.get("data-ik", "").startswith("rxn_")} == {"step:R1"}
    assert diagram.selfcheck(dm, svg)["ok"]
    rx3 = copy.deepcopy(dm)
    rx3["processes"]["reactions"][2]["regulators"][0]["role"] = "activator"  # another kind of link: a line of its own
    svg3, _ = drawn(rx3)
    assert sorted(e.get("data-ik") for e in edges(svg3) if e.get("data-ik", "").startswith("rxn_")) == ["rxn_1.m1", "rxn_1.m2", "rxn_1.m3", "rxn_3.m1"]
    assert diagram.selfcheck(rx3, svg3)["ok"]


def test_selfcheck_names_a_modifier_that_is_not_drawn():
    dm, _ = from_payload(payload(), "T")
    svg, _ = drawn(dm)
    bad = re.sub(r'<path[^>]*data-ik="rxn_1\.m2"[^>]*>.*?</path>', "", svg, flags=re.S)
    assert bad != svg
    fails = diagram.selfcheck(dm, bad)["failures"]
    assert any("rxn_1.m2" in f and "neither drawn nor in the hidden list" in f for f in fails)


# ---------------------------------------------------------------- 2. identical transports
def test_identical_transports_are_one_step_with_every_transporter_and_the_note():
    p = payload()
    dm, _ = from_payload(p, "T")
    before = copy.deepcopy(dm["processes"]["transports"])
    svg, m = drawn(dm)
    steps = [g for g in view(svg, "view-core").iter(NS + "g") if "transport" in (g.get("class") or "").split() and g.get("data-k")]
    assert sorted(g.get("data-k") for g in steps) == ["tr_1 tr_2 tr_3", "tr_4"]  # the opposite direction stays its own step
    assert "×3 in data" in svg and "identical transports in the data" in svg
    core = view(svg, "view-core")
    assert {g.get("data-ent") for g in core.iter(NS + "g") if g.get("data-ent", "").startswith("protein:")} >= {"protein:prot_3", "protein:prot_4"}
    assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}
    assert dm["processes"]["transports"] == before  # the data is untouched
    # OQ-50: each transporter also carries its place basis and why (place_basis / place_why); the old assertion compared whole dicts
    assert [[{k: v for k, v in x.items() if not k.startswith("place_")} for x in t["transporters"]] for t in dm["processes"]["transports"][:3]] == [
        [dict(entity_type="protein", entity_key="prot_3", biological_state_key="bs_1")],
        [dict(entity_type="protein", entity_key="prot_4", biological_state_key="bs_1")], []]


def test_selfcheck_names_a_merged_transport_without_its_note_or_transporter():
    dm, _ = from_payload(payload(), "T")
    svg, _ = drawn(dm)
    no_note = svg.replace("×3 in data", "")
    assert any("T1 stands for 3 identical transports" in f for f in diagram.selfcheck(dm, no_note)["failures"])
    dm2 = copy.deepcopy(dm)
    dm2["processes"]["transports"][2]["transporters"] = [dict(entity_type="protein", entity_key="prot_1", biological_state_key="bs_1")]
    assert any("transporter protein:prot_1 not drawn" in f for f in diagram.selfcheck(dm2, svg)["failures"])


def test_every_merged_transport_still_gets_an_sbml_reaction_glyph():
    from t2pw.clean_model.builder import build_from_payload
    from t2pw.clean_model.export.sbml import sbml_text
    p = payload()
    dm, _ = from_payload(p, "T")
    geo = diagram.drawing_geometry(dm)
    mem = {n["label"]: n["members"] for n in geo["nodes"] if n["kind"] == "junction" and n.get("jkind") == "transport"}
    assert [x["payload_index"] for x in mem["T1"]] == [0, 1, 2] and [x["payload_index"] for x in mem["T4"]] == [3]
    S, L = "http://www.sbml.org/sbml/level3/version2/core", "http://www.sbml.org/sbml/level3/version1/layout/version1"
    root = ET.fromstring(sbml_text(build_from_payload(p, {}, None), layout=geo))
    rx = {e.get("id") for e in root.iter("{%s}reaction" % S)}
    assert {"t_1", "t_2", "t_3", "t_4"} <= rx
    assert rx - {e.get("{%s}reaction" % L) for e in root.iter("{%s}reactionGlyph" % L)} == set()


# ---------------------------------------------------------------- 3. regulation by default (D-OQ3)
def with_links(n):
    p = payload()
    p["entities"]["proteins"] += [{"name": "Reg %d" % i} for i in range(n)]
    p["processes"]["interactions"] = [{"entity_1": "Reg %d" % i, "entity_2": "alpha", "relationship": "activation" if i % 2 else "inhibition",
                                       "biological_state": "cyto state"} for i in range(n)]
    for k in ("modifiers",):
        p["processes"]["reactions"][0].pop(k)  # only the n interactions count
    return p


def test_the_constant_is_twelve():
    assert R.REG_DEFAULT_MAX == 12


@pytest.mark.parametrize("n, default", [(12, "shown"), (13, "hidden")])
def test_regulation_is_drawn_by_default_up_to_the_limit_and_hidden_above_it(n, default):
    dm, _ = from_payload(with_links(n), "T")
    svg, m = drawn(dm)
    root = ET.fromstring(svg)
    assert root.get("data-reg-default") == default and len(root.get("data-hidden").split()) == n
    core, full = view(svg, "view-core"), view(svg, "view-full")
    n_core, n_full = (len(edges(ET.tostring(v, encoding="unicode"))) for v in (core, full))
    assert (n_core, n_full) == ((n, 0) if default == "shown" else (0, n))  # core is the view shown first
    legend = " ".join((core if default == "hidden" else full).itertext())
    assert "%d regulation links hidden" % n in legend and "Show regulation links" in legend
    assert ("Hide regulation links" in " ".join(core.itertext())) == (default == "shown")
    assert diagram.selfcheck(dm, svg) == {"ok": True, "failures": []}
    assert m.reg_default == default and diagram.diagram_metrics(dm)["reg_default"] == default


def test_selfcheck_names_a_default_that_breaks_the_rule():
    dm, _ = from_payload(with_links(12), "T")
    svg, _ = drawn(dm)
    wrong = svg.replace('data-reg-default="shown"', 'data-reg-default="hidden"')
    assert any("default view should be 'shown'" in f for f in diagram.selfcheck(dm, wrong)["failures"])


def test_a_regulator_only_a_hidden_link_names_stays_hidden_with_it():
    dm, _ = from_payload(with_links(13), "T")
    svg, m = drawn(dm)
    names = {g.get("data-ent") for g in view(svg, "view-core").iter(NS + "g") if g.get("data-ent")}
    assert not any(n.startswith("protein:") and n not in ("protein:prot_1", "protein:prot_2", "protein:prot_3", "protein:prot_4") for n in names)
    assert len({g.get("data-ent") for g in view(svg, "view-full").iter(NS + "g") if g.get("data-ent")}) == len(names) + 13


def test_a_pathway_without_regulation_has_no_toggle_and_no_default_attribute():
    p = with_links(0)
    dm, _ = from_payload(p, "T")
    svg, m = drawn(dm)
    assert "data-reg-default" not in svg and m.full is None and m.reg_default == ""
    assert diagram.selfcheck(dm, svg)["ok"]


# ---------------------------------------------------------------- review 1: the named list reaches the delivered SVG
def metadata(svg):
    import html
    import json
    return json.loads(html.unescape(re.search(r'<metadata id="t2pw-drawing">(.*?)</metadata>', svg, re.S).group(1)))


def test_a_modifier_not_drawn_is_named_in_the_delivered_svg_metadata():
    from t2pw.vision import generate as G
    svg = G._drawing(payload(), "svg", {})  # the function the product serves its SVG from
    (gone,) = metadata(svg)["modifiers_not_drawn"]
    assert (gone["name"], gone["role"], gone["reaction"]) == ("Ghost protein", "activator", "alpha to beta")
    assert gone["reason"] == "no entity of that name in the entity list"
    assert "Ghost protein" in G._drawing(payload(), "html", {})


def test_a_modifier_of_a_type_the_renderer_does_not_draw_is_named_with_its_type_not_lost():
    from t2pw.vision import generate as G
    p = payload()
    p["entities"]["element_collections"] = [{"name": "ternary IFNLR1 complex"}]
    p["processes"]["reactions"][1]["modifiers"] = [{"entity": "ternary IFNLR1 complex", "entity_type": "element_collection", "role": "activator"}]
    dm, rep = from_payload(p, "T")
    assert dm["processes"]["reactions"][1]["regulators"] == []
    (ec,) = [x for x in rep["modifiers_not_drawn"] if x["name"] == "ternary IFNLR1 complex"]
    assert ec["role"] == "activator" and ec["reaction"] == "beta to gamma" and "element_collection" in ec["reason"]
    svg = G._drawing(p, "svg", {})
    assert [x["reason"] for x in metadata(svg)["modifiers_not_drawn"] if x["name"] == "ternary IFNLR1 complex"] == ["entity type element_collection is not drawn"]
    st, svg2, m, lay = diagram._draw(dm, "bands")
    assert m.skipped == 0  # nothing a regulator names reaches the renderer's "no node" path any more


def test_the_drawable_types_are_the_renderers_own_table():
    from t2pw.vision import drawing_model as DM
    assert DM.DRAWN_TYPES is R.KIND


# ---------------------------------------------------------------- review 2: the regulation lines reach the SBML layout
def layout_refs(p):
    """{layout id: {reaction id: [(glyph role, species name)]}} and {layout id: set of species names with a species glyph}, of the served SBML."""
    from t2pw.clean_model.builder import build_from_payload
    from t2pw.clean_model.export.sbml import sbml_text
    dm, _ = from_payload(p, "T")
    root = ET.fromstring(sbml_text(build_from_payload(p, {}, None), layout=diagram.drawing_geometry(dm)))
    S, L = "http://www.sbml.org/sbml/level3/version2/core", "http://www.sbml.org/sbml/level3/version1/layout/version1"
    name = {s.get("id"): s.get("name") for s in root.iter("{%s}species" % S)}
    mods = {r.get("id"): {name[m.get("species")] for m in r.iter("{%s}modifierSpeciesReference" % S)} for r in root.iter("{%s}reaction" % S)}
    refs, drawn_sp = {}, {}
    for lay in root.iter("{%s}layout" % L):
        sg = {g.get("{%s}id" % L): name[g.get("{%s}species" % L)] for g in lay.iter("{%s}speciesGlyph" % L)}
        drawn_sp[lay.get("{%s}id" % L)] = set(sg.values())
        refs[lay.get("{%s}id" % L)] = {rg.get("{%s}reaction" % L): [(x.get("{%s}role" % L), sg[x.get("{%s}speciesGlyph" % L)]) for x in rg.iter("{%s}speciesReferenceGlyph" % L)]
                                       for rg in lay.iter("{%s}reactionGlyph" % L)}
    return refs, drawn_sp, mods


def test_every_modifier_drawn_in_a_layout_has_a_species_reference_glyph_from_its_reaction():
    refs, drawn_sp, mods = layout_refs(payload())
    assert mods["r_1"] >= {"Kinase K", "citrate", "Rep complex", "EnzA complex"}
    first, second = refs["g_layout"]["r_1"], refs["g2_layout"]["r_1"]
    assert {("activator", "Kinase K"), ("inhibitor", "citrate"), ("modifier", "Rep complex")} <= set(first)
    for lay, got in (("g_layout", first), ("g2_layout", second)):
        for sp in (mods["r_1"] & drawn_sp[lay]) - {"Ghost protein"}:  # a species the layout draws has its line from the reaction (Ghost is only in the "not drawn" strip)
            assert sp in {s for _, s in got}, (lay, sp)
    # the second layout is the view without the regulation lines: it draws none of the three, so it has no glyph for them (consistent, not lost)
    assert not ({"Kinase K", "citrate", "Rep complex"} & drawn_sp["g2_layout"])
    assert "Ghost protein" not in {s for lay in refs.values() for rl in lay.values() for _, s in rl}  # never drawn, so no line to it


def test_merged_copies_glyph_only_their_own_regulators():
    p = payload()
    rx = copy.deepcopy(p["processes"]["reactions"][0])
    rx["name"] = "alpha to beta again"
    rx["modifiers"] = [{"entity": "citrate", "entity_type": "compound", "role": "inhibitor"}]
    p["processes"]["reactions"].append(rx)
    refs, _, _ = layout_refs(p)
    reg = lambda rid: {(r, s) for r, s in refs["g_layout"][rid] if r in ("activator", "inhibitor", "modifier") and s != "EnzA complex"}  # noqa: E731  (the enzyme's own line is not a regulator)
    assert reg("r_1") == {("activator", "Kinase K"), ("inhibitor", "citrate"), ("modifier", "Rep complex")}
    assert reg("r_3") == {("inhibitor", "citrate")}  # not Kinase K, not Rep complex: those are the other copy's


# ---------------------------------------------------------------- review 2: negative role words, nameless modifiers
def test_inactivators_are_drawn_as_inhibitions_not_activations():
    for word in ("inactivator", "deactivator", "inactivates", "Inactivation"):
        assert R.icls(word) == "inh", word
    assert [R.icls(w) for w in ("activator", "activates", "inducer", "stimulator")] == ["act"] * 4
    p = payload()
    p["processes"]["reactions"][1]["modifiers"] = [{"entity": "Kinase K", "entity_type": "protein", "role": "activator"},
                                                   {"entity": "Kinase K", "entity_type": "protein", "role": "inactivator"}]
    dm, _ = from_payload(p, "T")
    svg, _ = drawn(dm)
    cls = {e.get("data-ik"): {c for c in (e.get("class") or "").split() if c in ("act", "inh")} for e in edges(svg) if e.get("data-ik", "").startswith("rxn_2")}
    assert cls == {"rxn_2.m1": {"act"}, "rxn_2.m2": {"inh"}}
    assert diagram.selfcheck(dm, svg)["ok"]


def test_a_modifier_written_as_a_bare_string_is_drawn_or_named():
    p = payload()
    p["processes"]["reactions"][1]["modifiers"] = ["Kinase K", "Nobody", 7]
    dm, rep = from_payload(p, "T")
    assert [(g["entity_key"], g["role"]) for g in dm["processes"]["reactions"][1]["regulators"]] == [("prot_2", "modifier")]
    assert [(x["name"], x["reaction"]) for x in rep["modifiers_not_drawn"] if x["reaction"] == "beta to gamma"] == [("Nobody", "beta to gamma"), ("", "beta to gamma")]
