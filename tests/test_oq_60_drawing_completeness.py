"""OQ-60: the drawing says what the data says. One test per numbered item of the brief, on small hand-made payloads, plus the inferred
actor (biotin BioX), the place basis, both regulation views, and the PAPER_ONLY view. Fields that other tasks define (OQ-20, OQ-30, OQ-41,
OQ-42, OQ-50) are given here as the briefs name them; the drawing carries them through and never derives them."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from t2pw.vision import diagram
from t2pw.vision.drawing_model import from_payload

NS = "{http://www.w3.org/2000/svg}"


def payload(**over):
    p = {"entities": {"compounds": [{"name": n} for n in ("alpha", "beta", "gamma", "delta", "ATP", "ADP", "diphosphate")],
                      "proteins": [{"name": "EnzA", "ec_numbers": ["2.7.1.1"], "gene_name": "ENZA1"}, {"name": "EnzB"}, {"name": "EnzC"},
                                   {"name": "TranP"}],
                      "protein_complexes": [{"name": "Solo complex", "components": [{"name": "Solo", "stoichiometry": 1}]},
                                            {"name": "Duo complex", "components": [{"name": "D1"}, {"name": "D2"}]}],
                      "subcellular_locations": [{"name": "cytoplasm"}, {"name": "extracellular"}]},
         "biological_states": [{"name": "cyto state", "subcellular_location": "cytoplasm"},
                               {"name": "outside", "subcellular_location": "extracellular"}],
         "processes": {"reactions": [{"name": "alpha to beta", "inputs": ["alpha"], "outputs": ["beta"],
                                      "enzymes": [{"entity": "EnzA", "entity_type": "protein", "role": "catalyst"}],
                                      "biological_state": "cyto state"}],
                       "transports": [], "interactions": []}}
    p.update(over)
    return p


def rx(p, i=0):
    return p["processes"]["reactions"][i]


def draw(p, style="bands"):
    dm, rep = from_payload(p, "OQ-60 test")
    svg = diagram.render_svg(dm, style=style)
    return dm, rep, svg, ET.fromstring(svg)


def cls(el):
    return (el.get("class") or "").split()


def groups(root, c):
    return [g for g in root.iter(NS + "g") if c in cls(g)]


def edges(root, tag=None, kind=None):
    return [e for e in root.iter(NS + "path") if "e" in cls(e) and e.get("data-p") and (tag is None or e.get("data-p") == tag)
            and (kind is None or e.get("data-ek") == kind)]


def view_core(root):
    return next(g for g in root.iter(NS + "g") if "view-core" in cls(g))


def legend_text(root):
    return " ".join(t for g in view_core(root).iter(NS + "g") if "legend" in cls(g) for t in g.itertext())


def ok(dm, svg):
    s = diagram.selfcheck(dm, svg)
    assert s == {"ok": True, "failures": []}, s["failures"]


def node_texts(root):
    return [" ".join(t.text or "" for t in g if t.tag == NS + "text") for g in groups(root, "n") if g.get("data-ent")]


# 1. coefficients ------------------------------------------------------------------------------------------------------------------
def test_1_coefficients_from_the_paper_and_from_the_record():
    p = payload()
    r = rx(p)
    r.update(inputs=["alpha", "ATP"], outputs=["beta", "ADP"], stated_stoichiometry={"ATP": 2, "alpha": 3})
    r["completion"] = {"source": "rhea", "rhea_id": "RHEA:1", "participants": [
        {"side": "input", "name": "alpha", "slot": 0, "name_at_anchoring": "alpha", "coefficient": 5},  # the paper's 3 wins over the record's 5
        {"side": "output", "name": "beta", "slot": 0, "name_at_anchoring": "beta", "coefficient": 4}]}
    dm, rep, svg, root = draw(p)
    left, right = dm["processes"]["reactions"][0]["left"], dm["processes"]["reactions"][0]["right"]
    assert [(x.get("coef"), x.get("coef_src")) for x in left] == [(3, "paper"), (2, "paper")]
    assert (right[0].get("coef"), right[0].get("coef_src")) == (4, "rhea") and "coef" not in right[1]
    assert "2 ATP" in node_texts(root)  # a side stub of its own step: the number is part of its label
    assert sorted(e.get("data-coef") for e in edges(root, "R1") if e.get("data-coef")) == ["2", "3", "4"]
    pills = [g for g in groups(root, "cpill") if g.get("data-pc") == "coef"]
    assert sorted("".join(g.itertext()) for g in pills) == ["3×", "4×"]  # a main molecule: a pill on its line
    assert "number of molecules" in legend_text(root)
    ok(dm, svg)
    p2 = payload()  # a coefficient of 1 is nothing to say; a name that is no participant is listed, not drawn
    rx(p2)["stated_stoichiometry"] = {"alpha": 1, "nothing": 2}
    dm2, rep2, svg2, root2 = draw(p2)
    assert not [e for e in edges(root2) if e.get("data-coef")] and rep2["stoichiometry_not_drawn"][0]["name"] == "nothing"
    assert "number of molecules" not in legend_text(root2)


# 2. database-added molecules -------------------------------------------------------------------------------------------------------
def test_2_db_added_molecules_look_different_and_say_where_from():
    p = payload()
    r = rx(p)
    r.update(outputs=["beta", "diphosphate", "delta"])
    r["completion"] = {"source": "rhea", "rhea_id": "RHEA:12345", "participants": [
        {"side": "output", "name": "diphosphate", "slot": 1, "name_at_anchoring": "diphosphate", "added": True, "chebi_id": "CHEBI:18361"},
        {"side": "output", "name": "delta", "slot": 2, "name_at_anchoring": "delta", "added": True, "chebi_id": "CHEBI:1"}]}
    p["processes"]["reactions"].append({"name": "delta to gamma", "inputs": ["delta"], "outputs": ["gamma"], "biological_state": "cyto state",
                                        "enzymes": [{"entity": "EnzB", "entity_type": "protein", "role": "catalyst"}]})  # states delta itself
    dm, rep, svg, root = draw(p)
    marked = [g for g in groups(root, "n") if g.get("data-add")]
    names = {" ".join(t.text or "" for t in g if t.tag == NS + "text") for g in marked}
    assert names == {"diphosphate"} and all("dbadd" in cls(g) for g in marked)  # delta is stated by the paper in step 2: only R1's line is marked
    assert "RHEA:12345" in "".join(t.text or "" for g in marked for t in g if t.tag == NS + "title")
    assert len([e for e in edges(root, "R1") if e.get("data-add")]) == 2  # both added participants have a marked line
    assert any("dbadd" in cls(e) for e in edges(root, "R1") if e.get("data-e") == "compound:cmp_4")
    assert not [e for e in edges(root, "R2") if e.get("data-add")]
    assert "added from Rhea, not stated in the paper" in legend_text(root)
    ok(dm, svg)
    plain = draw(payload())[3]
    assert not [g for g in plain.iter() if g.get("data-add")] and "added from Rhea" not in legend_text(plain)


# 3. reversible versus backward ---------------------------------------------------------------------------------------------------
def test_3_reversible_step_has_its_own_arrow_and_backward_is_not_it():
    p = payload()
    p["processes"]["reactions"] += [
        {"name": "beta to gamma", "inputs": ["beta"], "outputs": ["gamma"], "biological_state": "cyto state", "reversible": True,
         "reversible_evidence": "the step is reversible"},
        {"name": "gamma to delta", "inputs": ["gamma"], "outputs": ["delta"], "biological_state": "cyto state", "direction": "<"},
        {"name": "delta to alpha", "inputs": ["delta"], "outputs": ["alpha"], "biological_state": "cyto state", "reversible": False, "direction": "<>"}]
    dm, rep, svg, root = draw(p)
    assert [r["direction"] for r in dm["processes"]["reactions"]] == [">", "<>", "<", ">"]  # reversible:false beats a "both" direction
    ends = {tag: (any(e.get("marker-start") for e in edges(root, tag, "sub")), any(e.get("marker-end") for e in edges(root, tag, "prod")))
            for tag in ("R1", "R2", "R3", "R4")}
    assert ends == {"R1": (False, True), "R2": (True, True), "R3": (True, False), "R4": (False, True)}
    txt = legend_text(root)
    assert "reversible step" in txt and "backward step" in txt
    ok(dm, svg)
    assert "reversible step" not in legend_text(draw(payload())[3])  # nothing stated: one forward arrow, no legend line


# 4. enzymes --------------------------------------------------------------------------------------------------------------------------
def test_4_enzymes_single_protein_alternatives_and_mismatch():
    p = payload()
    r = rx(p)
    r["enzymes"] = [{"entity": "EnzA", "entity_type": "protein", "role": "catalyst", "alternative_group": 0},  # OQ-41 writes the group as an int index (0 is a group)
                    {"entity": "EnzC", "entity_type": "protein", "role": "catalyst", "alternative_group": 0},
                    {"entity": "Solo complex", "entity_type": "protein_complex", "role": "catalyst"},
                    {"entity": "EnzB", "entity_type": "protein", "role": "catalyst"}]
    r["flags"] = [{"flag": "enzyme_mismatch", "enzyme": "EnzB", "enzyme_ec": "1.1.1.1", "anchor_ec": "2.7.1.1"}]
    dm, rep, svg, root = draw(p)
    r1 = dm["processes"]["reactions"][0]
    assert [e["entity_key"] for e in r1["enzymes"]] == ["prot_1", "prot_3", "pc_1"] and r1["enzyme_mismatch"][0]["name"] == "EnzB"
    assert rep["enzymes_not_drawn"][0]["name"] == "EnzB"
    drawn = {g.get("data-ent"): cls(g) for g in groups(root, "n") if g.get("data-ent", "").split(":")[0] in ("protein", "protein_complex")}
    assert "protein" in drawn["protein_complex:pc_1"] and "complex" not in drawn["protein_complex:pc_1"]  # one protein: a protein, not a hexagon
    assert "complex" not in {c for g in groups(view_core(root), "legend") for h in g.iter(NS + "g") for c in cls(h)} - {"legend"}
    assert not [e for e in edges(root, "R1", "cat") if e.get("data-e") == "protein:prot_2"]  # the mismatched enzyme is not a catalyst
    jn = next(g for g in groups(root, "jn") if g.get("data-p") == "R1")
    assert jn.get("data-mism") == "1" and "enzyme not drawn" in "".join(t.text or "" for t in jn if t.tag == NS + "title")
    alts = edges(root, "R1", "cat")
    assert sorted(e.get("data-alt") or "-" for e in alts) == ["-", "1", "1"]
    assert [g.get("data-pc") for g in groups(root, "cpill") if g.get("data-pc")] == ["alt"] and "alternative enzymes" in legend_text(root)
    title = next("".join(t.text or "" for t in g if t.tag == NS + "title") for g in groups(root, "n") if g.get("data-ent") == "protein:prot_1")
    assert "EC 2.7.1.1" in title and "gene: ENZA1" in title  # the hover names the EC and the database's own name
    ok(dm, svg)
    q = payload()  # OQ-41 as it is written: the enzyme is moved OUT of the step's list, only the flag (enzyme, enzyme_ec, anchor_ec) is left
    rx(q)["flags"] = [{"flag": "enzyme_mismatch", "enzyme": "EnzB", "enzyme_ec": "1.1.1.1", "anchor_ec": "2.7.1.1", "rhea_id": "RHEA:1"}]
    dmq, repq, svgq, rootq = draw(q)
    assert dmq["processes"]["reactions"][0]["enzyme_mismatch"][0]["name"] == "EnzB" and repq["enzymes_not_drawn"][0]["name"] == "EnzB"
    jq = next(g for g in groups(rootq, "jn") if g.get("data-p") == "R1")
    tq = "".join(t.text or "" for t in jq if t.tag == NS + "title")
    assert jq.get("data-mism") == "1" and "EnzB (EC 1.1.1.1, the record's EC 2.7.1.1)" in tq
    assert not [e for e in edges(rootq, "R1", "cat") if e.get("data-e") == "protein:prot_2"]
    ok(dmq, svgq)
    p2 = payload()  # a complex of two proteins stays a complex, and only then does the legend say "complex"
    rx(p2)["enzymes"] = [{"entity": "Duo complex", "entity_type": "protein_complex", "role": "catalyst"}]
    dm2, _, svg2, root2 = draw(p2)
    assert "complex" in {c for g in groups(view_core(root2), "legend") for h in g.iter(NS + "g") for c in cls(h)}
    ok(dm2, svg2)


# 5. transporters, inferred transport ----------------------------------------------------------------------------------------------
def test_5_transporter_on_its_step_and_inferred_transport_marked():
    p = payload()
    p["processes"]["transports"] = [
        {"name": "beta out", "cargo": "beta", "from_biological_state": "cyto state", "to_biological_state": "outside",
         "transporters": [{"entity": "TranP", "entity_type": "protein", "biological_state": "cyto state"}]},
        {"name": "gamma out", "cargo": "gamma", "from_biological_state": "cyto state", "to_biological_state": "outside",
         # the real OQ-42 shape (final_payload_compartment_gaps._transport): the basis sits in ``inferred_transport``
         "provenance": "inferred", "inferred_transport": {"kind": "compartment_gap", "basis": "made in cyto by R1, used in outside by R2, no transport stated"}}]
    dm, rep, svg, root = draw(p)
    cat = edges(root, "T1", "cat")
    assert len(cat) == 1 and cat[0].get("data-e") == "protein:prot_4"  # the transporter is drawn on its own transport step
    jns = {g.get("data-p"): g for g in groups(root, "jn") if g.get("data-k")}
    assert jns["T2"].get("data-prov") == "inferred" and not jns["T1"].get("data-prov")
    assert "prov-inferred" in cls(jns["T2"]) and "inferred: no transport stated in the paper" in legend_text(root)
    assert "made in cyto by R1, used in outside by R2, no transport stated" in "".join(t.text or "" for t in jns["T2"] if t.tag == NS + "title")
    ok(dm, svg)
    assert "inferred: no transport" not in legend_text(draw(payload(processes=dict(payload()["processes"], transports=[{
        "name": "beta out", "cargo": "beta", "from_biological_state": "cyto state", "to_biological_state": "outside"}])))[3])


def test_5b_transporter_the_paper_does_not_state_wears_the_actor_mark():
    p = payload()
    p["processes"]["transports"] = [{"name": "beta out", "cargo": "beta", "from_biological_state": "cyto state", "to_biological_state": "outside",
                                     "transporters": [{"entity": "TranP", "entity_type": "protein", "biological_state": "cyto state", "provenance": "inferred"}]}]
    dm, rep, svg, root = draw(p)
    assert dm["processes"]["transports"][0]["transporters"][0]["provenance"] == "inferred"
    assert [g.get("data-prov") for g in groups(root, "n") if g.get("data-ent") == "protein:prot_4"] == ["inferred"]
    assert "actor the paper does not state" in legend_text(root)
    ok(dm, svg)


# 6. honest gaps ------------------------------------------------------------------------------------------------------------------
def test_6_not_completed_and_default_place_say_so():
    p = payload()
    rx(p)["completion"] = {"source": "none", "reason": "no database reaction fits"}
    p["processes"]["reactions"].append({"name": "beta to gamma", "inputs": ["beta"], "outputs": ["gamma"], "biological_state": "cyto state",
                                        "completion": {"source": "rhea", "rhea_id": "RHEA:7", "participants": []}})
    dm, rep, svg, root = draw(p)
    jns = {g.get("data-p"): g for g in groups(root, "jn") if g.get("data-k")}
    assert jns["R1"].get("data-nc") == "1" and not jns["R2"].get("data-nc")
    assert "no database reaction fits" in "".join(t.text or "" for t in jns["R1"] if t.tag == NS + "title")
    assert "not completed" in legend_text(root)
    ok(dm, svg)
    q = payload()
    q["biological_states"][0]["subcellular_location_is_default"] = True  # OQ-12 flag on the state row
    for style in ("bands", "cell", "spine"):
        dm2, _, svg2, root2 = draw(q, style)
        assert "location not stated" in " ".join(view_core(root2).itertext()), style  # OQ-50 / ruling 21: the caption is "location not stated" (was "place not stated in the paper (default)")
        ok(dm2, svg2)
    assert "location not stated" not in " ".join(draw(payload())[3].itertext())  # a drawing whose every step has a place draws no such box


def test_6b_place_basis_of_a_step_is_marked_when_it_is_not_stated():
    # OQ-50 writes the basis on the drawing model, not on the payload: ``place_basis`` on a reaction, ``left_/right_place_basis`` on the
    # elements of a transport. Built here the way its ``tag(sp)`` builds it (a drawing-model-level input); this branch never derives it.
    p = payload()
    p["processes"]["reactions"].append({"name": "beta to gamma", "inputs": ["beta"], "outputs": ["gamma"], "biological_state": "cyto state"})
    p["processes"]["transports"] = [
        {"name": "gamma out", "cargo": "gamma", "from_biological_state": "cyto state", "to_biological_state": "outside"},
        {"name": "delta out", "cargo": "delta", "from_biological_state": "cyto state", "to_biological_state": "outside"}]
    rx(p)["place_basis"] = "pathway"  # a payload row is not where the field lives: read by nobody
    dm, rep = from_payload(p, "OQ-60 test")
    # OQ-50 merge (was: "no basis anywhere: nothing marked"): the model tags every step with the basis it decided; the payload row's field is still read by nobody
    assert all(r.get("place_basis") for r in dm["processes"]["reactions"]) and rx(p)["place_basis"] == "pathway"
    assert dm["processes"]["reactions"][0]["place_basis"] != "pathway"
    dm["processes"]["reactions"][0]["place_basis"] = "pathway"
    dm["processes"]["reactions"][1]["place_basis"] = "stated"
    t1, t2 = dm["processes"]["transports"]
    t1["transport_elements"][0]["left_place_basis"] = "pathway"
    t1["transport_elements"][0]["right_place_basis"] = "stated"
    t2["transport_elements"][0]["left_place_basis"] = "not_stated"
    svg = diagram.render_svg(dm, style="bands")
    root = ET.fromstring(svg)
    jns = {g.get("data-p"): g for g in groups(root, "jn") if g.get("data-k")}
    assert jns["R1"].get("data-pb") == "pathway" and not jns["R2"].get("data-pb")
    assert jns["T1"].get("data-pb") == "pathway" and jns["T2"].get("data-pb") == "not_stated"  # the molecule half is drawn too
    assert "the paper does not say where" in legend_text(root)
    ok(dm, svg)
    bad = svg.replace('data-pb="not_stated"', "", 1)
    assert any("place basis" in f for f in diagram.selfcheck(dm, bad)["failures"])


def _added_delta(p):
    rx(p).update(outputs=["beta", "delta"])
    rx(p)["completion"] = {"source": "rhea", "rhea_id": "RHEA:12345", "participants": [
        {"side": "output", "name": "delta", "slot": 1, "name_at_anchoring": "delta", "added": True, "chebi_id": "CHEBI:1"}]}


def test_6c_a_molecule_stated_as_a_transport_is_not_labelled_added_from_a_database():
    # citrulline-like case: ``delta`` is a Rhea-added product of R1 and also stated by the paper as a transport cargo. The node must not
    # carry the whole-node "added" label; only R1's own product line does.
    p = payload()
    _added_delta(p)
    p["processes"]["transports"] = [{"name": "delta out", "cargo": "delta", "from_biological_state": "cyto state", "to_biological_state": "outside"}]
    dm, rep, svg, root = draw(p)
    delta = [g for g in groups(root, "n") if g.get("data-ent") and "delta" in "".join(g.itertext())]
    assert delta and not any(g.get("data-add") for g in delta)
    assert any(e.get("data-add") for e in edges(root, "R1", "prod")) or any(e.get("data-add") for e in edges(root, "R1"))
    ok(dm, svg)
    # the same molecule with no other statement does get the label (the rule is "every line that ends here is an addition")
    p2 = payload()
    _added_delta(p2)
    dm2, rep2, svg2, root2 = draw(p2)
    assert any(g.get("data-add") for g in groups(root2, "n") if g.get("data-ent") and "delta" in "".join(g.itertext()))
    # a drawing that marks the node while a stated transport ends there is a selfcheck failure
    ent = delta[0].get("data-ent")
    bad = svg.replace(f'data-ent="{ent}"', f'data-ent="{ent}" data-add="rhea"', 1)
    assert bad != svg and any("states it" in f for f in diagram.selfcheck(dm, bad)["failures"])


def test_9c_generate_carries_what_is_not_drawn_into_the_svg_metadata():
    from t2pw.vision import generate as G
    import json
    import html as H
    p = payload()
    rx(p)["stated_stoichiometry"] = {"nobody": 2}  # a name that is no participant: listed, not drawn
    out = G._drawing(p, "svg", {"pathway_name": "x"})
    meta = json.loads(H.unescape(re.search(r'<metadata id="t2pw-drawing">(.*?)</metadata>', out, re.S).group(1)))
    assert meta["stoichiometry_not_drawn"]
    clean = json.loads(H.unescape(re.search(r'<metadata id="t2pw-drawing">(.*?)</metadata>', G._drawing(payload(), "svg", {"pathway_name": "x"}), re.S).group(1)))
    assert "stoichiometry_not_drawn" not in clean and "enzymes_not_drawn" not in clean


# 7. named, not placed -------------------------------------------------------------------------------------------------------------
def test_7_mentioned_not_placed_is_one_note_never_nodes():
    p = payload(mentioned_not_placed=[{"name": "Orphan X", "entity_type": "protein", "role": "enzyme"},
                                      {"name": "Pump Y", "entity_type": "protein", "role": "Transporter"},
                                      {"name": "alpha", "entity_type": "compound", "role": "substrate"}])  # alpha is drawn: not repeated
    dm, rep, svg, root = draw(p)
    mnp = groups(root, "mnp")
    assert len(mnp) == 1
    note = "\n".join("".join(t.text or "" for t in m if t.tag == NS + "title") for m in mnp[:1])
    assert "named by the paper, not assigned to a step: Orphan X" in note and "implicated transporters: Pump Y" in note and "alpha" not in note
    assert not [g for g in groups(root, "n") if "Orphan" in " ".join(g.itertext()) or "Pump" in " ".join(g.itertext())]
    ok(dm, svg)
    assert not groups(draw(payload())[3], "mnp")


# 8. no pipeline debris on a plain pathway -----------------------------------------------------------------------------------------
def test_8_no_merge_or_same_as_badges_without_duplicate_steps():
    dm, rep, svg, root = draw(payload())
    assert "in data" not in " ".join(root.itertext()) and "same as" not in " ".join(root.itertext())


# 9. selfcheck covers it all and generate runs it --------------------------------------------------------------------------------
def test_9_selfcheck_catches_what_the_drawing_leaves_out():
    p = payload()
    rx(p)["stated_stoichiometry"] = {"alpha": 3}
    rx(p)["completion"] = {"source": "none"}
    dm, rep, svg, root = draw(p)
    ok(dm, svg)
    for bad, why in ((svg.replace('data-coef="3"', 'data-coef="2"', 1), "coefficient"), (svg.replace('data-nc="1"', "", 1), "not completed"),
                     (re.sub(r'<g class="cpill coef"', '<g class="gone"', svg, count=1), "not shown")):
        assert any(why in f for f in diagram.selfcheck(dm, bad)["failures"]), why


def test_9b_generate_puts_the_selfcheck_in_the_svg_metadata():
    from t2pw.vision import generate as G
    import json
    import html as H
    out = G._drawing(payload(), "svg", {"pathway_name": "x"})
    meta = json.loads(H.unescape(re.search(r'<metadata id="t2pw-drawing">(.*?)</metadata>', out, re.S).group(1)))
    assert meta["selfcheck"] == {"ok": True, "failures": []}
    page = G._drawing(payload(), "html", {"pathway_name": "x"})
    assert '"selfcheck"' in page


# inferred actor (biotin BioX) ---------------------------------------------------------------------------------------------------
def test_inferred_actor_wears_the_mark_and_the_paper_statement_removes_it():
    p = payload()
    rx(p)["enzymes"] = [{"entity": "EnzA", "entity_type": "protein", "role": "catalyst", "provenance": "inferred"}]
    dm, rep, svg, root = draw(p)
    assert dm["processes"]["reactions"][0]["enzymes"][0]["provenance"] == "inferred"
    n = next(g for g in groups(root, "n") if g.get("data-ent") == "protein:prot_1")
    assert n.get("data-prov") == "inferred" and "inf" in cls(n) and any("mark" in cls(g) for g in n.iter(NS + "g"))
    assert edges(root, "R1", "cat")[0].get("data-prov") == "inferred" and "actor the paper does not state" in legend_text(root)
    ok(dm, svg)
    q = payload()  # stated by the paper (Stage-1 "extracted"): no mark
    rx(q)["enzymes"] = [{"entity": "EnzA", "entity_type": "protein", "role": "catalyst", "provenance": "extracted"}]
    root2 = draw(q)[3]
    assert not [g for g in root2.iter() if g.get("data-prov")] and "actor the paper does not state" not in legend_text(root2)


# both regulation views leave no overlap -------------------------------------------------------------------------------------------
def _crowded():
    """Many side stubs under steps in a bands drawing with regulation links: the hiding view re-lays out and must not overlap either."""
    names = [f"c{i}" for i in range(1, 9)] + ["ATP", "ADP", "AMP", "diphosphate", "NADH", "NAD+", "CoA", "H+"]
    p = payload(entities={"compounds": [{"name": n} for n in names], "proteins": [{"name": f"E{i}"} for i in range(1, 8)] + [{"name": "Reg"}],
                          "protein_complexes": [], "subcellular_locations": [{"name": "cytoplasm"}]},
                biological_states=[{"name": "cyto state", "subcellular_location": "cytoplasm"}])
    side = [("ATP", "ADP"), ("ATP", "AMP", "diphosphate"), ("NADH", "NAD+", "H+"), ("ATP", "diphosphate"), ("CoA", "ADP"), ("NAD+", "NADH"), ("ATP", "AMP")]
    p["processes"]["reactions"] = [
        {"name": f"step {i}", "inputs": [f"c{i}", side[i - 1][0]], "outputs": [f"c{i + 1}", *side[i - 1][1:]], "biological_state": "cyto state",
         "enzymes": [{"entity": f"E{i}", "entity_type": "protein", "role": "catalyst"}]} for i in range(1, 8)]
    p["processes"]["interactions"] = [{"name": f"reg {i}", "left": "Reg", "right": f"E{i}", "interaction_type": "inhibits"} for i in range(1, 6)]
    return p


def test_selfcheck_and_layout_cover_both_regulation_views():
    dm, rep, svg, root = draw(_crowded())
    views = [g for g in root.iter(NS + "g") if "view-core" in cls(g) or "view-full" in cls(g)]
    assert len(views) == 2  # the toggle exists: two views to check
    s = diagram.selfcheck(dm, svg)
    assert not [f for f in s["failures"] if "overlap" in f], s["failures"]
    # the check itself sees an overlap in the view that is not shown first
    ET.register_namespace("", NS[1:-1])
    root2 = ET.fromstring(svg)
    f2 = next(g for g in root2.iter(NS + "g") if "view-full" in cls(g))
    b2 = [g.find(NS + "rect") for g in f2.iter(NS + "g") if "n" in cls(g) and g.get("data-ent") and g.find(NS + "rect") is not None]
    b2[1].set("x", b2[0].get("x"))
    b2[1].set("y", b2[0].get("y"))
    broken = ET.tostring(root2, encoding="unicode")
    assert any("overlap" in f and f.startswith("full") for f in diagram.selfcheck(dm, broken)["failures"])


def test_snapping_a_stub_into_its_neighbour_is_undone_and_a_clean_drawing_is_not_touched():
    from t2pw.vision.diagram import render as R
    main, stub = R.Node(("a",), "compound", "2,3-DHB acid"), R.Node(("b",), "compound", "AMP")
    stub.make_side("atp")
    main.x, main.y, stub.x = 105.0, 105.0, 105.0
    stub.y = 105.0 + main.h / 2 + stub.h / 2 - 2  # the stub is 2 px into the main drawing
    assert R._hit(main, stub)
    R.unoverlap([main, stub])
    assert not R._hit(main, stub) and (main.x, main.y) == (105.0, 105.0) and stub.y > 105.0  # only the stub moved, away from it, by one cell
    y = stub.y
    R.unoverlap([main, stub])
    assert stub.y == y  # nothing overlaps: nothing moves


def test_two_stubs_of_neighbouring_steps_that_overlap_are_pulled_apart():
    """OQ-50m3: the slots of two neighbouring steps can be wider than the step spacing, so two stubs overlap side by side (diphosphate / NADH)."""
    from t2pw.vision.diagram import render as R
    a, b = R.Node(("a",), "compound", "diphosphate"), R.Node(("b",), "compound", "NADH")
    a.make_side("ppi")
    b.make_side("nad")
    a.x, a.y, b.y = 555.0, 155.0, 155.0
    b.x = a.x + (a.w + b.w) / 2 - 8  # 8 px into the neighbour
    assert R._hit(a, b)
    R.unoverlap([a, b])
    assert not R._hit(a, b) and a.x == 555.0 and (a.y, b.y) == (155.0, 155.0) and b.x > a.x + (a.w + b.w) / 2 - 8  # the later stub slid sideways, the other stayed


def test_enterobactin_hides_regulation_without_overlap():
    """The showcase drawing whose hidden-regulation view had three stubs 2 px into their neighbours (bands, anatomical order)."""
    import json
    from pathlib import Path
    import pytest
    f = Path("C:/t/vis-pw12-work/show/d1203/enterobactin/pwml_ir.json")
    if not f.is_file():
        pytest.skip("the enterobactin showcase IR is not on this machine")
    ir = json.loads(f.read_text(encoding="utf-8"))
    svg = diagram.render_svg(ir)
    assert not [x for x in diagram.selfcheck(ir, svg)["failures"] if "overlap" in x]


# PAPER_ONLY keeps db-added rows, and the drawing still says they are added -------------------------------------------------------
def test_paper_only_view_still_marks_the_database_additions():
    from t2pw.vision.payload import build_big_payload
    from t2pw.vision.view import PAPER_ONLY, view
    p = payload()
    r = rx(p)
    r.update(outputs=["beta", "diphosphate"])
    r["completion"] = {"source": "rhea", "rhea_id": "RHEA:9", "participants": [
        {"side": "output", "name": "diphosphate", "slot": 1, "name_at_anchoring": "diphosphate", "added": True}]}
    r["provenance_lineage"] = [{"stage": "paper_extraction", "origin": "paper_stated", "support": "direct", "paper_explicit": "explicit", "reason": "stated",
                                "review_required": False, "uncertainty": "", "sources": [{"source_id": "PMC1", "source_type": "paper", "uri": "", "locator": ""}]}]
    kept = view(build_big_payload(p), PAPER_ONLY)
    assert "diphosphate" in [c["name"] for c in kept["entities"]["compounds"]]  # the view keeps the added row: the stage put it in the outputs
    dm, rep = from_payload(kept, "x")
    root = ET.fromstring(diagram.render_svg(dm))
    added = [g for g in groups(root, "n") if g.get("data-add")]
    assert len(added) == 1 and "added from Rhea" in legend_text(root)  # the view keeps the row (the stage put it in outputs); the drawing labels it


def test_selfcheck_names_a_drawing_by_the_first_line_of_its_hover_text():
    import importlib
    S = importlib.import_module("t2pw.vision.diagram.selfcheck")
    g = ET.fromstring(f'<g xmlns="{NS[1:-1]}" data-p="x"><title>glutamine synthetase\none protein: Solo\nEC 6.3.1.2</title></g>')
    assert S._name(g) == "glutamine synthetase"
    assert S._name(ET.fromstring(f'<g xmlns="{NS[1:-1]}" data-p="R3"/>')) == "R3"
