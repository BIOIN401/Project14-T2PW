"""OQ-70b: the drawing and the SBML agree on the regulators a signed link puts on a step.

Found by the kit on the train branch (irinotecan 36 -> 47, urea cycle 1 -> 5 drawing_vs_sbml errors):
1. the checker read a modifier written from a link as a step regulator the drawing lacks, but the drawing draws the link regulator -> enzyme;
2. the regulator's species sat where the data placed the molecule (a gap-resolution default), the drawing draws the link's end in the link's
   own state (default state when it states none);
3. 'N-acetylglutamate activates CPS1' was written on a step where CPS1 is only an inferred catalyst, which the paper does not say.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

from t2pw.clean_model import build_from_payload
from t2pw.clean_model.export import sbml as X
from t2pw.vision import diagram
from t2pw.vision.checks import output_checks as OC
from t2pw.vision.drawing_model import from_payload

SB = "{%s}" % X.SBML_NS
TW = "{%s}" % X.T2PW_NS


def enz(name, prov="extracted", role="catalyst"):
    return {"entity": name, "entity_type": "protein", "role": role, "provenance": prov, "evidence": "e"}


def payload():
    return {
        "biological_states": [{"name": "cyto", "species": "Escherichia coli", "subcellular_location": "cytoplasm"},
                              {"name": "peri", "species": "Escherichia coli", "subcellular_location": "periplasm"}],
        "entities": {"species": [{"name": "Escherichia coli", "taxonomy_id": "562"}],
                     "subcellular_locations": [{"name": "cytoplasm"}, {"name": "periplasm"}],
                     "compounds": [{"name": "A"}, {"name": "B"}, {"name": "C"}, {"name": "Drug"}, {"name": "Drug two"}],
                     "proteins": [{"name": n, "provenance": "extracted"} for n in ("EnzX", "EnzY")],
                     "protein_complexes": [], "nucleic_acids": []},
        "processes": {"reactions": [], "transports": [], "interactions": []}}


def rx(name, ins, outs, enzymes):
    return {"name": name, "inputs": list(ins), "outputs": list(outs), "biological_state": "cyto", "evidence": "q " + name, "enzymes": enzymes}


def link(src, dst, rel="inhibits", **kw):
    return dict({"entity_1": src, "entity_2": dst, "relationship": rel, "evidence": "q", "provenance": "extracted"}, **kw)


def sbml_of(p, layout=None):
    return X.sbml_text(build_from_payload(p, {}), layout=layout)


def doc(p):
    return ET.fromstring(sbml_of(p).encode("utf-8"))


def species_places(root, name):
    comps = {c.get("id"): c.get("name") for c in root.iter(SB + "compartment")}
    return sorted(comps[s.get("compartment")] for s in root.iter(SB + "species") if s.get("name") == name)


def mod_names(root, step):
    names = {s.get("id"): s.get("name") for s in root.iter(SB + "species")}
    r = next(r for r in root.iter(SB + "reaction") if r.get("name") == step)
    return sorted((names[m.get("species")], m.get("sboTerm")) for m in r.iter(SB + "modifierSpeciesReference"))


def errs(fs):
    return [f for f in fs if f["severity"] == "error"]


def test_a_regulator_sits_where_the_drawing_draws_the_end_of_its_link():
    """Irinotecan: the four drugs had one data placement, a gap-resolution default ('cell'); the drawing draws them in the default state ('liver')."""
    p = payload()
    p["processes"]["reactions"] = [rx("r1", ["A"], ["B"], [enz("EnzX")])]
    p["processes"]["interactions"] = [link("Drug", "EnzX"), link("Drug two", "EnzX", biological_state="peri")]
    p["element_locations"] = {"compound_locations": [{"compound": "Drug", "biological_state": "peri"}]}  # the data places the first drug elsewhere
    root = doc(p)
    assert species_places(root, "Drug") == ["periplasm"]  # the link states none: OQ-50 draws its end where the data places the molecule (old: the default state, cytoplasm)
    assert species_places(root, "Drug two") == ["periplasm"]  # the link's own state
    assert [m for m in mod_names(root, "r1") if m[0].startswith("Drug")] == [("Drug", "SBO:0000020"), ("Drug two", "SBO:0000020")]


def test_a_regulator_is_not_written_on_a_step_where_its_target_is_only_an_inferred_catalyst():
    """Urea cycle: 'NAG activates CPS1' was written on the OTC step, where CPS1 is an inferred catalyst (0.9, 'key enzymes such as CPS1 and OTC')."""
    p = payload()
    p["processes"]["reactions"] = [rx("rInf", ["A"], ["B"], [enz("EnzX", prov="inferred")]), rx("rPap", ["B"], ["C"], [enz("EnzX")])]
    p["processes"]["interactions"] = [link("Drug", "EnzX")]
    root = doc(p)
    assert [m for m in mod_names(root, "rInf") if m[0] == "Drug"] == []
    assert [m for m in mod_names(root, "rPap") if m[0] == "Drug"] == [("Drug", "SBO:0000020")]
    ix = next(root.iter(TW + "interaction"))
    assert ix.get("modifierOn") == "r_2"


def test_a_link_whose_target_is_only_an_inferred_catalyst_says_why_it_is_not_on_a_step():
    p = payload()
    p["processes"]["reactions"] = [rx("rInf", ["A"], ["B"], [enz("EnzX", prov="inferred")])]
    p["processes"]["interactions"] = [link("Drug", "EnzX")]
    ix = next(doc(p).iter(TW + "interaction"))
    assert ix.get("modifierOn") is None and "inferred catalyst" in ix.get("annotationOnlyBecause")


def drawn(p):
    dm, _ = from_payload(p, "t")
    return dm, diagram.drawing_geometry(dm)


def link_world():
    p = payload()
    p["processes"]["reactions"] = [rx("r1", ["A"], ["B"], [enz("EnzX")]), rx("r2", ["B"], ["C"], [enz("EnzY")])]
    p["processes"]["interactions"] = [link("Drug", "EnzX")]
    return p


def test_the_checker_reads_a_link_written_as_a_modifier_as_the_link_the_drawing_draws():
    """Before: 'regulator Drug is a regulator in the SBML (r_1) but absent in the drawing' (the drawing draws Drug -| EnzX, not Drug onto the step)."""
    p = link_world()
    dm, geometry = drawn(p)
    assert ("Drug", "SBO:0000020") in mod_names(doc(p), "r1")  # the SBML does carry it as a modifier
    assert errs(OC.drawing_vs_sbml(dm, p, geometry, sbml_of(p))) == []


def test_the_checker_still_fails_a_link_the_drawing_does_not_draw():
    """The SBML says Drug inhibits r_1 through EnzX; a drawing with no such link must be a failure, not a pass."""
    p = link_world()
    bare = link_world()
    bare["processes"]["interactions"] = []
    dm, geometry = drawn(bare)
    found = errs(OC.drawing_vs_sbml(dm, bare, geometry, sbml_of(p)))
    assert any("written in the SBML" in f["detail"] and "no such link" in f["detail"] and "Drug" in f["detail"] for f in found), found


def test_the_checker_fails_a_link_modifier_on_a_step_the_target_does_not_catalyse_in_the_drawing():
    """The drawing has the link, but the SBML hangs the modifier on a step whose drawn catalyst is another enzyme."""
    p = link_world()
    dm, geometry = drawn(p)
    text = sbml_of(p)
    root = ET.fromstring(text.encode("utf-8"))
    r1 = next(r for r in root.iter(SB + "reaction") if r.get("id") == "r_1")
    r2 = next(r for r in root.iter(SB + "reaction") if r.get("id") == "r_2")
    mod = next(m for m in r1.iter(SB + "modifierSpeciesReference") if m.find(".//" + TW + "regulation") is not None)
    r1.find(SB + "listOfModifiers").remove(mod)
    r2.find(SB + "listOfModifiers").append(mod)
    ET.register_namespace("", X.SBML_NS)
    found = errs(OC.drawing_vs_sbml(dm, p, geometry, ET.tostring(root, encoding="unicode")))
    assert any("Drug" in f["detail"] and "no such link" in f["detail"] for f in found), found


# ---- review 1 of OQ-70b (probes: scratch/oq/OQ-70b/review/probes.py) -------------------------------------------------------------------------

import copy  # noqa: E402

from t2pw.vision.checks.validate import validate_sbml  # noqa: E402

ET.register_namespace("", X.SBML_NS)


def world(reactions, links, **extra):
    p = payload()
    p["processes"]["reactions"], p["processes"]["interactions"] = reactions, links
    p.update(extra)
    return p


TWO = [rx("r1", ["A"], ["B"], [enz("EnzX")]), rx("r2", ["B"], ["C"], [enz("EnzY")])]


def check(p, text):
    dm, _ = from_payload(p, "t")
    return errs(OC.drawing_vs_sbml(dm, p, diagram.drawing_geometry(dm), text))


def mutate(text, fn):
    root = ET.fromstring(text.encode("utf-8"))
    fn(root)
    return ET.tostring(root, encoding="unicode")


def rid(root, i):
    return next(x for x in root.iter(SB + "reaction") if x.get("id") == i)


def lmod(root, i, term=None):
    return next(m for m in rid(root, i).iter(SB + "modifierSpeciesReference")
                if m.find(".//" + TW + "regulation") is not None and (term is None or m.get("sboTerm") == term))


def test_b1_a_link_modifier_with_the_wrong_sign_is_an_error():
    """The annotation row says inhibition; the reference a model reader uses (sboTerm) says stimulator. Before: 0 errors."""
    p = world(TWO, [link("Drug", "EnzX")])
    t = sbml_of(p)
    assert check(p, t) == []
    assert check(p, mutate(t, lambda r: lmod(r, "r_1").set("sboTerm", "SBO:0000459")))


def test_b1_removing_a_link_modifier_is_an_error():
    """S1 as well: the drawn link whose target is a drawn, stated catalyst of the step needs its modifier."""
    p = world(TWO, [link("Drug", "EnzX")])
    t = sbml_of(p)
    found = check(p, mutate(t, lambda r: rid(r, "r_1").find(SB + "listOfModifiers").remove(lmod(r, "r_1"))))
    assert any("has no such modifier" in f["detail"] and "Drug" in f["detail"] for f in found), found


def test_b1_a_modifier_on_the_other_species_of_a_molecule_with_two_places_is_an_error():
    p = world([rx("r1", ["A"], ["B"], [enz("EnzX")]), rx("r2", ["Drug"], ["C"], [enz("EnzY")]), dict(rx("r3", ["Drug"], ["C"], [enz("EnzY")]), biological_state="peri")],
              [link("Drug", "EnzX")])
    t = sbml_of(p)
    assert check(p, t) == []

    def f(r):
        comps = {c.get("id"): c.get("name") for c in r.iter(SB + "compartment")}
        lmod(r, "r_1").set("species", next(s.get("id") for s in r.iter(SB + "species") if s.get("name") == "Drug" and comps[s.get("compartment")] == "periplasm"))
    assert check(p, mutate(t, f))


def test_b1_an_unlabelled_extra_reference_of_the_regulator_is_an_error():
    p = world(TWO, [link("Drug", "EnzX")])
    t = sbml_of(p)

    def f(r):
        m = copy.deepcopy(lmod(r, "r_1"))
        m.set("sboTerm", "SBO:0000459")
        for a in list(m):
            m.remove(a)
        rid(r, "r_1").find(SB + "listOfModifiers").append(m)
    assert check(p, mutate(t, f))


def test_b1_one_of_two_links_between_a_pair_missing_is_an_error():
    p = world(TWO, [link("Drug", "EnzX"), link("Drug", "EnzX", "activates")])
    t = sbml_of(p)
    assert check(p, t) == []
    found = check(p, mutate(t, lambda r: rid(r, "r_1").find(SB + "listOfModifiers").remove(lmod(r, "r_1", "SBO:0000459"))))
    assert any("has no such modifier" in f["detail"] for f in found), found


def test_s2_a_molecule_that_is_a_stated_step_activator_and_a_link_inhibitor_is_no_false_alarm():
    p = world([dict(rx("r1", ["A"], ["B"], [enz("EnzX")]), modifiers=[enz("Drug", role="activator")]), TWO[1]], [link("Drug", "EnzX")])
    t = sbml_of(p)
    assert sorted(m for m in mod_names(ET.fromstring(t.encode("utf-8")), "r1") if m[0] == "Drug") == [("Drug", "SBO:0000020"), ("Drug", "SBO:0000459")]
    assert check(p, t) == []


def test_s3_the_step_a_link_is_not_written_on_is_named():
    p = world([rx("rInf", ["A"], ["B"], [enz("EnzX", prov="inferred")]), rx("rPap", ["B"], ["C"], [enz("EnzX")])], [link("Drug", "EnzX")])
    ix = next(doc(p).iter(TW + "interaction"))
    assert ix.get("modifierOn") == "r_2" and ix.get("notOn") == "r_1" and "inferred catalyst" in ix.get("notOnBecause")


def test_s3_the_notes_say_where_the_modifier_is_written():
    root = doc(world([rx("r", ["A"], ["B"], [enz("EnzX")])], [link("Drug", "EnzX")]))
    texts = ["".join(n.itertext()) for n in root.iter(SB + "notes")] + [n.get("note") or "" for n in root.iter(TW + "interactions")]
    said = [t for t in texts if "a signed link whose target catalyses" in t]
    assert len(said) == 2 and all("where the paper states that catalyst" in t for t in said)


def test_s4_a_target_that_is_a_transporter_and_an_inferred_catalyst_gets_the_inferred_reason():
    p = world([rx("r1", ["A"], ["B"], [enz("EnzX", prov="inferred")])], [link("Drug", "EnzX")])
    p["processes"]["transports"] = [{"name": "A export", "cargo": "A", "from_biological_state": "cyto", "to_biological_state": "peri",
                                     "transporters": [enz("EnzX", role="transporter")], "evidence": "q"}]
    ix = next(doc(p).iter(TW + "interaction"))
    assert "inferred catalyst" in ix.get("annotationOnlyBecause") and "of no reaction" not in ix.get("annotationOnlyBecause")


def test_s5_a_drawn_regulator_whose_link_is_written_nowhere_still_has_its_species_in_the_drawn_place():
    """The regulator and the link are drawn; a participant that is drawn is never missing from the SBML. No modifier reference, libSBML 0 errors."""
    p = world([rx("r1", ["A"], ["B"], [enz("EnzX", prov="inferred")])], [link("Drug", "EnzX")])
    t = sbml_of(p)
    root = ET.fromstring(t.encode("utf-8"))
    assert species_places(root, "Drug") == ["location not stated"]  # OQ-50: a link end the data places nowhere is drawn in the not-stated box (old: the default state)
    assert [m for m in mod_names(root, "r1") if m[0] == "Drug"] == []
    ix = next(root.iter(TW + "interaction"))
    assert ix.get("modifierOn") is None and "inferred catalyst" in ix.get("annotationOnlyBecause")
    assert validate_sbml(t.encode("utf-8"))["n_errors"] == 0
    assert check(p, t) == []  # no "drawn but has no SBML species", and no omission demanded for an inferred catalyst


def test_n4_a_database_catalyst_with_a_non_paper_lineage_is_not_dropped_as_inferred():
    c = dict(enz("EnzX", prov="database"), provenance_lineage=[{"origin": "db_lookup"}])
    root = doc(world([rx("r1", ["A"], ["B"], [c])], [link("Drug", "EnzX")]))
    assert ("Drug", "SBO:0000020") in mod_names(root, "r1")


def test_r2s1_a_molecule_that_is_a_stated_step_inhibitor_and_inhibits_the_enzyme_by_a_link_is_no_false_alarm():
    for role, rel in (("inhibitor", "inhibits"), ("activator", "activates")):
        p = world([dict(rx("r1", ["A"], ["B"], [enz("EnzX")]), modifiers=[enz("Drug", role=role)]), TWO[1]], [link("Drug", "EnzX", rel)])
        assert check(p, sbml_of(p)) == [], role


def test_r2s2_a_reason_the_drawing_contradicts_does_not_excuse_a_missing_modifier():
    """The rows say 'only an inferred catalyst' but the drawing shows EnzX as a stated catalyst: only an unsigned link is annotation only."""
    p = world(TWO, [link("Drug", "EnzX")])

    def f(r):
        rid(r, "r_1").find(SB + "listOfModifiers").remove(lmod(r, "r_1"))
        for x in r.iter(TW + "interaction"):
            x.set("annotationOnlyBecause", "the target is only an inferred catalyst of these reactions")
    found = check(p, mutate(sbml_of(p), f))
    assert any("has no such modifier" in x["detail"] for x in found), found
