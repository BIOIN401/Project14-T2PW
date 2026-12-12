"""OQ-41: the consolidation stage (``t2pw.service.final_payload_reactions.consolidate_reactions``), offline, hand-made payloads.

One test per brief item (1 to 8), plus "nothing leaves without a record", idempotence, the no-anchor path, "never raises", the switch
and the registration. No network (no fetcher, an empty in-memory cache), no LLM. A ChEBI id on a compound row stands for the molecule
(ChEBI cannot be asked, so the row's id is kept as the payload has it); a molecule without an id is the same as another only by name.
"""
from __future__ import annotations

import copy

import pytest

from t2pw.clean_model.fill.cache import Cache
from t2pw.service import final_payload_reactions as R
from t2pw.service import final_payload_stages as ST

TODAY = "2026-12-10"


@pytest.fixture(autouse=True)
def _switches(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")  # off in code, on in the kit and server environment
    monkeypatch.delenv(R.SWITCH, raising=False)  # anchoring off: the anchors in these tests are written by hand


def ctx(**kw):
    return {"fetcher": None, "cache": Cache(folder=None), "today": TODAY, "chat_fn": None, "offline": True, "state": None, "organism": "", **kw}


def state(name, loc, cell_type=None):
    s = {"name": name, "species": "Homo sapiens", "subcellular_location": loc}
    if cell_type:
        s["cell_type"] = cell_type
    return s


STATES = [state("cytosol state", "cytosol"), state("cytosolic state", "cytosol"), state("matrix state", "mitochondrial matrix"),
          state("hepatocyte cytosol", "cytosol", "hepatocytes"), state("cytosol", "cytosol")]
CHEBI = {"MolA": "1001", "MolB": "1002", "MolC": "1003", "MolD": "1004", "ATP": "30616", "ADP": "456216", "AMP": "456215"}


def cmp_(name, cid=None, *syn):
    c = {"name": name, "class": "compound", "synonyms": list(syn)}
    if cid:
        c.update(chebi_id=cid, mapped_ids={"chebi": cid})
    return c


def prot(name, ec=None):
    return {"name": name, "class": "protein", **({"ec_numbers": [ec]} if ec else {})}


def rxn(name, ins, outs, enz=(), st="cytosol state", ev=None, **kw):
    r = {"name": name, "inputs": list(ins), "outputs": list(outs), "enzymes": [{"entity": e} for e in enz], "biological_state": st,
         "evidence": ev if ev is not None else f"quote of {name}"}
    r["modifiers"] = copy.deepcopy(r["enzymes"])
    r.update(kw)
    return r


def anchor(rid, ins, outs, ec=None, orient="as_written", source="rhea"):
    """A ``completion`` as the OQ-40 stage writes it; ``ins`` / ``outs`` are (name, chebi digits)."""
    parts = [{"side": s, "name": n, "chebi_id": f"CHEBI:{c}", "stated_by_paper": True, "slot": i, "added": False, "name_at_anchoring": n}
             for s, lst in (("input", ins), ("output", outs)) for i, (n, c) in enumerate(lst)]
    return {"source": source, "rhea_id": rid, "orientation": orient, "ec": ec, "participants": parts, "paper_only": [], "balance": "balanced"}


def payload(reactions, transports=(), compounds=None, proteins=(), complexes=(), states=None, **kw):
    cs = compounds if compounds is not None else [cmp_(n, c) for n, c in CHEBI.items()]
    return {"biological_states": copy.deepcopy(states or STATES),
            "entities": {"compounds": cs, "proteins": list(proteins), "protein_complexes": list(complexes)},
            "processes": {"reactions": list(reactions), "transports": list(transports)},
            "reaction_order": [r["name"] for r in reactions], **kw}


def names(p):
    return [r["name"] for r in p["processes"]["reactions"]]


def accounted(before, p, rep):
    """The brief's rule: every row that left has a report entry AND a quarantine record with its whole original row and a reason."""
    gone = len(before["processes"]["reactions"]) - len(p["processes"]["reactions"])
    entries = rep["merged"] + rep["removed"]
    assert gone == len(entries)
    recs = [q for q in p.get("quarantined_locked_reactions") or [] if q.get("consolidation")]
    assert len(recs) == gone
    for e in entries:
        assert e["reason"] and e["why"] and "quote" in e
        rec = next(q for q in recs if q["reaction_name"] == e["reaction"])
        assert rec["reason"] == e["reason"] and rec["original_reaction"]["name"] == e["reaction"]
    for n in p["reaction_order"]:  # nothing in reaction_order names a row that is gone
        assert n in names(p)
    return recs


# ---- item 1: same anchor, same place -------------------------------------------------------------------------------------------

def two_anchored():
    comp = lambda: anchor("RHEA:1", [("MolA", "1001"), ("ATP", "30616")], [("MolB", "1002"), ("ADP", "456216")], ec="1.1.1.1")  # noqa: E731
    return payload([
        rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], st="cytosol state", ev="ENZ1 turns A into B", completion=comp(), locked_reaction_id="L1"),
        rxn("ENZ1 reaction (long specific name for A to B)", ["MolA", "ATP"], ["MolB", "ADP"], ["ENZ1"], st="cytosolic state", ev="A is converted to B by ENZ1, using ATP",
            completion=comp())],
        proteins=[prot("ENZ1", "1.1.1.1")])


def test_item1_same_anchor_same_place_is_one_step_with_every_quote_and_the_union_of_participants():
    p = two_anchored()
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1
    kept = p["processes"]["reactions"][0]
    assert kept["inputs"] == ["MolA", "ATP"] and kept["outputs"] == ["MolB", "ADP"]  # union, the paper's names, append only
    assert kept["completion"]["rhea_id"] == "RHEA:1" and kept["locked_reaction_id"] == "L1"
    assert [q["quote"] for q in kept["evidence_quotes"]] == ["ENZ1 turns A into B", "A is converted to B by ENZ1, using ATP"]
    assert kept["name"] == "ENZ1 reaction (long specific name for A to B)"  # the most specific copy's name
    assert kept["consolidated_from"] == ["A to B"]
    assert rep["merged"][0]["item"] == 1 and rep["merged"][0]["equal_by"] == "anchor" and rep["merged"][0]["into"] == kept["name"]
    recs = accounted(before, p, rep)
    assert recs[0]["reason"] == "duplicate_locked_reaction" and recs[0]["action"] == "merged_into_reaction" and "locked_reaction_id" not in recs[0]  # the existing merge's shape: the id only when the removed copy had one
    assert recs[0]["merged_into"]["locked_reaction_id"] == "L1" and recs[0]["merged_into"]["reaction_name"] == kept["name"]
    assert p["reaction_order"] == [kept["name"]]  # the references follow the name
    assert p[R.CONSOLIDATION_FIELD]["merged"][0]["reaction"] == "ENZ1 reaction (long specific name for A to B)"  # the copy that was written into the kept row


def test_item1_a_different_place_or_a_different_anchor_is_not_one_step():
    p = two_anchored()
    p["processes"]["reactions"][1]["biological_state"] = "matrix state"
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2 and not rep["merged"]
    p = two_anchored()
    p["processes"]["reactions"][1]["completion"]["rhea_id"] = "RHEA:2"
    p["processes"]["reactions"][1]["inputs"] = ["MolC"]
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2


def test_the_place_is_the_registrys_not_the_state_name():
    """"hepatocytes" and "hepatocyte" are one cell type, "cytosol state" and "cytosolic state" one place; a state with a cell type is another place
    than one without (OQ-50 has not merged them: the pair is reported, not merged)."""
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], st="hepatocyte cytosol"), rxn("A to B again", ["MolA"], ["MolB"], ["ENZ1"], st="cytosol")], proteins=[prot("ENZ1")])
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2  # a cell type on one side only
    assert [(e["a"], e["b"]) for e in rep["pending_state_merge"]] == [("A to B", "A to B again")]
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], st="hepatocyte cytosol"), rxn("A to B again", ["MolA"], ["MolB"], ["ENZ1"], st="hepatocyte cytosol")], proteins=[prot("ENZ1")])
    p["biological_states"].append(state("hepatocyte cytosol state", "cytosol", "hepatocyte"))
    p["processes"]["reactions"][1]["biological_state"] = "hepatocyte cytosol state"
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1


def test_a_placeholder_state_is_the_generic_whole_cell_place_as_the_registry_reads_it():
    """"__auto_state__" (location "cell") is one place with another state whose location is just "cell", and no other place than that."""
    states = STATES + [state("__auto_state__", "cell"), state("extracellular", "cell")]
    one = lambda st: payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], st="__auto_state__"), rxn("A to B too", ["MolA"], ["MolB"], ["ENZ1"], st=st)], states=states, proteins=[prot("ENZ1")])  # noqa: E731
    p = one("cytosol state")
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2
    p = one("extracellular")
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1


# ---- item 2: not anchored, same chemistry, same place ---------------------------------------------------------------------------

def test_item2_unanchored_copies_with_the_same_main_participants_are_one_step():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], ev="ENZ1 makes B from A"), rxn("BioX reaction", ["MolA", "ATP"], ["MolB"], ["ENZ1"], ev="ENZ1 (A synthase)")],
                proteins=[prot("ENZ1")])
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1 and p["processes"]["reactions"][0]["inputs"] == ["MolA", "ATP"]
    assert rep["merged"][0]["item"] == 2 and rep["merged"][0]["equal_by"] == "mains"
    accounted(before, p, rep)


def test_item2_different_mains_or_a_missing_side_are_not_one_step():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"]), rxn("A to C", ["MolA"], ["MolC"], ["ENZ1"]), rxn("empty", ["ATP"], ["ADP"], ["ENZ1"])], proteins=[prot("ENZ1")])
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 3


def test_item2_a_catalysed_and_an_uncatalysed_copy_stay_apart_as_the_existing_merge_has_it():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"]), rxn("A to B spontaneously", ["MolA"], ["MolB"], [])], proteins=[prot("ENZ1")])
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2


def test_item2_two_spellings_of_one_molecule_that_share_a_compound_row_are_the_same():
    cs = [cmp_("pelargonic acid", "1001", "pelarogonic acid"), cmp_("MolB", "1002")]
    cs[0]["synonyms"] = ["pelarogonic acid"]
    p = payload([rxn("one", ["pelargonic acid"], ["MolB"], ["ENZ1"]), rxn("two", ["pelarogonic acid"], ["MolB"], ["ENZ1"])], compounds=cs, proteins=[prot("ENZ1")])
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1


def test_item2_a_copy_that_states_reversible_and_one_that_says_nothing_are_one_reversible_step_but_true_against_false_is_not():
    # final_payload_merge keys its duplicate signature on str(reversible), so these two survive it as two rows
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], ev="ENZ1 makes B from A"),
                 rxn("A to B again", ["MolA"], ["MolB"], ["ENZ1"], ev="ENZ1 interconverts A and B", reversible=True, direction="<>")], proteins=[prot("ENZ1")])
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1
    r = p["processes"]["reactions"][0]
    assert (r["reversible"], r["direction"]) == (True, "<>") and len(r["evidence_quotes"]) == 2  # the one step states what a copy states
    accounted(before, p, rep)
    q = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], reversible=False), rxn("A to B again", ["MolA"], ["MolB"], ["ENZ1"], reversible=True)], proteins=[prot("ENZ1")])
    R.consolidate_reactions(q, ctx())
    assert len(q["processes"]["reactions"]) == 2  # the paper says both things: not ours to pick one


def test_the_pending_state_merge_report_lists_transports_too():
    states = STATES + [state("far matrix", "mitochondrial matrix", "hepatocytes")]
    p = payload([], transports=[tr("A import", frm="cytosol state", to="matrix state"), tr("A import b", frm="cytosol state", to="far matrix")], states=states)
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["transports"]) == 2 and any(x.get("kind") == "transport" and {x["a"], x["b"]} == {"A import", "A import b"} for x in rep["pending_state_merge"])


# ---- item 3: enzymes of a merged step ------------------------------------------------------------------------------------------

def test_item3_an_enzyme_no_copys_quote_names_stays_on_the_step_flagged_and_is_no_alternative_unless_of_the_same_class():
    """Product owner's ARG2 ruling, narrowed by review 2: an unnamed enzyme is never taken off the step (old: ENZ9, no quote, was dropped); it is
    flagged with its whole row kept, and marked an alternative ONLY if it is of the same EC class as a named one (test_oq_41_alternatives.py)."""
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], ev="ENZ1 turns A into B"), rxn("A to B (2)", ["MolA"], ["MolB"], ["ENZ1", "ENZ9"], ev="A becomes B"),
                 rxn("C to D", ["MolC"], ["MolD"], ["ENZ9"], ev="ENZ9 turns C into D")],
                proteins=[prot("ENZ1", "1.1.1.1"), prot("ENZ9", "4.2.1.9")])
    rep = R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert [a["entity"] for a in kept["enzymes"]] == ["ENZ1", "ENZ9"] and [a["entity"] for a in kept["modifiers"]] == ["ENZ1", "ENZ9"]
    assert not rep["enzymes"]["dropped"] and rep["enzymes"]["kept_unnamed"][0]["enzyme"] == "ENZ9"
    assert not any("alternative" in a or "alternative_group" in a for a in kept["enzymes"]) and "enzyme_alternatives" not in kept
    flag = next(f for f in kept["flags"] if f["flag"] == "enzyme_not_named_in_evidence")
    assert flag["enzyme"] == "ENZ9" and flag["kept_as"] == "enzyme"


def test_item3_an_enzyme_one_copys_quote_names_is_kept_even_if_the_other_copys_does_not():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], ev="ENZ1 turns A into B"), rxn("A to B (2)", ["MolA"], ["MolB"], ["ENZ2"], ev="ENZ2 makes B from A")], proteins=[prot("ENZ1"), prot("ENZ2")])
    R.consolidate_reactions(p, ctx())
    assert sorted(a["entity"] for a in p["processes"]["reactions"][0]["enzymes"]) == ["ENZ1", "ENZ2"]


def test_item3_a_slash_in_a_quote_names_both_enzymes():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["CYP3A4", "CYP3A5"], ev="A undergoes CYP3A4/5-mediated oxidation"), rxn("A to B (2)", ["MolA"], ["MolB"], ["CYP3A4"], ev="CYP3A4 oxidises A")],
                proteins=[prot("CYP3A4"), prot("CYP3A5")])
    rep = R.consolidate_reactions(p, ctx())
    assert sorted(a["entity"] for a in p["processes"]["reactions"][0]["enzymes"]) == ["CYP3A4", "CYP3A5"] and not rep["enzymes"]["dropped"]


def test_item3_enzymes_of_one_class_are_alternatives_and_others_are_not():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], ev="ENZ1 and ENZ2 make B from A, ENZ3 too"), rxn("A to B (2)", ["MolA"], ["MolB"], ["ENZ2", "ENZ3"], ev="ENZ2 or ENZ3")],
                proteins=[prot("ENZ1", "3.1.1.1"), prot("ENZ2", "3.1.1.2"), prot("ENZ3", "4.2.1.9")])
    rep = R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert [sorted(g) for g in kept["enzyme_alternatives"]] == [["ENZ1", "ENZ2"]]  # the kept step is the one with more actors: its order
    groups = {a["entity"]: a.get("alternative_group") for a in kept["enzymes"]}
    assert groups == {"ENZ1": 0, "ENZ2": 0, "ENZ3": None}
    assert [sorted(g) for g in rep["enzymes"]["alternatives"][0]["groups"]] == [["ENZ1", "ENZ2"]]


def test_item3_an_enzyme_whose_ec_differs_from_the_anchors_goes_to_flags_with_both_ecs():
    """CPS1 on the OTC step (the urea cycle run)."""
    comp = lambda: anchor("RHEA:5", [("MolA", "1001")], [("MolB", "1002")], ec="2.1.3.3")  # noqa: E731
    p = payload([rxn("OTC step", ["MolA"], ["MolB"], ["OTC"], ev="OTC turns A into B", completion=comp()),
                 rxn("OTC step 2", ["MolA"], ["MolB"], ["OTC", "CPS1"], st="cytosolic state", ev="OTC and CPS1 turn A into B", completion=comp())],
                proteins=[prot("OTC", "2.1.3.3"), prot("CPS1", "6.3.4.16")])
    rep = R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert [a["entity"] for a in kept["enzymes"]] == ["OTC"] and [a["entity"] for a in kept["modifiers"]] == ["OTC"]
    assert {"flag": "enzyme_mismatch", "enzyme": "CPS1", "enzyme_ec": "6.3.4.16", "anchor_ec": "2.1.3.3", "rhea_id": "RHEA:5", "actor": {"entity": "CPS1"}} in kept["flags"]
    assert rep["enzymes"]["mismatch"][0]["enzyme"] == "CPS1"


def test_item3_is_for_merged_steps_only():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1", "ENZ9"], ev="ENZ1 turns A into B")], proteins=[prot("ENZ1"), prot("ENZ9")])
    R.consolidate_reactions(p, ctx())
    assert [a["entity"] for a in p["processes"]["reactions"][0]["enzymes"]] == ["ENZ1", "ENZ9"] and "flags" not in p["processes"]["reactions"][0]


# ---- item 6: a participant the anchor lacks -------------------------------------------------------------------------------------

def test_item6_a_participant_of_one_copy_that_the_anchor_lacks_goes_to_flags_not_to_the_outputs():
    comp = anchor("RHEA:9", [("MolA", "1001"), ("ATP", "30616")], [("MolB", "1002"), ("ADP", "456216")], ec="1.1.1.1")
    p = payload([rxn("A to B", ["MolA", "ATP"], ["MolB", "ADP"], ["ENZ1"], ev="ENZ1 turns A into B", completion=comp),
                 rxn("A to B (AMP copy)", ["MolA", "ATP"], ["MolB", "ADP", "AMP"], ["ENZ1"], ev="ENZ1 gives B, ADP and AMP", completion=None)],
                proteins=[prot("ENZ1", "1.1.1.1")])
    del p["processes"]["reactions"][1]["completion"]
    rep = R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert kept["outputs"] == ["MolB", "ADP"]
    assert kept["flags"][0]["flag"] == "participant_not_in_anchor" and kept["flags"][0]["name"] == "AMP" and kept["flags"][0]["rhea_id"] == "RHEA:9"
    assert rep["participants_flagged"][0]["name"] == "AMP"


def test_item6_two_copies_stating_it_keep_it_and_an_unanchored_step_keeps_the_union():
    comp = anchor("RHEA:9", [("MolA", "1001")], [("MolB", "1002")], ec="1.1.1.1")
    p = payload([rxn("one", ["MolA"], ["MolB"], ["ENZ1"], completion=comp), rxn("two", ["MolA"], ["MolB", "AMP"], ["ENZ1"]), rxn("three", ["MolA"], ["MolB", "AMP"], ["ENZ1"])], proteins=[prot("ENZ1", "1.1.1.1")])
    R.consolidate_reactions(p, ctx())
    assert p["processes"]["reactions"][0]["outputs"] == ["MolB", "AMP"]
    p = payload([rxn("one", ["MolA"], ["MolB", "ADP"], ["ENZ1"]), rxn("two", ["MolA"], ["MolB", "AMP"], ["ENZ1"])], proteins=[prot("ENZ1")])
    R.consolidate_reactions(p, ctx())
    assert p["processes"]["reactions"][0]["outputs"] == ["MolB", "ADP", "AMP"]


# ---- item 4: a lumped step ------------------------------------------------------------------------------------------------------

def chain(place_l="cytosol state", place_parts="cytosol state"):
    return payload([
        rxn("A to C (lumped)", ["MolA"], ["MolC"], ["ENZ1", "ENZ2"], st=place_l, ev="ENZ1 and ENZ2 convert A into C"),
        rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], st=place_parts, ev="ENZ1 converts A into B"),
        rxn("B to C", ["MolB"], ["MolC"], ["ENZ2"], st=place_parts, ev="ENZ2 converts B into C")], proteins=[prot("ENZ1"), prot("ENZ2")])


def test_item4_a_lumped_step_is_replaced_by_its_parts_when_they_are_in_the_same_place():
    p = chain()
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert names(p) == ["A to B", "B to C"]
    assert rep["removed"][0]["reason"] == "consolidated_lumped_step" and rep["removed"][0]["parts"] == ["A to B", "B to C"] and rep["removed"][0]["through"] == ["MolB"]
    recs = accounted(before, p, rep)
    assert recs[0]["action"] == "removed" and "merged_into" not in recs[0]
    assert p["reaction_order"] == ["A to B", "B to C"]


def test_item4_parts_in_a_state_that_has_not_merged_keep_the_lump_and_flag_it():
    p = chain(place_l="hepatocyte cytosol", place_parts="cytosol")
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 3
    lump = p["processes"]["reactions"][0]
    assert lump["flags"][0]["flag"] == "lumped_step_parts_in_other_state" and lump["review_reasons"]
    assert rep["flagged"][0]["parts"] == ["A to B", "B to C"]


def test_item4_a_lump_whose_enzymes_are_not_the_parts_is_kept_and_flagged_and_a_lump_without_parts_is_left_alone():
    p = chain()
    p["processes"]["reactions"][0]["enzymes"] = [{"entity": "ENZ7"}]
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 3 and p["processes"]["reactions"][0]["flags"][0]["flag"] == "lumped_step_enzymes_not_in_parts" and rep["flagged"]
    p = chain()
    del p["processes"]["reactions"][2]
    p["reaction_order"].pop()
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2 and not rep["removed"] and not rep["flagged"]


def test_item4_a_cycle_is_no_lump():
    """arginine -> citrulline, citrulline -> arginine + fumarate: "arginine -> fumarate" is not their sum."""
    cs = [cmp_("arginine", "1001"), cmp_("citrulline", "1002"), cmp_("fumarate", "1003")]
    p = payload([rxn("arg to fum", ["arginine"], ["fumarate"], ["ENZ1"], ev="ENZ1 gives fumarate"),
                 rxn("arg to cit", ["arginine"], ["citrulline"], ["ENZ1"], ev="ENZ1 makes citrulline"),
                 rxn("cit to arg + fum", ["citrulline"], ["arginine", "fumarate"], ["ENZ1"], ev="ENZ1 makes arginine and fumarate")], compounds=cs, proteins=[prot("ENZ1")])
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 3


# ---- item 5: a variant that contradicts its enzyme's reaction ------------------------------------------------------------------------

def contra(place_x="cytosol state", place_y="cytosol state", anchored=True):
    comp = anchor("RHEA:24020", [("MolA", "1001")], [("MolB", "1002"), ("MolC", "1003")], ec="4.3.2.1") if anchored else None
    y = rxn("A to B + C (correct)", ["MolA"], ["MolB", "MolC"], ["ASL"], st=place_y, ev="ASL splits A into B and C", **({"completion": comp} if comp else {}))
    x = rxn("B to C (variant)", ["MolB"], ["MolC"], ["ASL"], st=place_x, ev="ASL converts B into C")
    return payload([x, y], proteins=[prot("ASL", "4.3.2.1")])


def test_item5_a_variant_with_both_molecules_on_one_side_of_its_enzymes_anchor_is_removed():
    p = contra()
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert names(p) == ["A to B + C (correct)"]
    e = rep["removed"][0]
    assert (e["item"], e["reason"], e["correct_copy"], e["rhea_id"], e["basis"]) == (5, "contradicts_enzyme_anchor", "A to B + C (correct)", "RHEA:24020", "anchor")
    accounted(before, p, rep)


def test_item5_the_correct_copy_in_a_state_that_has_not_merged_keeps_the_variant_flagged():
    p = contra(place_x="hepatocyte cytosol")
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2
    x = p["processes"]["reactions"][0]
    assert x["flags"][0]["flag"] == "contradicts_enzyme_anchor_other_state" and x["flags"][0]["correct_copy"] == "A to B + C (correct)" and rep["flagged"][0]["item"] == 5


def test_item5_no_anchor_means_nothing_is_removed():
    p = contra(anchored=False)
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2 and not rep["removed"] and not rep["flagged"]


def test_item5_a_step_that_fits_the_anchor_is_never_a_variant():
    p = contra()
    p["processes"]["reactions"][0]["inputs"], p["processes"]["reactions"][0]["outputs"] = ["MolA"], ["MolB"]  # A to B: the substrate and ONE product
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2


# ---- item 7: transports -------------------------------------------------------------------------------------------------------------

# item 5b: the enzyme's own Rhea record (no anchor on any step). Answers: tests/data/oq40/recorded.json (real ChEBI entries) plus ONE synthetic Rhea
# answer for the made-up accession Q00001 ("heptanedioate = 6-carboxyhexanoyl-CoA + dethiobiotin": chemistry nonsense, the mechanism only).

class _Fake:
    refused = 0
    circuit_open = False

    def __init__(self):
        from t2pw.clean_model.fill import sources as S
        from t2pw.clean_model.fill.cache import request_key
        from pathlib import Path
        import json
        part = lambda n, c: f'<span class="participant"><span class="stoichiometry"> </span><a data-molid="chebi:{c}">{n}</a><span class="location"> </span></span>'  # noqa: E731
        html = part("heptanedioate", 36165) + " = " + part("6-carboxyhexanoyl-CoA", 57360) + " + " + part("dethiobiotin", 42280)
        rec = {"count": 1, "results": [{"id": "99999", "equation": "heptanedioate = 6-carboxyhexanoyl-CoA + dethiobiotin", "status": "approved", "htmlequation": html,
                                        "comment": "", "balanced": True, "transport": False}]}
        data = json.loads((Path(__file__).parent / "data" / "oq40" / "recorded.json").read_text(encoding="utf-8"))
        self.map = {request_key("json", e["url"], e["params"] or None): e["value"] for e in data}
        self.map[request_key("json", S.RHEA, {"query": "uniprot:Q00001", "format": "json"})] = rec

    def get_json(self, url, params=None):
        from t2pw.clean_model.fill.cache import request_key
        from t2pw.clean_model.fill.http import FetchError
        k = request_key("json", url, params)
        if k not in self.map:
            raise FetchError(f"not recorded: {url} {params}")
        return copy.deepcopy(self.map[k])

    get_text = get_json


def enzyme_record_payload(substrate="pimelic acid"):
    cs = [cmp_("pimelic acid", "30531", "Pimelate"), cmp_("pimeloyl-CoA", "15504", "6-Carboxyhexanoyl-CoA"), cmp_("dethiobiotin", "42280"), cmp_("mystery acid")]
    x = rxn("pimeloyl-CoA to dethiobiotin (variant)", ["pimeloyl-CoA"], ["dethiobiotin"], ["ENZX"], ev="ENZX converts pimeloyl-CoA into dethiobiotin")
    y = rxn("ENZX splits the substrate", [substrate], ["pimeloyl-CoA", "dethiobiotin"], ["ENZX"], ev="ENZX splits the substrate into pimeloyl-CoA and dethiobiotin")
    return payload([x, y], compounds=cs, proteins=[{"name": "ENZX", "uniprot": "Q00001", "mapped_ids": {"uniprot": "Q00001"}}])


def test_item5b_a_variant_that_contradicts_its_enzymes_own_rhea_record_is_removed_when_a_correct_copy_stands(monkeypatch):
    monkeypatch.setenv(R.SWITCH, "1")
    for substrate in ("pimelic acid", "mystery acid"):  # the second: a substrate ChEBI cannot place on the record; the copy still states both mains on one side
        p = enzyme_record_payload(substrate)
        before = copy.deepcopy(p)
        rep = R.consolidate_reactions(p, ctx(fetcher=_Fake()))
        assert names(p) == ["ENZX splits the substrate"], (substrate, rep.get("removed"), rep.get("flagged"))
        e = rep["removed"][0]
        assert (e["item"], e["reason"], e["basis"], e["rhea_id"], e["correct_copy"]) == (5, "contradicts_enzyme_anchor", "enzyme_record", "RHEA:99999", "ENZX splits the substrate")
        accounted(before, p, rep)


def test_the_anchoring_that_runs_again_after_a_change_is_in_the_report(monkeypatch):
    monkeypatch.setenv(R.SWITCH, "1")
    rep = R.consolidate_reactions(enzyme_record_payload(), ctx(fetcher=_Fake()))
    assert rep["rounds"] >= 2 and rep["anchoring_rounds"] and all("participants_added" in r for r in rep["anchoring_rounds"])
    monkeypatch.delenv(R.SWITCH)
    rep = R.consolidate_reactions(two_anchored(), ctx())  # anchoring off: nothing to run again, no entry
    assert "anchoring_rounds" not in rep


def test_item5b_without_a_correct_copy_the_variant_stays_flagged(monkeypatch):
    monkeypatch.setenv(R.SWITCH, "1")
    p = enzyme_record_payload()
    del p["processes"]["reactions"][1]
    p["reaction_order"].pop()
    rep = R.consolidate_reactions(p, ctx(fetcher=_Fake()))
    assert len(p["processes"]["reactions"]) == 1 and not rep["removed"]
    assert p["processes"]["reactions"][0]["flags"][0]["flag"] == "contradicts_enzyme_record" and rep["flagged"][0]["rhea_id"] == "RHEA:99999"


def tr(name, cargo="MolA", frm="cytosol state", to="matrix state", transporters=(), ev=None):
    return {"name": name, "cargo": cargo, "from_biological_state": frm, "to_biological_state": to, "transporters": [{"entity": t} for t in transporters],
            "elements_with_states": [{"element": cargo, "side": "left", "biological_state": frm}, {"element": cargo, "side": "right", "biological_state": to}],
            "evidence": ev if ev is not None else f"quote of {name}"}


def test_item7_transports_with_the_same_cargo_and_places_are_one_with_the_union_of_transporters():
    p = payload([], transports=[tr("A import", transporters=["T1"]), tr("A import by T2", transporters=["T2"], frm="cytosolic state"), tr("B import", cargo="MolB"),
                                tr("A export", frm="matrix state", to="cytosol state")])
    rep = R.consolidate_reactions(p, ctx())
    ts = p["processes"]["transports"]
    assert [t["name"] for t in ts] == ["A import", "B import", "A export"]  # the name of the copy whose states the kept row has (not "A import by T2", written for cytosolic state)
    assert (ts[0]["from_biological_state"], ts[0]["to_biological_state"]) == ("cytosol state", "matrix state")
    assert sorted(x["entity"] for x in ts[0]["transporters"]) == ["T1", "T2"]
    assert len(ts[0]["elements_with_states"]) == 3 and [q["quote"] for q in ts[0]["evidence_quotes"]] == ["quote of A import", "quote of A import by T2"]
    assert rep["transports_merged"][0]["reason"] == "same cargo, from-place and to-place" and rep["transports_merged"][0]["original"]["cargo"] == "MolA"
    assert p[R.CONSOLIDATION_FIELD]["transports_merged"][0]["transport"] == "A import by T2"


def test_item7_a_transport_out_of_a_placeholder_and_one_out_of_a_whole_cell_state_are_one():
    """The biotin run: 'extracellular' (location "cell") -> intracellular, and '__auto_state__' -> intracellular, both BioY."""
    states = STATES + [state("__auto_state__", "cell"), state("extracellular", "cell")]
    p = payload([], transports=[tr("A import", frm="extracellular", to="cytosol state"), tr("A uptake", frm="__auto_state__", to="cytosolic state")], states=states)
    R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["transports"]) == 1


# ---- item 8: a step stated in both directions ---------------------------------------------------------------------------------------

def both(ev_a="ENZ1 makes B from A", ev_b="ENZ1 makes A from B", **kw_b):
    return payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"], ev=ev_a), rxn("B to A", ["MolB"], ["MolA"], ["ENZ1"], ev=ev_b, **kw_b)], proteins=[prot("ENZ1")])


def test_item8_a_step_the_paper_states_reversible_is_one_reversible_step():
    p = both(ev_b="ENZ1 catalyzes the bidirectional conversion between A and B")
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 1
    r = p["processes"]["reactions"][0]
    assert (r["direction"], r["reversible"]) == ("<>", True) and r["reversible_basis"].startswith("evidence quote")
    assert (r["inputs"], r["outputs"]) == (["MolA"], ["MolB"]) and len(r["evidence_quotes"]) == 2
    accounted(before, p, rep)


def test_item8_reversibility_from_the_paper_text():
    p = both()
    rep = R.consolidate_reactions(p, ctx(paper_text="The reaction is reversible. MolA and MolB interconvert freely. ENZ1 converts MolA to MolB, and the reverse, in the cell."))
    assert len(p["processes"]["reactions"]) == 1 and p["processes"]["reactions"][0]["reversible_basis"].startswith("paper sentence") and rep["merged"][0]["reversible_basis"]


def test_item8_not_stated_reversible_keeps_both_and_flags_both():
    p = both()
    rep = R.consolidate_reactions(p, ctx())
    assert len(p["processes"]["reactions"]) == 2 and not rep["merged"] and not rep["removed"]
    assert all(r["flags"][0]["flag"] == "stated_in_both_directions" and r["review_reasons"] for r in p["processes"]["reactions"])
    assert rep["flagged"][0]["flag"] == "stated_in_both_directions"


def test_item8_two_directions_stay_both_even_when_no_quote_backs_one_and_the_flag_says_which():
    checks = [{"kind": "reaction", "check": "evidence_names_no_participant"}]
    p = both(evidence_checks=checks)
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    assert names(p) == ["A to B", "B to A"] and not rep["removed"] and not rep["merged"]  # the brief: both stay, flagged for review
    assert [r["flags"][0].get("no_quote_backs_this_direction") for r in p["processes"]["reactions"]] == [None, "evidence_names_no_participant"]
    accounted(before, p, rep)


# ---- references ---------------------------------------------------------------------------------------------------------------------------

def refs(p, *names):
    """Every place of the payload that names a reaction, pointing at each of ``names`` (the merge's own pattern)."""
    p["withheld_reaction_actors"] = [{"reaction": n, "entity": "X"} for n in names]
    p["quarantined_proteins"] = [{"process": n, "entity": "X"} for n in names]
    p["final_payload_compartments"] = {"reactions": [{"reaction": n} for n in names]}
    p["final_payload_merge"] = {"reactions": [{"into": n} for n in names]}
    p["quarantined_locked_reactions"] = [{"reaction_name": "old", "merged_into": {"reaction_name": n}} for n in names]
    p["processes"]["reactions"][0].setdefault("evidence_checks", []).append({"kind": "other", "check": "x", "via": names[0]})
    return p


def where(p):
    """Everything ``refs`` wrote, as a list of the names it now points at."""
    return {"withheld": [e["reaction"] for e in p["withheld_reaction_actors"]], "proteins": [e["process"] for e in p["quarantined_proteins"]],
            "compartments": [e["reaction"] for e in p["final_payload_compartments"]["reactions"]], "merge": [e["into"] for e in p["final_payload_merge"]["reactions"]],
            "quarantine": [q["merged_into"]["reaction_name"] for q in p["quarantined_locked_reactions"] if "merged_into" in q and not q.get("consolidation")],
            "via": [c["via"] for r in p["processes"]["reactions"] for c in r.get("evidence_checks") or []]}


def test_every_reference_to_a_merged_row_follows_the_kept_row_and_the_compartment_list_loses_the_duplicate():
    p = refs(two_anchored(), "A to B", "ENZ1 reaction (long specific name for A to B)")
    R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]["name"]
    assert kept == "ENZ1 reaction (long specific name for A to B)"
    w = where(p)
    assert w["withheld"] == w["proteins"] == w["merge"] == w["quarantine"] == [kept, kept] and w["compartments"] == [kept] and w["via"] == [kept]


def test_a_via_list_of_an_evidence_check_follows_the_renames_too():
    """``final_payload_evidence.step_skips_intermediate`` writes ``via`` as a list of step names."""
    p = refs(two_anchored(), "A to B", "ENZ1 reaction (long specific name for A to B)")
    p["processes"]["reactions"][0]["evidence_checks"][0]["via"] = ["A to B", "ENZ1 reaction (long specific name for A to B)", "other step"]
    R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]["name"]
    assert [c["via"] for r in p["processes"]["reactions"] for c in r.get("evidence_checks") or []] == [[kept, kept, "other step"]]


def test_references_to_a_removed_row_go_to_the_row_that_stands_for_it():
    p = refs(chain(), "A to C (lumped)", "A to B")  # a lumped step: its parts take its place in a list, its first part in a single reference
    p["reaction_order"] = ["A to C (lumped)"]
    R.consolidate_reactions(p, ctx())
    w = where(p)
    assert w["withheld"] == w["proteins"] == ["A to B", "A to B"] and w["compartments"] == ["A to B"] and p["reaction_order"] == ["A to B", "B to C"]
    p = refs(contra(), "B to C (variant)")  # a contradicting variant: its correct copy
    R.consolidate_reactions(p, ctx())
    assert where(p)["withheld"] == ["A to B + C (correct)"]
    p = refs(both(), "B to A")  # both directions stay (item 8): a reference to either is left alone
    R.consolidate_reactions(p, ctx())
    assert [e["reaction"] for e in p["withheld_reaction_actors"]] == ["B to A"] and names(p) == ["A to B", "B to A"]


def test_a_name_a_surviving_row_still_carries_is_not_rewritten():
    p = chain()
    p["processes"]["reactions"][2]["name"] = "A to C (lumped)"  # the SECOND part carries the lump's name (the first is what a single reference would go to)
    p["withheld_reaction_actors"] = [{"reaction": "A to C (lumped)", "entity": "X"}]
    R.consolidate_reactions(p, ctx())
    assert p["withheld_reaction_actors"][0]["reaction"] == "A to C (lumped)"


# ---- the whole stage ---------------------------------------------------------------------------------------------------------------------

def test_idempotent_and_the_list_is_idempotent_with_the_stage_registered(monkeypatch):
    for make in (two_anchored, chain, contra, lambda: both(ev_b="reversible"), both, lambda: chain("hepatocyte cytosol", "cytosol"),
                 lambda: contra(place_x="hepatocyte cytosol"), lambda: refs(two_anchored(), "A to B")):  # flags, review reasons, references
        p = make()
        R.consolidate_reactions(p, ctx())
        once = copy.deepcopy(p)
        rep2 = R.consolidate_reactions(p, ctx())
        assert p == once and not rep2["merged"] and not rep2["removed"]
        assert ST.non_idempotent_stages(make(), ctx()) == []


def test_it_is_registered_after_the_anchoring():
    stage_names = [n for n, _ in ST.STAGES if not n.startswith("source_router_")]  # F3: the router's stages sit in the same list (ids before anchoring, fill and report after)
    assert stage_names[-2:] == ["reaction_anchoring", "reaction_consolidation"]
    p = chain()
    rep = ST.apply_output_stages(p, ctx())
    assert rep["reaction_consolidation"]["removed"][0]["reason"] == "consolidated_lumped_step" and names(p) == ["A to B", "B to C"]


@pytest.mark.parametrize("value", [None, "", "0", "false", "no", "off", "2"])
def test_the_stage_is_off_in_code_and_leaves_the_payload_alone(monkeypatch, value):
    """PLAN 9: OFF unless ``T2PW_CONSOLIDATION`` says yes (it changes the recorded-live-payload equivalence result)."""
    monkeypatch.delenv(R.CONSOLIDATION_SWITCH, raising=False)
    if value is not None:
        monkeypatch.setenv(R.CONSOLIDATION_SWITCH, value)
    p = chain()
    before = copy.deepcopy(p)
    assert R.consolidate_reactions(p, ctx()) == {"skipped": "switch_off", "switch": R.CONSOLIDATION_SWITCH} and p == before


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_the_switch_turns_it_on(monkeypatch, value):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, value)
    p = chain()
    assert "skipped" not in R.consolidate_reactions(p, ctx()) and len(p["processes"]["reactions"]) == 2


@pytest.mark.parametrize("bad", [{}, {"processes": None}, {"processes": {"reactions": None}}, {"processes": {"reactions": [None, 3, {}]}},
                                 {"processes": {"reactions": [{"name": "x", "inputs": None, "outputs": 5, "enzymes": "E"}]}},
                                 {"processes": {"reactions": [{"name": "x", "inputs": ["MolA"], "outputs": ["MolB"], "biological_state": 7}] * 2}},
                                 {"processes": {"reactions": [{"inputs": ["MolA"], "outputs": ["MolB"]}] * 2, "transports": [{"cargo": 3}, "x", None]}}])
def test_it_never_raises_on_odd_payloads(bad):
    p = copy.deepcopy(bad)
    rep = R.consolidate_reactions(p, ctx())
    assert isinstance(rep, dict) and "error" not in rep


def test_a_failure_restores_the_payload(monkeypatch):
    p = chain()
    before = copy.deepcopy(p)
    monkeypatch.setattr(R._Consol, "rewrite_references", lambda self: (_ for _ in ()).throw(RuntimeError("boom")))  # after the lump left the list
    rep = R.consolidate_reactions(p, ctx())
    assert rep == {"error": "RuntimeError: boom"} and p == before


def test_works_with_no_anchor_at_all():
    p = payload([rxn("A to B", ["MolA"], ["MolB"], ["ENZ1"]), rxn("A to B again", ["MolA"], ["MolB"], ["ENZ1"])], transports=[tr("t1"), tr("t2")], proteins=[prot("ENZ1")])
    rep = R.consolidate_reactions(p, ctx())
    assert (rep["reactions_before"], rep["reactions_after"], rep["transports_before"], rep["transports_after"]) == (2, 1, 2, 1)
    assert "completion" not in p["processes"]["reactions"][0]


# ---- review round: holes found by reading the code against the brief -----------------------------------------------------------------------

@pytest.mark.parametrize("ev", ["ENZ1 makes A from B irreversibly", "the conversion of B into A is irreversible", "B to A is not reversible",
                                "non-reversible conversion of B to A"])
def test_item8_a_quote_that_says_irreversible_is_not_a_reversibility_statement(ev):
    """"irreversible" contains "reversib": the words must not read it as the opposite of what it says."""
    p = both(ev_b=ev)
    rep = R.consolidate_reactions(p, ctx())
    assert names(p) == ["A to B", "B to A"] and not rep["merged"] and rep["flagged"][0]["flag"] == "stated_in_both_directions"


def test_item8_a_paper_sentence_that_says_irreversible_is_no_proof_either():
    p = both()
    R.consolidate_reactions(p, ctx(paper_text="The conversion of MolA to MolB by ENZ1 is irreversible, and MolB is not converted back to MolA."))
    assert len(p["processes"]["reactions"]) == 2


def two_anchored_with_stray(stray_first=True):
    """Two copies of one anchored step; the first (or the second) states "AMP", which its record lacks (``paper_only``)."""
    def comp(stray):
        c = anchor("RHEA:9", [("MolA", "1001"), ("ATP", "30616")], [("MolB", "1002"), ("ADP", "456216")], ec="1.1.1.1")
        if stray:  # outputs are [MolB, AMP, ADP]: AMP sits in slot 1, ADP moved to slot 2
            c["participants"][3]["slot"] = 2
            c["paper_only"] = [{"side": "output", "name_at_anchoring": "AMP", "slot": 1}]
        return c
    dirty = rxn("A to B (AMP copy)", ["MolA", "ATP"], ["MolB", "AMP", "ADP"], ["ENZ1"], ev="ENZ1 gives B, AMP and ADP", completion=comp(True))
    clean = rxn("A to B", ["MolA", "ATP"], ["MolB", "ADP"], ["ENZ1"], ev="ENZ1 gives B and ADP", completion=comp(False))
    return payload([dirty, clean] if stray_first else [clean, dirty], proteins=[prot("ENZ1", "1.1.1.1")])


@pytest.mark.parametrize("stray_first", [True, False])
def test_item6_the_copy_with_the_stray_participant_is_never_the_one_that_keeps_it(stray_first):
    p = two_anchored_with_stray(stray_first)
    rep = R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert kept["outputs"] == ["MolB", "ADP"] and [m["reaction"] for m in rep["merged"]] == ["A to B (AMP copy)"]  # the clean copy is the one kept, whichever comes first
    assert [f["name"] for f in kept["flags"] if f["flag"] == "participant_not_in_anchor"] == ["AMP"] and rep["participants_flagged"][0]["name"] == "AMP"
    assert kept["completion"]["paper_only"] == [] and [x["slot"] for x in kept["completion"]["participants"] if x["side"] == "output"] == [0, 1]


def test_item6_the_kept_copys_own_stray_participant_goes_to_flags_and_the_slots_close_up():
    """Only the anchored copy has the record (the clean copy is not anchored), so the anchored copy with the stray "AMP" is the kept one."""
    dirty = two_anchored_with_stray()["processes"]["reactions"][0]
    clean = rxn("A to B", ["MolA", "ATP"], ["MolB", "ADP"], ["ENZ1"], ev="ENZ1 gives B and ADP")
    p = payload([dirty, clean], proteins=[prot("ENZ1", "1.1.1.1")])
    before = copy.deepcopy(p)
    rep = R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert kept["name"].startswith("A to B") and kept["outputs"] == ["MolB", "ADP"]
    assert kept["flags"][0]["flag"] == "participant_not_in_anchor" and kept["flags"][0]["name"] == "AMP" and kept["flags"][0]["from_copy"] == "A to B (AMP copy)"
    assert kept["completion"]["paper_only"] == [] and [x["slot"] for x in kept["completion"]["participants"] if x["side"] == "output"] == [0, 1]
    accounted(before, p, rep)
    once = copy.deepcopy(p)
    R.consolidate_reactions(p, ctx())
    assert p == once


def test_item6_a_stray_participant_that_another_copy_also_states_is_kept():
    dirty = two_anchored_with_stray()["processes"]["reactions"][0]
    other = rxn("A to B again", ["MolA", "ATP"], ["MolB", "AMP"], ["ENZ1"], ev="ENZ1 gives B and AMP")
    p = payload([dirty, other], proteins=[prot("ENZ1", "1.1.1.1")])
    R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]
    assert kept["outputs"] == ["MolB", "AMP", "ADP"] and not kept.get("flags") and kept["completion"]["paper_only"]


def test_a_single_anchored_copy_keeps_its_stray_participant_nothing_was_merged():
    p = payload([two_anchored_with_stray()["processes"]["reactions"][0]], proteins=[prot("ENZ1", "1.1.1.1")])
    before = copy.deepcopy(p)
    R.consolidate_reactions(p, ctx())
    assert p == before


def test_the_notes_of_the_existing_merge_follow_a_renamed_step():
    p = two_anchored()
    p["final_payload_merge"] = {"deferred": [{"kind": "reaction", "reaction": "A to B", "row": 0, "reason": "empty_side"}],
                                "flagged": [{"reaction": "A to B", "row": 0, "reason": "same_step_with_and_without_enzyme"}]}
    R.consolidate_reactions(p, ctx())
    kept = p["processes"]["reactions"][0]["name"]
    assert p["final_payload_merge"]["deferred"][0]["reaction"] == kept and p["final_payload_merge"]["flagged"][0]["reaction"] == kept
