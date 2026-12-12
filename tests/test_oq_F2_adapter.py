"""F2 adapter: the counter reads F1's quote gate (payload["quote_gate"], rows marked unsourced) and OQ-50's basis "not_stated".
Small hand-built fixtures, no live run. OQ-50 is not in this branch's tree, so the field is read defensively: SBML ``t2pw:placeBasis``
(the form OQ-50's exporter writes), a payload row's ``basis`` / ``place_basis``, and the compartment name "location not stated"."""
import copy
import json

from t2pw.vision.checks import source_count as S

PAPER = ("Aa is made from water in a long sentence that the paper really states. Dd is also made in another sentence that the paper "
         "states clearly. The reaction converts aa to bb by a rule in this paper. cytoplasm is where it happens.")
CORE = "http://www.sbml.org/sbml/level3/version2/core"
Q_AA = "Aa is made from water in a long sentence that the paper really states"
Q_DD = "Dd is also made in another sentence that the paper states clearly"
Q_OTHER = "a sentence that only another paper contains, never this one"


def _lin(origin, sources=()):
    return {"stage": "x", "origin": origin, "support": "direct", "sources": list(sources)}


def _h(q):  # F1's quote_hash
    import hashlib
    return hashlib.sha256(q.strip().encode("utf-8")).hexdigest()[:16]


def _rec(row, quote, action):
    return {"element": row, "row": "entities.compounds[0]", "path": "entities.compounds[0]", "quote_hash": _h(quote), "action": action,
            "reason": "quote not found in source" if action == "dropped" else "cites another paper", "quote": quote, "leaves_unsourced": []}


def _payload(with_gate=True):
    p = {
        "entities": {"compounds": [
            {"name": "aa", "evidence": Q_AA, "provenance_lineage": [_lin("paper_stated")]},                       # control: verified quote
            {"name": "bb", "unsourced": True, "unsourced_reason": "a quote of this element failed the quote gate (F1) and no database record "
                                                                  "and no verified quote stands behind it",
             "provenance_lineage": [_lin("paper_stated")]},                                                       # F1 marked it
            {"name": "cc", "chebi_id": "15377", "unsourced": True, "unsourced_reason": "gate says so"},         # marked although it has an id
            {"name": "dd", "evidence": Q_DD, "provenance_lineage": [_lin("paper_stated")]},                       # quote IS in the paper, but dropped
            {"name": "ee", "evidence": Q_OTHER, "provenance_lineage": [_lin("rag_literature", [{"source_id": "99999", "source_type": "pmid"}])]},
            {"name": "ff", "chebi_id": "15378", "evidence": Q_OTHER, "provenance_lineage": [_lin("rag_literature", [{"source_id": "99999", "source_type": "pmid"}])]},
            {"name": "gg", "chebi_id": "15379", "evidence": Q_AA, "basis": "not_stated"},                          # OQ-50: stated nowhere
        ]},
        "processes": {"reactions": [{"name": "aa to bb", "inputs": ["aa"], "outputs": ["bb"], "completion": {"rhea_id": "RHEA:12345"}}], "transports": []},
        "biological_states": [],
        "final_payload_pathway": {"pmid": {"value": "424242"}},
    }
    p["entities"]["subcellular_locations"] = [{"name": "cytoplasm", "evidence": Q_AA}]
    if with_gate:
        p["quote_gate"] = [_rec("dd", Q_DD, "dropped"), _rec("bb", "a quote that was cut", "dropped"), _rec("ee", Q_OTHER, "not_checked"),
                           _rec("ff", Q_OTHER, "not_checked")]
        p["quote_gate_summary"] = {"checked": True, "found": 2, "dropped": 2, "not_checked": 2, "unsourced_elements": 2}
    return p


def _sbml(place="not_stated"):
    names = ["aa", "bb", "cc", "dd", "ee", "ff", "gg"]
    sp = "".join('<species id="s_%d" name="%s" compartment="c_cyt"><annotation><t2pw:info><t2pw:entity entityId="e_%d" kind="compound" label="paper"/>'
                 '</t2pw:info></annotation></species>' % (i, n, i) for i, n in enumerate(names, 1))
    pb = '<t2pw:placeBasis basis="%s">no place</t2pw:placeBasis>' % place if place else ""
    rx = ('<reaction id="r_1" name="aa to bb" reversible="false"><annotation><t2pw:info>%s</t2pw:info></annotation>'
          '<listOfReactants><speciesReference species="s_1"/></listOfReactants><listOfProducts><speciesReference species="s_2"/></listOfProducts></reaction>' % pb)
    return ('<?xml version="1.0"?><sbml xmlns="%s" xmlns:t2pw="urn:t2pw:clean-model:1" level="3" version="2"><model id="m"><listOfCompartments>'
            '<compartment id="c_cyt" name="cytoplasm"/><compartment id="c_location_not_stated" name="location not stated"/></listOfCompartments>'
            '<listOfSpecies>%s</listOfSpecies><listOfReactions>%s</listOfReactions></model></sbml>' % (CORE, sp, rx))


def _count(payload, sbml=None):
    return S.count_pathway("toy", payload, sbml or _sbml(), {}, S.PaperText(PAPER, "paper"), {})


def _el(p, name):
    return next(e for e in p["elements"] if e["name"] == name)


def test_gate_marked_row_is_unsourced_with_its_reason_even_with_an_id():
    p = _count(_payload())
    bb, cc = _el(p, "bb"), _el(p, "cc")
    assert not bb["sourced"] and bb["tier"] == 6 and bb["unsourced_by_gate"] and "quote gate (F1)" in bb["reason"]
    assert not cc["sourced"] and cc["reason"] == "gate says so"          # the id on the row does not rescue a marked row
    assert {"bb", "cc"} <= {u["name"] for u in p["unsourced"]} and p["unsourced_by_gate"] == 2


def test_a_dropped_quote_is_never_a_source_even_if_the_text_is_still_on_the_row():
    p = _count(_payload())
    dd = _el(p, "dd")
    assert S.quote_status(Q_DD, S.PaperText(PAPER, "paper")) == "verbatim"  # the counter alone would accept it
    assert not dd["sourced"] and dd["dropped_quote_ignored"] and "dd" in {u["name"] for u in p["unsourced"]}
    # the same row without the gate record is sourced by that quote (old payload)
    q = _payload()
    q.pop("quote_gate")
    assert _el(_count(q), "dd")["sourced"]


def test_not_checked_quote_is_not_verified_not_sourced_and_not_unsourced():
    p = _count(_payload())
    ee, ff = _el(p, "ee"), _el(p, "ff")
    assert not ee["sourced"] and ee["not_verified"] and ee["tier"] == 6 and ee["reason"].startswith("not verified")
    assert "ee" not in {u["name"] for u in p["unsourced"]} and [u["name"] for u in p["not_verified"]] == ["ee"]
    assert ff["sourced"] and not ff.get("not_verified") and ff["tier"] == 2   # another source (ChEBI) stands: sourced as before
    assert p["not_verified_count"] == 1 and p["quote_gate"] == {"present": True, "dropped": 2, "not_checked": 2, "checked": True}
    assert p["elements_by_kind"]["species"]["not_verified"] == 1


def test_not_stated_is_a_visible_open_gap_tier_6_never_sourced_never_hidden():
    p = _count(_payload())
    gg = _el(p, "gg")
    assert not gg["sourced"] and gg["not_stated"] and gg["tier"] == 6 and gg["reason"] == "not_stated: visible open gap"   # its ChEBI id and quote do not count
    loc = _el(p, "location not stated")                                     # the compartment OQ-50's SBML (and drawing) name "location not stated"
    assert loc["not_stated"] and not loc["sourced"] and loc["reason"] == "not_stated: visible open gap"
    names = {u["name"] for u in p["unsourced"]}
    assert "gg" not in names and "location not stated" not in names         # reported in its own list, not hidden in the unsourced one
    assert {u["name"] for u in p["not_stated"]} == {"gg", "location not stated"} and p["not_stated_count"] == 2
    step = _el(p, "aa to bb")                                               # a step placed nowhere: its own source (Rhea) is judged as usual, the place is the gap
    assert step["sourced"] and step["place_not_stated"] and p["steps_place_not_stated"] == 1
    assert "place_not_stated" not in _el(_count(_payload(), _sbml(place="stated")), "aa to bb")


def test_old_payload_without_quote_gate_keeps_the_old_numbers():
    new = _payload(with_gate=False)
    for r in new["entities"]["compounds"]:
        for k in ("unsourced", "unsourced_reason", "basis"):
            r.pop(k, None)
    p = _count(new, _sbml(place=None))
    assert p["quote_gate"]["present"] is False and p["not_verified_count"] == p["unsourced_by_gate"] == p["steps_place_not_stated"] == 0
    assert _el(p, "aa")["sourced"] and _el(p, "dd")["sourced"] and _el(p, "gg")["sourced"] and _el(p, "cc")["tier"] == 2
    assert not _el(p, "bb")["sourced"] and not _el(p, "ee")["sourced"] and p["unsourced_count"] == 2       # bb (no source), ee (quote not in paper)
    assert p["not_stated_count"] == 1 and _el(p, "location not stated")["not_stated"]   # the SBML compartment of that name: a labelled gap, found by name
    # and on payloads that already shipped, the report summary keeps its shape and A2 stays about unsourced elements
    rep = S.summarise({"toy": p}, "toy")
    assert rep["criteria"]["A2"]["unsourced"] == 2 and rep["criteria"]["A2"]["pass"] is False
    assert "| toy |" in S.markdown({**rep, "pathways": {"toy": p}})


def test_summary_and_markdown_carry_the_new_columns():
    p = _count(_payload())
    rep = S.summarise({"toy": p}, "toy")
    t = rep["totals"]
    assert (t["not_verified_count"], t["not_stated_count"], t["unsourced_by_gate"], t["quote_gate_dropped"], t["quote_gate_not_checked"]) == (1, 2, 2, 2, 2)
    md = S.markdown({**rep, "pathways": {"toy": p}})
    assert "not verified | not_stated" in md and "not_stated: visible open gap" in md and json.dumps(rep)  # serialisable
    assert copy.deepcopy(rep) == rep
