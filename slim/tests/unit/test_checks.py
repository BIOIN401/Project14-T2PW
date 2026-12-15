"""Checks only flag: no element, id or step changes, ever."""
import json

from sample import FakeFetcher, make

from t2pw_slim.checks.run import run_checks
from t2pw_slim.model import Compound


def _shape(pw):
    d = pw.to_dict()
    for k in ("checks", "notes", "run"):
        d.pop(k)
    return json.dumps(d, sort_keys=True)


def test_checks_change_no_element():
    pw = make()
    pw.compounds.append(Compound(id="c3", name="fatty acids", chebi="CHEBI:1"))  # shared id + class term
    before = _shape(pw)
    counts = run_checks(pw, FakeFetcher(), {"PMID:1": "A makes B by enzyme A in the cytosol."})
    assert _shape(pw) == before
    assert counts["flag"] > 0
    names = {c.name for c in pw.checks}
    assert {"shared_id", "class_term", "transport_sides", "gaps", "name_in_text"} <= names


def test_shared_id_and_transport_flag_details():
    pw = make()
    pw.compounds.append(Compound(id="c3", name="Z", chebi="CHEBI:1"))
    run_checks(pw, FakeFetcher(), {})
    shared = [c for c in pw.checks if c.name == "shared_id"]
    assert {c.about for c in shared} == {"c1", "c3"}
    t = [c for c in pw.checks if c.name == "transport_sides"][0]
    assert t.verdict == "flag" and "side is missing" in t.detail


def test_chebi_unreachable_is_unknown_not_crash():
    from t2pw_slim.lookup.http import FetchError
    pw = make()
    run_checks(pw, FakeFetcher({"chebi": FetchError("down")}), {})
    v = [c for c in pw.checks if c.name == "chebi_agrees" and c.about == "c1"][-1]
    assert v.verdict in ("unknown", "flag")


def test_rhea_checks_read_stored_match():
    pw = make()
    pw.run["rhea_matches"] = {"r1": {"rhea_id": "RHEA:1", "equation": "A = B", "orientation": "forward",
                                     "balanced": True, "query": "ec:1.1.1.1"}}
    run_checks(pw, FakeFetcher(), {})
    got = {c.name: c.verdict for c in pw.checks if c.about == "r1" and c.name.startswith("rhea_")}
    assert got == {"rhea_fit": "pass", "rhea_balance": "pass", "rhea_direction": "pass", "rhea_enzyme": "pass"}
