"""OQ-50 round 5 S1: the output check that a transporter the payload locates in one place is written there.

drawing_vs_sbml maps a transporter's place to "*" and drops transporter-only species, so the round-4 head put enterobactin TonB (inner
membrane) in the extracellular space and the kit still reported 0 for it. transporter_places reads the payload and the SBML only.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

from test_oq_50_b1_transporter_place import _p

from t2pw.clean_model.export import sbml as X
from t2pw.clean_model import build_from_payload
from t2pw.vision.checks import output_checks as O


def _text(p):
    return X.sbml_text(build_from_payload(copy.deepcopy(p), {}))


def _move_t(text, to_name):
    """The same SBML with species T written in the compartment named ``to_name``."""
    root = ET.fromstring(text.encode("utf-8"))
    ns = "{" + root.tag[1:root.tag.index("}")] + "}"
    cid = next(c.get("id") for c in root.iter(ns + "compartment") if c.get("name") == to_name)
    for s in root.iter(ns + "species"):
        if s.get("name") == "T":
            s.set("compartment", cid)
    return ET.tostring(root, encoding="unicode")


def test_a_transporter_written_where_the_payload_locates_it_gives_no_finding():
    p = _p(["mito"])
    assert O.transporter_places(p, _text(p)) == []


def test_a_transporter_written_elsewhere_is_an_error():
    p = _p(["mito"])
    f = O.transporter_places(p, _move_t(_text(p), "cytosol"))
    assert [(x["check"], x["severity"]) for x in f] == [("invariants:transporter_place", "error")]
    assert "'mitochondrion'" in f[0]["detail"] and "'cytosol'" in f[0]["detail"]


def test_a_transporter_the_payload_locates_in_two_places_is_not_checked():
    p = _p(["mito", "cytosol"])
    assert O.transporter_places(p, _text(p)) == []
