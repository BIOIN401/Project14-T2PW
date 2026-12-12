"""OQ-50 round 5 S2: a link end drawn nowhere takes the pathway's place, whatever the row order.

alone() returned "not stated" before it read the pathway default, so the same payload gave a different place for the same end depending on
whether the other end happened to be drawn in a step first.
"""
from __future__ import annotations

import itertools

from test_oq_50_one_model import _payload

from t2pw.vision import drawing_model as D
from t2pw.vision import locations as L

CTX = {"default_biological_state": {"name": "cytosol", "evidence": "all in the cytosol unless stated"}}


def _p(compounds, links):
    return _payload(compounds=compounds, context=CTX,
                    reactions=[{"name": "r", "inputs": ["A"], "outputs": ["B"], "biological_state": "mito"}],
                    interactions=links)


def _ends(p):
    return sorted((ix["left"]["name"], ix["right"]["name"], ix["left_place"].name, ix["left_place"].basis, ix["right_place"].name) for ix in D.resolve_model(p).interactions)


def test_an_end_drawn_nowhere_takes_the_pathways_place_not_not_stated():
    ix = D.resolve_model(_p(["A", "B", "X"], [{"name": "X inhibits A", "left": "X", "right": "A", "type": "inhibition"}])).interactions[0]
    assert ix["left_place"].name == "cytosol" and ix["left_place"].basis == L.PATHWAY
    assert ix["right_place"].name == "mitochondrion"  # the end drawn in a step keeps its step's place


def test_the_ends_do_not_depend_on_the_order_of_the_rows():
    links = [{"name": "X inhibits A", "left": "X", "right": "A", "type": "inhibition"},
             {"name": "A activates Y", "left": "A", "right": "Y", "type": "activation"}]
    seen = set()
    for cs in itertools.permutations(["A", "B", "X", "Y"]):
        for ls in itertools.permutations(links):
            seen.add(tuple(_ends(_p(list(cs), list(ls)))))
    assert len(seen) == 1
