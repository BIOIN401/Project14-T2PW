"""Job 42: the test-set scorer's name, currency, chain and co-product rules, on literal steps (pure functions, no mocks)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
from score import gold_steps, loose_name, score  # noqa: E402


def run(*steps):
    """steps: (inputs, outputs) as name lists; a name that repeats is the same compound."""
    names = sorted({n for i, o in steps for n in i + o})
    cid = {n: f"c{k}" for k, n in enumerate(names)}
    return {"compounds": [{"id": cid[n], "name": n} for n in names],
            "reactions": [{"id": f"r{k}", "inputs": [{"ref": cid[n]} for n in i], "outputs": [{"ref": cid[n]} for n in o]}
                          for k, (i, o) in enumerate(steps)]}


def gold(*steps):
    return {"steps": [{"inputs": i, "outputs": o} for i, o in steps]}


def test_loose_names():
    assert loose_name("tetracosahexaenoic acid (24:6 n-3)") == loose_name("Tetracosahexaenoic acid")
    assert loose_name("alpha-D-Glucose 6-phosphate") == loose_name("Glucose 6-phosphate")
    assert loose_name("7,9,9'-tricis-Neurosporene") == loose_name("Neurosporene")
    assert loose_name("Cis-8,11,14,17-Eicosatetraenoic acid") == loose_name("eicosatetraenoic acid (ETA, 20:4 n-3)")
    assert loose_name("dcAdoMet") == loose_name("S-Adenosylmethioninamine")
    assert loose_name("alpha-carotene") != loose_name("beta-carotene")  # alpha/beta alone is a different compound
    assert loose_name("trans-2-enoyl-CoA") != loose_name("enoyl-CoA")  # the locant after cis/trans stays


def test_loose_only_when_exact_misses():
    g = gold((["Glucose 1-phosphate"], ["Glucose 6-phosphate"]))
    res = score(run((["D-Glucose 1-phosphate"], ["alpha-D-Glucose 6-phosphate"])), g)
    assert res["found"] == 1 and res["found_how"] == {"0": "loose"} and res["extra_steps"] == 0
    assert score(run((["Glucose 1-phosphate"], ["Glucose 6-phosphate"])), g)["found_how"] == {"0": "exact"}


def test_gdp_gtp_are_currency():
    g = gold((["Dephospho-CoA", "ATP"], ["CoA", "ADP"]))
    assert score(run((["Dephospho-CoA", "ATP", "GTP"], ["CoA", "ADP", "GDP"])), g)["found"] == 1


def test_chain_through_private_intermediate():
    g = gold((["FPP"], ["Squalene"]), (["A"], ["B"]))
    two = run((["FPP"], ["Presqualene"]), (["Presqualene"], ["Squalene"]))
    res = score(two, g)
    assert res["found_how"] == {"0": "chain"} and res["extra_steps"] == 0
    # the intermediate is a step of the gold: no chain
    g2 = gold((["FPP"], ["Squalene"]), (["Presqualene"], ["X"]))
    assert score(two, g2)["found"] == 0


def test_co_product_alone_is_not_a_match():
    # formaldehyde leaves 3 steps and joins none: it is not a main compound
    g = gold(*[([f"Xan{k}"], [f"Met{k}", "Formaldehyde"]) for k in range(3)])
    assert score(run((["Xan0"], ["Other", "Formaldehyde"])), g)["found"] == 0
    assert score(run((["Xan0"], ["Met0", "Formaldehyde"])), g)["found"] == 1
    # a side that has nothing but the repeated molecule keeps it
    g2 = gold(*[([f"Xan{k}"], ["Formaldehyde"]) for k in range(3)])
    assert score(run((["Xan1"], ["Formaldehyde"])), g2)["found"] == 1


def test_made_or_used_elsewhere_is_main():
    # paraxanthine is made by step 0, so it stays a main input of the three steps that use it
    g = gold((["Caffeine"], ["Paraxanthine"]), *[(["Paraxanthine", f"Z{k}"], [f"P{k}"]) for k in range(3)])
    assert len(gold_steps(g)[1][0]) == 2
    assert score(run((["Paraxanthine"], ["P0"])), g)["found"] == 1


def test_ipp_is_not_the_main_input():
    g = gold((["GGPP", "Isopentenyl pyrophosphate"], ["Solanesyl-PP"]))
    assert score(run((["GPP", "Isopentenyl pyrophosphate"], ["Solanesyl-PP"])), g)["found"] == 0
    assert score(run((["GGPP", "Isopentenyl pyrophosphate"], ["Solanesyl-PP"])), g)["found"] == 1
