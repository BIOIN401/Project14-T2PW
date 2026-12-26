"""Job 42: the test-set scorer's name, currency, chain and co-product rules, on literal steps (pure functions, no mocks)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
from score import classify, gold_steps, loose_name, score  # noqa: E402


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
    assert loose_name("tetracosahexaenoic acid (24:6 n-3)") != loose_name("tetracosahexaenoic acid (24:6 n-6)")  # the n-x label stays
    assert loose_name("Tetracosapentaenoic acid (24:5n-3)", True) == loose_name("Tetracosapentaenoic acid")  # gold side drops it
    assert loose_name("alpha-D-Glucose 6-phosphate") == loose_name("Glucose 6-phosphate")
    assert loose_name("7,9,9'-tricis-Neurosporene") == loose_name("Neurosporene")
    assert loose_name("Cis-8,11,14,17-Eicosatetraenoic acid") != loose_name("all-cis-5,8,11,14-eicosatetraenoic acid")  # positions stay
    assert loose_name("Cis-8,11,14,17-Eicosatetraenoic acid", True) == loose_name("eicosatetraenoic acid")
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
    g = gold((["Xan0"], ["Met0", "Formaldehyde"]))
    assert score(run((["Xan0"], ["Other", "Formaldehyde"])), g)["found"] == 0
    assert score(run((["Xan0"], ["Met0", "Formaldehyde"])), g)["found"] == 1
    # a side that has nothing but the co-product keeps it
    assert score(run((["Xan1"], ["Formaldehyde"])), gold((["Xan1"], ["Formaldehyde"])))["found"] == 1


def test_main_compounds_repeated_in_a_pathway_stay():
    # pyruvate ends 3 steps and cysteine starts 3: both are main compounds, not co-products (job 42 review)
    g = gold(*[(["L-Cysteine", f"Z{k}"], [f"P{k}", "Pyruvic acid"]) for k in range(3)])
    assert score(run((["L-Cysteine"], ["Other", "Pyruvic acid"])), g)["found"] == 3


def test_ipp_is_not_the_main_input():
    g = gold((["GGPP", "Isopentenyl pyrophosphate"], ["Solanesyl-PP"]))
    assert score(run((["GPP", "Isopentenyl pyrophosphate"], ["Solanesyl-PP"])), g)["found"] == 0
    assert score(run((["GGPP", "Isopentenyl pyrophosphate"], ["Solanesyl-PP"])), g)["found"] == 1


def test_omega6_does_not_match_omega3_step():
    g = gold((["Cis-8,11,14,17-Eicosatetraenoic acid"], ["Eicosapentaenoic acid"]))
    ara = run((["all-cis-5,8,11,14-eicosatetraenoic acid"], ["Eicosapentaenoic acid"]))
    assert score(ara, g)["found"] == 0
    assert score(run((["eicosatetraenoic acid"], ["Eicosapentaenoic acid"])), g)["found"] == 1


def test_chain_intermediate_that_is_a_co_product_is_not_private():
    # formaldehyde is dropped from the gold step's keys, but the gold uses it: no chain through it
    g = gold((["A"], ["B", "Formaldehyde"]))
    assert score(run((["A"], ["Formaldehyde"]), (["Formaldehyde"], ["B"])), g)["found"] == 0


def test_job196_other_direction_is_its_own_class():
    g = gold((["Malate0"], ["Oxa0"]), (["Glc0", "ATP"], ["Glc0-P", "ADP"]))  # a kinase is not its phosphatase run backwards
    pw = run((["Oxa0"], ["Malate0"]), (["Glc0-P", "Water"], ["Glc0", "Phosphate"]))
    assert classify(pw, g) == ["other direction", "missing"]
    assert score(pw, g)["found"] == 0


def test_job196_carrier_class_and_co_substrate():
    assert classify(run((["Butyryl-[acp]", "Malonyl-[acyl-carrier protein]"], ["3-Oxohexanoyl-[acp]"])),
                    gold((["Butyric acid", "Malonic acid"], ["3-oxohexanoic acid"]))) == ["found"]
    assert classify(run((["Polyprenyl diphosphate"], ["Out0"])), gold((["Hexaprenyl diphosphate"], ["Out0"]))) == ["as a class"]
    assert classify(run((["Hexaprenyl diphosphate"], ["Out0"])), gold((["Octaprenyl diphosphate"], ["Out0"]))) == ["missing"]
    trans = gold((["L-Aspartic acid", "Oxoglutaric acid"], ["L-Glutamic acid", "Oxalacetic acid"]))
    other = run((["GABA", "2-Oxoglutarate"], ["Semialdehyde0", "L-Glutamate"]))
    assert classify(other, trans) == ["missing"]
    assert classify(run((["L-Aspartate", "L-Aspartic acid"], ["Oxalacetic acid"])), trans) == ["found"]
    # glutamate is the main molecule where the side has no other
    assert classify(run((["L-Glutamic acid"], ["L-Glutamine"])), gold((["L-Glutamic acid", "ATP"], ["L-Glutamine"]))) == ["found"]
