"""F12: the OQ-41 merge removes the copies of one step that differ only by side participants (cofactors, activators), a known spelling
variant, or a place-name variant of one compartment; two different reactions never merge. Offline, hand-made payloads (trimmed from the
catecholamine and heme test-build payloads)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from t2pw.service import final_payload_reactions as R  # noqa: E402
from test_oq_41_consolidation import cmp_, ctx, names, payload, rxn, state

STATES = [state("cytosolic state", "cytosol", "chromaffin cell"), state("IMS state", "intermembrane space of the mitochondria"),
          state("mitochondrial intermembrane space state", "mitochondrial intermembrane space"), state("matrix state", "mitochondrial matrix")]


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setenv(R.CONSOLIDATION_SWITCH, "1")
    monkeypatch.delenv(R.SWITCH, raising=False)


def run(rx):
    p = payload(rx, compounds=[cmp_(n) for n in ("L-tyrosine", "L-DOPA", "dopamine", "norepinephrine", "tetrahydrobiopterin", "Fe 2", "pyridoxalphosphate",
                                                  "fumarate", "L-ascorbic acid", "succinate", "ALA", "5-aminolevulunic acid", "5-aminolevulinic acid",
                                                  "glycine", "succinyl-CoA", "protoporphyrinogen IX", "protoporphyrin IX", "hydrogen peroxide")],
               states=STATES)
    R.consolidate_reactions(p, ctx())
    return p


def test_copies_that_differ_only_by_cofactors_become_one_step_with_the_union_of_side_participants():
    p = run([rxn("TH reaction", ["L-tyrosine", "tetrahydrobiopterin"], ["L-DOPA"], ["TH"], st="cytosolic state"),
             rxn("tyrosine to DOPA", ["L-tyrosine", "tetrahydrobiopterin", "Fe 2"], ["L-DOPA"], ["TH2"], st="cytosolic state"),
             rxn("AADC reaction", ["L-DOPA"], ["dopamine"], ["AADC"], st="cytosolic state"),
             rxn("DOPA to dopamine", ["L-DOPA", "pyridoxalphosphate"], ["dopamine"], ["AADC"], st="cytosolic state"),
             rxn("DBH reaction", ["dopamine"], ["norepinephrine"], ["DBH"], st="cytosolic state"),
             rxn("dopamine to NE", ["dopamine", "fumarate", "L-ascorbic acid"], ["norepinephrine"], ["DBH"], st="cytosolic state")])
    rx = p["processes"]["reactions"]
    assert len(rx) == 3
    th = next(r for r in rx if "L-tyrosine" in r["inputs"])
    assert "Fe 2" in th["inputs"] and {e["entity"] for e in th["enzymes"]} == {"TH", "TH2"}
    assert {"pyridoxalphosphate"} <= {n for r in rx for n in r["inputs"]} and {"fumarate", "L-ascorbic acid"} <= {n for r in rx for n in r["inputs"]}
    assert len(p["quarantined_locked_reactions"]) == 3  # every removed copy has its record


def test_a_known_spelling_variant_and_a_place_name_variant_are_the_same():
    p = run([rxn("ALA synthesis", ["glycine", "succinyl-CoA"], ["5-aminolevulunic acid"], ["ALAS"], st="matrix state"),
             rxn("ALAS reaction", ["glycine", "succinyl-CoA"], ["5-aminolevulinic acid"], ["ALAS"], st="matrix state"),
             rxn("Protoporphyrin IX synthesis", ["protoporphyrinogen IX", "oxygen"], ["protoporphyrin IX"], ["PPOX"], st="IMS state"),
             rxn("PPOX reaction", ["protoporphyrinogen IX"], ["protoporphyrin IX"], ["PPOX"], st="mitochondrial intermembrane space state")])
    assert len(names(p)) == 2


def test_two_different_reactions_never_merge():
    p = run([rxn("TH reaction", ["L-tyrosine", "tetrahydrobiopterin"], ["L-DOPA"], ["TH"], st="cytosolic state"),
             rxn("AADC reaction", ["L-DOPA"], ["dopamine"], ["AADC"], st="cytosolic state"),
             rxn("Succinate oxidation", ["succinate"], ["fumarate"], ["SDH"], st="cytosolic state"),  # only side names: kept as they are
             rxn("Fumarate hydration", ["fumarate"], ["succinate"], ["FH"], st="cytosolic state"),
             rxn("ALAS in the IMS", ["glycine", "succinyl-CoA"], ["5-aminolevulinic acid"], ["ALAS"], st="IMS state"),  # another compartment
             rxn("ALAS in the matrix", ["glycine", "succinyl-CoA"], ["5-aminolevulinic acid"], ["ALAS"], st="matrix state")])
    assert len(names(p)) == 6
    assert "quarantined_locked_reactions" not in p


def test_h2o2_is_a_real_product_so_an_oxidase_and_a_peroxidase_step_stay_apart():
    p = run([rxn("OX", ["dopamine", "oxygen"], ["norepinephrine", "hydrogen peroxide"], ["OX"], st="cytosolic state"),
             rxn("PRX", ["dopamine", "hydrogen peroxide"], ["norepinephrine", "water"], ["PRX"], st="cytosolic state")])
    assert len(names(p)) == 2


def test_a_side_participant_on_opposite_sides_is_not_a_copy():
    p = run([rxn("one", ["L-DOPA", "fumarate"], ["dopamine"], ["E1"], st="cytosolic state"),
             rxn("two", ["L-DOPA"], ["dopamine", "fumarate"], ["E1"], st="cytosolic state")])
    assert len(names(p)) == 2


@pytest.mark.parametrize("a,b", [("mitochondrial membrane", "membrane"), ("mitochondrial matrix", "matrix"), ("mitochondrial outer membrane", "outer membrane")])
def test_places_that_differ_by_the_word_mitochondrial_stay_apart(a, b):
    from t2pw.clean_model.fill.cache import Cache  # noqa: F401
    p = payload([rxn("r1", ["L-DOPA"], ["dopamine"], ["E1"], st="sa"), rxn("r2", ["L-DOPA"], ["dopamine"], ["E1"], st="sb")],
                compounds=[cmp_("L-DOPA"), cmp_("dopamine")], states=[state("sa", a), state("sb", b)])
    R.consolidate_reactions(p, ctx())
    assert len(names(p)) == 2


@pytest.mark.parametrize("a,b", [("fumarate", "fumaric acid"), ("pyridoxalphosphate", "PLP"), ("L-ascorbic acid", "ascorbate"), ("Fe 2", "iron(II)")])
def test_one_side_molecule_in_two_spellings_on_opposite_sides_is_not_a_copy(a, b):
    p = run([rxn("one", ["L-DOPA", a], ["dopamine"], ["E1"], st="cytosolic state"), rxn("two", ["L-DOPA"], ["dopamine", b], ["E1"], st="cytosolic state")])
    assert len(names(p)) == 2
