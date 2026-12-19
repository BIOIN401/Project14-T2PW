"""Job 27 fixes. Pure-function checks only (no fake replies); the equations are real KEGG ones read 2026-12-19."""
from t2pw_slim.lookup.kegg_map import on_route


def test_on_route_ignores_a_reaction_whose_left_side_is_all_currency():
    # R00177 MAT as KEGG writes it: Pi + PPi + SAM <=> ATP + Met + H2O (Pi, PPi, H2O, ATP, SAM skipped as currency)
    eqs = {"R00177": ({("C00009", 1), ("C00013", 1), ("C00019", 1)}, {("C00002", 1), ("C00073", 1), ("C00001", 1)}),
           "R00946": ({("C00073", 1), ("C00101", 1)}, {("C00440", 1)})}
    skip = {"C00009", "C00013", "C00019", "C00002", "C00001", "C00101"}
    assert on_route(eqs, {"C00073"}, skip, set(eqs)) == set()
    eqs["R99999"] = ({("C00155", 1)}, {("C00073", 1)})  # a real substrate: still taken
    assert on_route(eqs, {"C00073"}, skip, set(eqs)) == {"R99999"}
