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


def test_connect_counts_galactose_and_d_galactose_as_one_molecule_for_the_joined_check():
    from t2pw_slim.lookup.kegg_link import _loose
    from t2pw_slim.model import Compound, Pathway
    pw = Pathway(name="D-galactose degradation", organism="Arabidopsis thaliana")
    pw.compounds += [Compound(id="c1", name="galactose", kegg="C01582", synonyms=["Gal"]),
                     Compound(id="c8", name="raffinose", kegg="C00492"),
                     Compound(id="c26", name="D-Galactose", kegg="C00124"),
                     Compound(id="c30", name="D-serine", kegg="C00740"), Compound(id="c31", name="L-serine", kegg="C00065")]
    ours = {c.kegg: c for c in pw.compounds}
    ids_of = {k: {c.id for c in pw.compounds if c.kegg == k} for k in ours}
    wide = _loose(pw, ours, ids_of)
    assert wide["C00124"] == {"c26", "c1"} and wide["C00124"].isdisjoint(wide["C00492"])  # paper step raffinose -> galactose joins it
    assert wide["C00740"] & wide["C00065"]  # D- and L-serine overlap, so connect falls back to the strict sets for that pair


def test_ec_of_collects_the_reaction_and_its_enzymes():
    from sample import make
    from t2pw_slim.lookup.kegg import ec_of
    pw = make()  # r1 has enzyme p1, EC 1.1.1.1
    pw.reactions[0].ec = ["2.7.7.3"]
    assert ec_of(pw, pw.reactions[0]) == {"1.1.1.1", "2.7.7.3"}  # a map reaction with EC 3.6.1.9 shares none: not the same reaction
