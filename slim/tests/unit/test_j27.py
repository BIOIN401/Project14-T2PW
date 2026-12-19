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


M00927 = """ENTRY       M00927            Pathway   Module
NAME        Gibberellin A12 biosynthesis, plants, GAPP => GA12
ORTHOLOGY   K04120  ent-copalyl diphosphate synthase [EC:5.5.1.13] [RN:R02068]
            K04122  ent-kaurene oxidase [EC:1.14.14.86][RN:R06291 R06292 R06293]
REACTION    R02068  C00353 -> C06089
            R06291  C06090 -> C11872
            R06292  C11872 -> C11873
            R06293  C11873 -> C11874
///
"""  # real KEGG text, read 2026-12-19, trimmed


def test_module_reactions_on_separate_lines_are_a_sequence_not_alternatives():
    from t2pw_slim.lookup.kegg import parse_module
    route, enz = parse_module(M00927)
    assert [r[0] for r in route] == [["R02068"], ["R06291"], ["R06292"], ["R06293"]]  # alternatives would be one comma list
    assert enz["R06293"] == "ent-kaurene oxidase" and route[2][1:] == (["C11872"], ["C11873"])


def test_a_biosynthesis_module_named_after_its_subject_fits_though_its_product_is_written_otherwise():
    from t2pw_slim.lookup.kegg import modules
    rows = [["M00927", "Gibberellin A12 biosynthesis, plants, GAPP => GA12"],
            ["M00928", "Gibberellin A4/A1 biosynthesis, plants, GA12/GA53 => GA4/GA1"]]
    assert [m for m, _ in modules(rows, "Gibberellin A12 biosynthesis")] == ["M00927"]
    # a module that makes the target is still first
    rows.insert(0, ["M00001", "Gibberellin A12 biosynthesis, other => gibberellin A12"])
    assert [m for m, _ in modules(rows, "Gibberellin A12 biosynthesis")][0] == "M00001"
