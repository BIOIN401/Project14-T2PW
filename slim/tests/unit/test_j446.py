"""Job 446: one Rhea id, two forms of a side product (one marked side, one not) are one step."""
from t2pw_slim.build.rejoin import join_repeats
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def run(rhea2="RHEA:1", side_first=True):
    mk = lambda sid, s, rhea: Reaction(sid, [Participant("s")], [Participant("m"), Participant(s)], status="filled", rhea=rhea)  # noqa: E731
    pw = Pathway(name="x", organism="y", reactions=[mk("r1", "x1", "RHEA:1"), mk("r2", "x2", rhea2)])
    pw.compounds = [Compound("s", "substrate", chebi="CHEBI:1"), Compound("m", "product", chebi="CHEBI:2"),
                    Compound("x1", "cyanide", chebi="CHEBI:10", side=side_first), Compound("x2", "hydrogen cyanide", chebi="CHEBI:11")]
    pw.run["chebi_families"] = {"10": ["11"], "11": ["10"]}
    pw.run["rhea_matches"] = {"r1": {"rhea_id": "RHEA:1", "in_side": [{"name": "s", "molid": "chebi:1"}],
                                     "out_side": [{"name": "m", "molid": "chebi:2"}, {"name": "h", "molid": "chebi:11"}]}}
    join_repeats(pw)
    return [r.id for r in pw.reactions]


def test_two_forms_of_a_side_product_under_one_rhea_id_join():
    assert run() == ["r1"]
    assert run(side_first=False) == ["r1"]


def test_two_rhea_ids_stay_apart():
    assert run(rhea2="RHEA:2") == ["r1", "r2"]
