"""Job 117: no KEGG organism code is not "nothing to check"."""
from t2pw_slim.lookup.kegg_look import taxon_backs
from t2pw_slim.model import Pathway


def test_with_no_taxon_or_no_full_ec_a_module_step_is_not_backed():
    # no request is made in either case (there is no fetcher to ask)
    ok, why = taxon_backs(Pathway(name="Urea Cycle", organism="Homo sapins"), None, ["2.1.3.3"])
    assert not ok and "no taxon id" in why and "None" not in why
    for ecs in ([], ["1.1.1.-"]):
        ok, why = taxon_backs(Pathway(name="X", organism="Y", taxon=2072580), None, ecs)
        assert not ok and "no full EC number" in why and 'no organism named "Y"' in why and "only possible" in why
