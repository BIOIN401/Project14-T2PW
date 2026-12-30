"""Job 154d: no taxon or a partial EC number means UniProt is not asked (f=None would fail on any call)."""
from t2pw_slim.lookup.kegg_look import reviewed


def test_no_taxon_or_partial_ec_asks_nothing():
    assert reviewed(None, None, ["1.5.1.1"]) == {}
    assert reviewed(None, 9606, ["1.1.1.-", "2.3.1"]) == {}


def test_outage_is_said_once():
    from types import SimpleNamespace
    from t2pw_slim.lookup.kegg_look import say_down
    from t2pw_slim.model import Pathway
    pw, f = Pathway(name="x", organism="o"), SimpleNamespace(uniprot_down="boom")
    say_down(pw, f)
    say_down(pw, f)
    say_down(pw, SimpleNamespace())
    assert len([n for n in pw.notes if "UniProt could not be reached" in str(n)]) == 1
