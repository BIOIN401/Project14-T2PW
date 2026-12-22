"""Job 55: the own-map test behind the one rule that makes a KEGG map step solid (pure, literal inputs)."""
from t2pw_slim.lookup.kegg_solid import own_map
from t2pw_slim.model import Pathway


def test_only_the_map_named_as_the_pathway_is_its_own():
    p = Pathway(name="x", organism="o")
    assert own_map(p, "X") and not own_map(p, "Cysteine and methionine metabolism")
    p.name = "Purine metabolism"
    assert own_map(p, "Purine metabolism")
