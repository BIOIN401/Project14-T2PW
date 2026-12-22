"""A step the spontaneous rule made solid never confirms the next one (pure, literal inputs)."""
from t2pw_slim.lookup.kegg_promote import FREE, confirmed
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction


def test_a_step_the_spontaneous_rule_promoted_is_never_confirmed():

    def run(note: str) -> Pathway:
        ev = Evidence(kind="db", db="KEGG", accession="R03018", note=note)
        return Pathway(name="x", organism="o", compounds=[Compound(id="c1", name="a", kegg="C00864"), Compound(id="c2", name="b", kegg="C03492")],
                       reactions=[Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="filled", evidence=[ev])])
    assert confirmed(run("hsa genes for EC 2.7.1.33: 79646"), "hsa") == {"C00864", "C03492"}
    assert confirmed(run(f"hsa genes for EC 2.7.1.33: 79646; {FREE}: why"), "hsa") == set()
