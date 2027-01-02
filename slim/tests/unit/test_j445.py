"""Job 445: a step whose two sides hold two ids of one KEGG id is no conversion (scope.unchanged)."""
from t2pw_slim.build.scope import unchanged
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def _pw(k2):
    cs = [Compound(id="c1", name="MPBQ", kegg="C15882", chebi="CHEBI:1", formula="C27H46O2"),
          Compound(id="c2", name="2-Methyl-6-phytylquinol", kegg=k2, chebi="CHEBI:2", formula="C27H46O2")]
    return Pathway(name="x", organism="y", compounds=cs,
                   reactions=[Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")])])


def test_one_kegg_id_on_both_sides_is_unchanged():
    assert unchanged(_pw("C15882"), _pw("C15882").reactions[0])


def test_two_kegg_ids_are_a_conversion():
    assert not unchanged(_pw("C00001"), _pw("C00001").reactions[0])
