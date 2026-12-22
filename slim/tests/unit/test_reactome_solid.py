"""Job 66: which dashed step the exactly named Reactome pathway makes solid (pure, literal inputs)."""
from t2pw_slim.lookup.reactome import goes_solid
from t2pw_slim.model import Evidence, Participant, Reaction

REACTOME = Evidence(kind="db", db="Reactome", accession="R-HSA-70467", note="Reactome pathway R-HSA-70171 (Glycolysis), reaction R-HSA-70467")


def step(*before: Evidence) -> Reaction:
    return Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="possible", evidence=[*before, REACTOME])


def kegg(note: str) -> Evidence:
    return Evidence(kind="db", db="KEGG", accession="R00756", note="KEGG map map00010 (Glycolysis / Gluconeogenesis), reaction R00756" + note)


def test_a_dashed_database_copy_goes_solid():
    assert goes_solid(step(kegg("; hsa genes for EC 2.7.1.11: 5211")), REACTOME)


def test_a_step_held_back_because_the_paper_states_the_reverse_stays_dashed():
    assert not goes_solid(step(kegg("; the paper states the reverse step r9, so this database step is only possible")), REACTOME)


def test_a_paper_hedge_or_a_step_reactome_did_not_give_stays_dashed():
    assert not goes_solid(step(Evidence(kind="paper", quote="may")), REACTOME)
    r = step(kegg(""))
    r.evidence.remove(REACTOME)
    assert not goes_solid(r, REACTOME)
