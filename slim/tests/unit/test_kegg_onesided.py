"""Job 41: the no-paper test and the hub guard are pure; the promotion itself is checked by the replay on the saved final36 runs and live rows."""
from t2pw_slim.lookup.kegg_onesided import GUARD, no_paper
from t2pw_slim.model import Paper, Pathway, Reaction


def pw(status: str, source: str | None) -> Pathway:
    return Pathway(name="x", organism="o", reactions=[Reaction(id="r1", inputs=[], outputs=[], status=status)],
                   papers=[Paper(id="PMID:1", title="", text_source=source)] if source else [])


def test_no_paper_is_no_stated_step_and_no_full_text():
    assert no_paper(pw("possible", None)) and no_paper(pw("filled", "abstract_only"))
    assert not no_paper(pw("stated", None)) and not no_paper(pw("filled", "europepmc_fulltext"))


def test_guard_holds_the_hubs_job_38_found_and_the_carriers():
    assert {"C00025", "C00026", "C00022", "C00024", "C00037", "C00065", "C00028"} <= GUARD


def test_a_step_the_one_sided_rule_promoted_is_never_confirmed():
    from t2pw_slim.lookup.kegg_onesided import RULE
    from t2pw_slim.lookup.kegg_promote import confirmed
    from t2pw_slim.model import Compound, Evidence, Participant

    def run(note: str) -> Pathway:
        ev = Evidence(kind="db", db="KEGG", accession="R03018", note=note)
        return Pathway(name="x", organism="o", compounds=[Compound(id="c1", name="a", kegg="C00864"), Compound(id="c2", name="b", kegg="C03492")],
                       reactions=[Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="filled", evidence=[ev])])
    assert confirmed(run("hsa genes for EC 2.7.1.33: 79646"), "hsa") == {"C00864", "C03492"}
    assert confirmed(run(f"hsa genes for EC 2.7.1.33: 79646; {RULE}: organism genes 79646"), "hsa") == set()


def test_a_paper_with_nothing_fetched_is_not_a_paper():
    p = pw("filled", None)
    p.papers = [Paper(id="PMID:1", title="")]
    assert no_paper(p)
