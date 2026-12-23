"""Job 136: a database that was not reached never reads as "nothing found", and a refusal gets one later try."""
import pytest

from t2pw_slim.build.scope import dash_unconfirmed
from t2pw_slim.lookup.http import RETRY_AFTER, FetchError, Throttle, UrllibFetcher
from t2pw_slim.lookup.quote_org import unreached
from t2pw_slim.model import Compound, Participant, Pathway, Reaction


def two_steps():
    pw = Pathway(name="p", organism="o")
    pw.compounds = [Compound(id="c1", name="a"), Compound(id="c2", name="b")]
    pw.reactions = [Reaction(id=i, inputs=[Participant("c1")], outputs=[Participant("c2")], status="stated") for i in ("r1", "r2")]
    return pw


def test_the_dashed_step_says_which_database_was_not_reached():
    pw = two_steps()
    pw.add_check("rhea_lookup", "r1", "unknown", "rhea", "Rhea could not be reached")
    assert dash_unconfirmed(pw) == ["r1", "r2"]
    said = {n.about: n.text for n in pw.notes}
    assert said["r1"] == ("Rhea could not be reached, so it could not be checked there. This step carries no database record, "
                          "so it is possible and left out of the SBML.")
    assert said["r2"] == "This step carries no database record and no Rhea match, so it is possible and left out of the SBML."


def test_one_later_try_after_a_refusal_and_a_second_refusal_ends_it():
    sent, now = [], [0.0]
    f = UrllibFetcher(Throttle(0), opener=lambda u, h, t: sent.append(u) or (403, {}, b""), clock=lambda: now[0])

    def ask():
        with pytest.raises(FetchError, match="refused this machine"):
            f.get_text("https://rest.uniprot.org/uniprotkb/a")
        return len(sent)

    assert ask() == 1
    now[0] = RETRY_AFTER - 1
    assert ask() == 1
    now[0] = RETRY_AFTER
    assert ask() == 2
    now[0] = 10 * RETRY_AFTER
    assert ask() == 2
    assert f.missed == {"UniProt"}


def test_the_end_line_names_the_databases_and_is_empty_when_all_answered():
    pw = two_steps()
    pw.run["databases"] = {"uniprot": "answered", "hmdb": "not reached: x"}  # HMDB only adds ids
    assert unreached(pw, None) == ""
    pw.run["databases"]["rhea"] = "not reached: x"
    assert unreached(pw, None).startswith("Not every database was reached (Rhea), ")


def test_a_step_with_no_id_because_of_an_outage_claims_no_rhea_answer():
    pw = two_steps()
    pw.add_check("chebi_lookup", "c1", "unknown", "chebi", "the database could not be reached")
    pw.run["rhea_tried"] = ["r2"]
    dash_unconfirmed(pw)
    said = {n.about: n.text for n in pw.notes}
    assert said["r1"].startswith("ChEBI could not be reached, so it could not be asked of Rhea. This step carries no database record, so")
    assert "no Rhea match" in said["r2"]
