"""Database lookups with recorded replies (no live calls)."""
from types import SimpleNamespace

from sample import FakeFetcher, make

from t2pw_slim.lookup import compounds, pathbank_db, pathbank_local
from t2pw_slim.lookup.http import FetchError
from t2pw_slim.model import Compound, Pathway

SERINE_OLS = {"response": {"docs": [{"obo_id": "CHEBI:17115", "label": "L-serine", "synonym": ["Ser"]},
                                    {"obo_id": "CHEBI:99999", "label": "something else"}]}}
SERINE_CHEBI = {"chebi_accession": "CHEBI:17115", "id": 17115, "name": "L-serine", "ascii_name": "L-serine",
                "chemical_data": {"formula": "C3H7NO3", "charge": 0},
                "default_structure": {"standard_inchi_key": "MTCFGRXMJLQNBG-REOHCLBHSA-N", "smiles": "N[C@@H](CO)C(O)=O"},
                "database_accessions": {"MANUAL_X_REF": [{"source_name": "KEGG COMPOUND", "accession_number": "C00065"},
                                                         {"source_name": "HMDB", "accession_number": "HMDB0000187"}]},
                "names": {"SYNONYM": [{"name": "Serine"}]},
                "ontology_relations": {"outgoing_relations": [{"relation_type": "is tautomer of", "final_id": 32835}]}}


def _pw(*names):
    pw = Pathway(name="t", organism="Homo sapiens", taxon=9606)
    pw.compounds = [Compound(id=f"c{i}", name=n) for i, n in enumerate(names, 1)]
    return pw


def test_chebi_exact_name_sets_id_and_xrefs():
    pw = _pw("L-serine")
    f = FakeFetcher({"ols4/api/search": SERINE_OLS, "compound/17115/": SERINE_CHEBI})
    status = compounds.fill_compounds(pw, f)
    c = pw.compounds[0]
    assert c.chebi == "CHEBI:17115" and c.kegg == "C00065" and c.hmdb == "HMDB0000187"
    assert c.formula == "C3H7NO3" and any(e.db == "ChEBI" for e in c.evidence)
    assert status["chebi"] == "answered"
    assert pw.run["chebi_families"].get("17115") == ["32835"]


def test_two_names_same_chebi_are_joined_not_lost():
    pw = _pw("L-serine", "Ser")
    pw.reactions = []
    f = FakeFetcher({"ols4/api/search": SERINE_OLS, "compound/17115/": SERINE_CHEBI})
    compounds.fill_compounds(pw, f)
    assert len(pw.compounds) == 1 and "Ser" in pw.compounds[0].synonyms


def test_unreachable_chebi_is_unknown_and_keeps_element():
    pw = _pw("L-serine")
    compounds.fill_compounds(pw, FakeFetcher({"ebi.ac.uk": FetchError("timeout")}))
    assert len(pw.compounds) == 1 and pw.compounds[0].chebi is None
    assert any(c.verdict == "unknown" for c in pw.checks)


def _rows(sql, params):
    if "LOWER(name)=" in sql:
        return [{"id": 120, "name": "L-Serine", "short_name": "Ser", "synonyms": ""}] if params[0].lower() == "l-serine" else []
    if params[0] == "Ser":
        return [{"id": 120, "name": "L-Serine", "short_name": "Ser", "synonyms": "Serine"}]
    return []


SECRET = "hunter2-not-real"


def test_pathbank_db_exact_and_short_name():
    pw = _pw("L-serine", "Ser", "nothing")
    pathbank_db.fill(pw, SimpleNamespace(pathbank_db_password=SECRET), query=_rows)
    a, b, c = pw.compounds
    assert a.pathbank == "PW_C000120" and c.pathbank is None
    flags = {x.about: x.verdict for x in pw.checks if x.name == "pathbank_confirmed"}
    assert flags == {"c1": "pass", "c2": "flag"}


def test_pathbank_db_failed_login_never_shows_password():
    pw = _pw("L-serine")

    class S:
        pathbank_db_host, pathbank_db_user, pathbank_db_schema = "h", "u", "s"
        pathbank_db_port, pathbank_db_password = 3306, SECRET
    import t2pw_slim.lookup.pathbank_db as m
    real = m.connect
    m.connect = lambda s: (_ for _ in ()).throw(RuntimeError(f"bad login {SECRET}"))
    try:
        status = m.fill(pw, S())
    finally:
        m.connect = real
    assert SECRET not in str(status) and SECRET not in pw.to_dict().__repr__()


def test_sample_pathway_untouched_by_no_login():
    pw = make()
    st = pathbank_db.fill(pw, SimpleNamespace(pathbank_db_host="", pathbank_db_user="", pathbank_db_schema=""))
    assert st == {"pathbank_db": "no login set"}


def test_one_letter_is_no_pathbank_name():
    assert pathbank_local._by_name(Compound(id="c1", name="e-")) == (None, [])


def test_short_symbol_needs_a_longer_name_and_a_stereo_form_refuses_the_opposite_row():
    by = lambda name: pathbank_local._by_name(Compound(id="c1", name=name))[0]  # noqa: E731
    assert by("THF") is None and by("Cr") is None  # alone they are tetrahydrofuran and chromium
    assert by("N₂") == by("Nitrogen") is not None  # a formula with a digit is no guarded symbol
    asp = lambda d: pathbank_local._by_name(Compound(id="c1", name=f"{d}-aspartate", synonyms=[f"{d}-Asp"]))[0]  # noqa: E731
    assert asp("L") == 123 and asp("D") != 123  # "Asp" alone is the L row; a stated D- refuses it
