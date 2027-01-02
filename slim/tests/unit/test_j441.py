"""Job 441: an EC string is not a protein name, and only a full EC is searched."""
from t2pw_slim.lookup import proteins
from t2pw_slim.model import Protein


def test_ec_string_is_not_a_long_name():
    for n in ("EC 1.14.13.122", "ec1.1.1.145", "2.5.1.6", "EC 1.1.1.-"):
        assert proteins.long_name(Protein(id="p", name=n), {}) is None
    assert proteins.long_name(Protein(id="p", name="chlorophyllide a oxygenase"), {}) == "chlorophyllide a oxygenase"


def test_only_a_full_ec_is_searched():
    assert proteins.FULL_EC.match("1.14.14.19")
    assert not proteins.FULL_EC.match("1.14.14.-")
    assert not proteins.FULL_EC.match("1.14.14")


def test_ec_found_entry_is_a_trusted_source():
    from t2pw_slim.lookup.rhea_ec import ec_source
    from t2pw_slim.model import Evidence
    p = Protein(id="p", name="x", ec=["1.1.1.1"],
                evidence=[Evidence(kind="db", db="UniProt", accession="P00001", note="its EC in organism")])
    assert ec_source(p) == "UniProt P00001 (its EC in organism)"
    p.evidence[0].note = "name search, score 0.8"
    assert ec_source(p) is None


def test_ec_named_protein_fits_an_entry_holding_its_ec():
    from t2pw_slim.model import Pathway
    p = Protein(id="p", name="EC 5.3.3.19", gene="BSU37730", ec=["5.3.3.19"])
    e = {"accession": "P39639", "protein_name": "x isomerase", "gene_names": ["mhpX"], "ec_numbers": ["5.3.3.19"]}
    assert proteins._fits(Pathway(name="x", organism="y"), p, e, "BSU37730", None)
    e["ec_numbers"] = ["1.1.1.1"]
    assert not proteins._fits(Pathway(name="x", organism="y"), p, e, "BSU37730", None)


def test_systematic_title_is_renamed_after_a_uniprot_match():
    from t2pw_slim.lookup.enzyme_names import wanted
    from t2pw_slim.model import Evidence
    kegg = Evidence(kind="db", db="KEGG", accession="R1", note="")
    up = Evidence(kind="db", db="UniProt", accession="P1", note="accession")
    p = Protein(id="p", name="a:b oxidoreductase", ec=["1.1.1.1", "1.1.1.2"], evidence=[kegg, up])
    assert wanted(p) == ("1.1.1.1", False)
    p.evidence = [Evidence(kind="paper", db=None, accession=None, note=""), up]
    assert wanted(p) == ("", False)
    p.evidence = [kegg]
    assert wanted(p) == ("", False)  # two numbers and no UniProt match: as before
