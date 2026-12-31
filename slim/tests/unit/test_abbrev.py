"""Fix 2: short names (SPS, PSAT, CPS, ASA, FAs, DHA) must not take an unrelated database entry through an alias."""
from sample import FakeFetcher

from t2pw_slim.lookup import abbrev, compounds, proteins
from t2pw_slim.model import Compound, Pathway, Protein

PAPER = ("Sucrose 6-phosphate is made by sucrose-phosphate synthase (SPS). Ascorbate is oxidised to "
         "dehydroascorbate (DHA) by ascorbate oxidase (AO).")


def _entry(acc, name, genes, syn=()):
    return {"primaryAccession": acc, "proteinDescription": {"recommendedName": {"fullName": {"value": name}}},
            "genes": [{"geneName": {"value": g}} for g in genes] + [{"synonyms": [{"value": s} for s in syn]}],
            "organism": {"taxonId": 3702}}


def _gene_hit(acc, name, genes):
    return {"results": [{"primaryAccession": acc, "genes": [{"geneName": {"value": g}} for g in genes],
                         "proteinDescription": {"recommendedName": {"fullName": {"value": name}}},
                         "organism": {"taxonId": 3702}, "entryType": "UniProtKB reviewed (Swiss-Prot)"}]}


def _pw():
    return Pathway(name="t", organism="Arabidopsis thaliana", taxon=3702)


def test_paper_pairs_and_expand():
    table = abbrev.expansions([PAPER])
    assert table["SPS"] == "sucrose-phosphate synthase" and table["DHA"] == "dehydroascorbate"
    assert abbrev.expand("SPS", table) == "sucrose-phosphate synthase"
    assert abbrev.COMMON["Lys"] == "L-lysine" and abbrev.COMMON["GSH"] == "glutathione"
    assert abbrev.expand("sucrose", table) is None
    assert abbrev.looks_abbrev("AtPGDH1") and not abbrev.looks_abbrev("sucrose-phosphate synthase")
    assert not abbrev.looks_abbrev("urea") and not abbrev.looks_abbrev("iron")


def test_job402_headings_spellings_and_l_prefix():
    t = abbrev.expansions(["Introduction\nMedium-chain fatty acids (MCFAs) are used.",
                           "1-pyrroline-5-carboxylic acid (P5C) is made. Pyrroline 5-carboxylate (P5C) is reduced.",
                           "jasmonic acid (JA) and jasmonate-ZIM protein (JA) differ."])
    assert t["MCFAs"] == "Medium-chain fatty acids" and t["P5C"] == "1-pyrroline-5-carboxylic acid" and "JA" not in t
    assert "PG" not in abbrev.expansions(["2-phosphoglycerate (PG) and 3-phosphoglycerate (PG)."])
    assert abbrev.expand("L-Trp", {}) == "L-tryptophan" and abbrev.expand("D-Trp", {}) is None


def test_fit_scores():
    assert abbrev.fit("sucrose-phosphate synthase", ["Solanesyl diphosphate synthase 1, chloroplastic"]) < abbrev.FIT
    assert abbrev.fit("sucrose-phosphate synthase", ["Sucrose-phosphate synthase 1"]) == 1.0
    assert abbrev.fit("carbamoyl phosphate synthetase", ["Carbamoyl-phosphate synthase large chain"]) == 1.0
    assert abbrev.fit("glutamine synthetase", ["Glutamate synthase 1"]) < abbrev.FIT  # class word alone
    assert abbrev.fit("hexokinase", ["Hexokinase-1"]) == 1.0


def _gene_case(gene, long, acc, wrong_name, wrong_genes):
    pw = _pw()
    p = Protein(id="p1", name=long, gene=gene)
    pw.proteins = [p]
    f = FakeFetcher({f"gene_exact:{gene} ": _gene_hit(acc, wrong_name, wrong_genes),
                     f"uniprotkb/{acc}.json": _entry(acc, wrong_name, wrong_genes, [gene])})
    proteins.fill_proteins(pw, f)
    return p


def test_gene_symbol_hit_must_fit_long_name():
    p = _gene_case("SPS", "sucrose-phosphate synthase", "Q8S948", "Solanesyl diphosphate synthase 1, chloroplastic",
                   ["SPS1"])
    assert p.uniprot is None and "Q8S948" in p.suggestions
    p = _gene_case("PSAT", "phosphoserine aminotransferase", "Q4VCM1", "Phospholipid--sterol O-acyltransferase",
                   ["PSAT"])
    assert p.uniprot is None and "Q4VCM1" in p.suggestions
    p = _gene_case("CPS", "carbamoyl phosphate synthetase", "Q38802", "Ent-copalyl diphosphate synthase, chloroplastic",
                   ["GA1"])
    assert p.uniprot is None and "Q38802" in p.suggestions


def test_gene_symbol_hit_that_fits_is_kept():
    p = _gene_case("PSP", "phosphoserine phosphatase", "O82796", "Phosphoserine phosphatase, chloroplastic", ["PSP"])
    assert p.uniprot == "O82796"


def test_short_protein_name_needs_own_gene_name():
    pw = _pw()
    p = Protein(id="p1", name="SAD")
    pw.proteins = [p]
    hit = {"results": [{"primaryAccession": "F4IRR2", "genes": [{"geneName": {"value": "SAD2"}}],
                        "proteinDescription": {"recommendedName": {"fullName": {"value": "Importin beta-like SAD2"}}},
                        "organism": {"taxonId": 3702}, "entryType": "UniProtKB reviewed (Swiss-Prot)"}]}
    proteins.fill_proteins(pw, FakeFetcher({"uniprotkb/search": hit}))
    assert p.uniprot is None


def _short_only(name, gene, acc, pname, genes, alias=()):
    pw = _pw()
    p = Protein(id="p1", name=name, gene=gene)
    pw.proteins = [p]
    f = FakeFetcher({f"gene_exact:{gene} ": _gene_hit(acc, pname, genes),
                     f"uniprotkb/{acc}.json": _entry(acc, pname, genes, alias)})
    proteins.fill_proteins(pw, f)
    return p


def test_short_name_alias_only_is_not_enough():
    p = _short_only("SPS", "SPS", "Q8S948", "Solanesyl diphosphate synthase 1, chloroplastic", ["SPS1"], ["SPS"])
    assert p.uniprot is None and "Q8S948" in p.suggestions


def test_short_name_with_species_prefix_matches_gene():
    p = _short_only("AtPGDH1", "PGDH1", "O49485", "D-3-phosphoglycerate dehydrogenase 1, chloroplastic", ["PGDH1"])
    assert p.uniprot == "O49485"


def _ols(*docs):
    return {"response": {"docs": [{"obo_id": i, "label": lab, "synonym": syn} for i, lab, syn in docs]}}


def test_short_compound_alias_hit_is_a_suggestion():
    pw = _pw()
    pw.compounds = [Compound(id="c1", name="ASA"), Compound(id="c2", name="FAs")]
    f = FakeFetcher({"'q', 'ASA'": _ols(("CHEBI:15365", "acetylsalicylic acid", ["ASA", "aspirin"])),
                     "'q', 'FAs'": _ols(("CHEBI:76181", "ferrous ammonium sulfate hexahydrate", ["FAS"])),
                     "pubchem": {"PropertyTable": {"Properties": [{"CID": 2244}]}}})
    compounds.fill_compounds(pw, f)
    asa, fas = pw.compounds
    assert asa.chebi is None and "CHEBI:15365" in asa.suggestions and asa.pubchem is None
    assert fas.chebi is None and "CHEBI:76181" in fas.suggestions


def test_short_compound_is_expanded_from_the_paper():
    pw = _pw()
    pw.compounds = [Compound(id="c1", name="DHA")]
    f = FakeFetcher({"'q', 'dehydroascorbate'": _ols(("CHEBI:17242", "dehydroascorbic acid", ["dehydroascorbate"])),
                     "pubchem": {"PropertyTable": {"Properties": [{"CID": 1}]}},
                     "cid/1/synonyms": {"InformationList": {"Information": [{"Synonym": ["CHEBI:190722"]}]}}})
    compounds.fill_compounds(pw, f, abbrev.expansions([PAPER]))
    assert pw.compounds[0].chebi == "CHEBI:17242"


def test_currency_short_names_still_map():
    pw = _pw()
    pw.compounds = [Compound(id="c1", name="ATP")]
    compounds.fill_compounds(pw, FakeFetcher({"ols4": _ols(("CHEBI:15422", "ATP", ["adenosine triphosphate"]))}))
    assert pw.compounds[0].chebi == "CHEBI:15422"


def test_common_short_compound_expands_without_paper():
    pw = _pw()
    pw.compounds = [Compound(id="c1", name="GSH")]
    f = FakeFetcher({"'q', 'glutathione'": _ols(("CHEBI:16856", "glutathione", ["GSH"])),
                     "'q', 'GSH'": _ols(("CHEBI:16856", "glutathione", ["GSH"]))})
    compounds.fill_compounds(pw, f)
    assert pw.compounds[0].chebi == "CHEBI:16856"
