"""F2 review 5 (ruled): EVERY step quote (its own and a merged copy's) must name a main input, output or cargo; a name directly followed by an
enzyme word is the enzyme's name. The paper's own abbreviations count as names. drawn_name tries the whole name first."""
from t2pw.service import paper_names as PN
from t2pw.vision.checks import source_count as S

PAPER = ("BioA (DAPA aminotransferase) is needed. BioA converts KAPA to DAPA in the cytosol. "
         "Artemisinic alcohol (AOH) can further be oxidized to artemisinic aldehyde by ADH1. "
         "AOH is then converted by the enzyme ADH1 efficiently in yeast. Amino acid (AA) pools are low. Ascorbic acid (AA) is a cofactor. "
         "GSA is converted to ALA by GSA aminotransferase in the chloroplast. There was no significant change in the level of eNOS protein. NO levels rose in the cell.")
TEXT = S.PaperText(PAPER, "user's text toy")
Q_ENZ = "BioA (DAPA aminotransferase) is needed"
Q_OK = "BioA converts KAPA to DAPA in the cytosol"


def _count(payload, nodes="", steps=""):
    payload.setdefault("processes", {})
    payload["processes"].setdefault("reactions", [])
    payload["processes"].setdefault("transports", [])
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><g class="view-core"><g class="nodes">%s%s</g></g></svg>' % (nodes, steps)
    return S.count_pathway("toy", payload, None, {"auto": svg}, TEXT, {})


def _jn(name):
    return '<g class="jn reaction" data-p="R1" data-k="rxn_1"><title>%s</title></g>' % name


def _rx(**kw):
    return {"name": "KAPA to DAPA (BioA)", "inputs": ["KAPA"], "outputs": ["DAPA"], **kw}


def _step(rx, compounds=()):
    p = _count({"entities": {"compounds": list(compounds)}, "processes": {"reactions": [rx]}}, steps=_jn(rx["name"]))
    return next(e for e in p["elements"] if e["name"] == rx["name"]), p


def test_a_quote_that_names_only_the_enzyme_is_no_source_own_or_merged():
    comp = [{"name": "DAPA", "synonyms": ["DAPA"]}, {"name": "KAPA"}]
    e, p = _step(_rx(evidence=Q_ENZ), comp)
    assert not e["sourced"] and "only the enzyme" in e["reason"] and p["quote_names_only_enzyme"] == 1
    e, p = _step(_rx(evidence="not in the paper at all, invented here", evidence_quotes=[{"reaction": "c", "quote": Q_ENZ}]), comp)
    assert not e["sourced"] and "only the enzyme" in e["reason"]
    e, _ = _step(_rx(evidence=Q_OK), comp)
    assert e["sourced"] and e["tier"] == 1
    e, _ = _step(_rx(evidence=Q_ENZ, evidence_quotes=[{"reaction": "c", "quote": Q_OK}]), comp)
    assert e["sourced"]


def test_a_quote_not_in_the_paper_is_not_listed_as_names_only_the_enzyme():
    e, p = _step(_rx(evidence="DAPA aminotransferase is something the paper never says"))
    assert not e["sourced"] and "only the enzyme" not in e["reason"] and p["quote_names_only_enzyme"] == 0


def test_the_papers_own_abbreviation_names_the_molecule():
    comp = [{"name": "artemisinic alcohol"}, {"name": "artemisinic aldehyde"}]
    rx = {"name": "AOH to AAld (ADH1)", "inputs": ["artemisinic alcohol"], "outputs": ["artemisinic aldehyde"],
          "evidence": "Artemisinic alcohol (AOH) can further be oxidized to artemisinic aldehyde by ADH1"}
    assert _step(rx, comp)[0]["sourced"]
    rx["evidence"] = "AOH is then converted by the enzyme ADH1 efficiently in yeast"   # only the abbreviation the paper defines
    assert _step(rx, comp)[0]["sourced"]
    assert not _step({**rx, "inputs": ["amino acid"], "outputs": ["x"], "name": "other"}, comp + [{"name": "amino acid"}])[0]["sourced"]


def test_the_shared_reader_takes_both_forms_and_refuses_an_ambiguous_one():
    class E:
        def __init__(self, key, *aliases):
            self.key, self.aliases = key, list(aliases)
    ok, bad = PN.paper_abbreviations(PAPER, [E("a", "artemisinic alcohol"), E("b", "amino acid"), E("c", "ascorbic acid")])
    assert ok.get("AOH") == "a" and "AA" in bad and "AA" not in ok


def test_drawn_name_tries_the_whole_name_before_the_cuts():
    pay = {"entities": {"compounds": [{"name": "Kdo-lipid A (LpxL product)"}, {"name": "Kdo-lipid A"}]}}
    node = '<g class="n compound" data-ent="compound" data-comp="cyt"><title>Kdo-lipid A (LpxL product) - known place: inner membrane [compound]</title><rect/></g>'
    p = _count(pay, nodes=node)
    assert [e["name"] for e in p["elements"] if e["kind"] == "species"] == ["Kdo-lipid A (LpxL product)"]


# ---- round 7 (review 6): the reader must not tie a wrong name
class E:
    def __init__(self, key, *aliases):
        self.key, self.aliases = key, list(aliases)


def _pairs(text, *ents):
    return PN.paper_abbreviations(text, list(ents))


def test_a_name_that_is_only_the_tail_of_a_longer_name_is_not_tied():
    assert _pairs("cyclic GMP (cGMP) is made from GTP. GMP is another.", E("g", "guanosine monophosphate", "GMP"), E("c", "cyclic GMP"))[0].get("GMP") is None
    assert _pairs("L-ornithine-L-aspartate (LOLA) is given.", E("a", "aspartate"))[0] == {}
    assert _pairs("It is made from 2-methylallyl pyrophosphate (DMAPP) in plants.", E("p", "pyrophosphate"))[0] == {}
    assert _pairs("7-keto-8-aminopelargonic acid (KAPA) is made.", E("a", "aminopelargonic acid"))[0] == {}
    assert _pairs("inducible nitric oxide synthase (iNOS) is high.", E("n", "NOS"))[0] == {}


def test_what_follows_a_name_in_brackets_must_fit_its_letters():
    assert _pairs("The amount of SN-38 glucuronide (HPLC) was read, and biotin (Fig2) rose.", E("g", "SN-38 glucuronide"), E("b", "biotin"))[0] == {}
    ok = _pairs("estrone (E1) and demethylmenaquinone (DMK) and thiamine diphosphate (ThDP) rose.", E("a", "estrone"), E("b", "demethylmenaquinone"), E("c", "thiamine diphosphate"))[0]
    assert ok == {"E1": "a", "DMK": "b", "ThDP": "c"}


def test_an_abbreviation_with_two_meanings_is_refused_in_every_writing():
    a = E("a", "N-acetylglutamate")
    for text in ("N-acetylglutamate (NAG) activates CPS1. N-acetylglucosamine (NAG) is in the wall.",
                 "N-acetylglutamate (NAG) activates CPS1. NAG (N-acetylglucosamine) is in the wall.",
                 "N-acetylglutamate (NAG) activates CPS1. Abbreviations: NAG, N-acetylglucosamine; NO, nitric oxide."):
        assert _pairs(text, a)[0] == {}, text
    assert _pairs("artemisinic acid (AA) is kept. AA (arachidonic acid) is bad.", E("x", "artemisinic acid"))[0] == {}
    assert _pairs("dihydroartemisinic acid (DHAA) is kept; dehydroascorbic acid (DHAA) is another.", E("x", "dihydroartemisinic acid"))[0] == {}
    assert _pairs("artemisinic alcohol (AOH) is kept, and AOH is oxidised.", E("x", "artemisinic alcohol"))[0] == {"AOH": "x"}


def test_a_name_of_three_characters_is_compared_with_its_case():
    names = S.MainNames(["NO", "nitric oxide"])
    assert not S._mentions("There was no significant change in the level of eNOS protein", names)
    assert S._mentions("NO levels rose in the cell", names)
    assert S._mentions("nitric oxide levels rose", names)


def test_the_reason_says_what_is_true():
    gsa = {"name": "GSA to ALA", "inputs": ["glutamate-1-semialdehyde"], "outputs": ["5-aminolevulinate"], "evidence": "GSA is converted to ALA by GSA aminotransferase in the chloroplast"}
    e, p = _step(gsa, [{"name": "glutamate-1-semialdehyde"}, {"name": "5-aminolevulinate"}])
    assert not e["sourced"] and "no known participant" in e["reason"] and "only the enzyme" not in e["reason"]
    assert p["quote_names_no_known_participant"] == 1 and p["quote_names_only_enzyme"] == 0
    assert not e.get("quote_names_only_enzyme")


def test_the_brackets_of_a_rows_own_name_are_a_synonym_but_a_mutation_is_not():
    ok = _pairs("The gene AaDHAADH (P26L) was increased. Irinotecan (CPT-11) is a prodrug.", E("p", "AaDHAADH(P26L)"), E("i", "irinotecan (CPT-11)"))[0]
    assert ok == {"CPT-11": "i"}
