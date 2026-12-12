"""F2 review 5 (ruled): EVERY step quote (its own and a merged copy's) must name a main input, output or cargo; a name directly followed by an
enzyme word is the enzyme's name. The paper's own abbreviations count as names. drawn_name tries the whole name first."""
from t2pw.service import paper_names as PN
from t2pw.vision.checks import source_count as S

PAPER = ("BioA (DAPA aminotransferase) is needed. BioA converts KAPA to DAPA in the cytosol. "
         "Artemisinic alcohol (AOH) can further be oxidized to artemisinic aldehyde by ADH1. "
         "AOH is then converted by the enzyme ADH1 efficiently in yeast. Amino acid (AA) pools are low. Ascorbic acid (AA) is a cofactor.")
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
