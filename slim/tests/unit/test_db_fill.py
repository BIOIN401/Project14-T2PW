"""Job 6 (ERRORS.md F2 and E1): fill from databases when the paper is silent. Offline, built from the real cases.

F2: a step with no place gets its enzyme's UniProt compartment when it is exactly one; never over a paper place.
E1: with a sure Rhea match (one fit through an enzyme or EC id, no LLM tie-break) the record's other molecules are
added, marked "from Rhea"; an unsure match only notes them. Nothing the paper stated is removed or changed.
"""
from t2pw_slim.lookup import db_place
from t2pw_slim.lookup.rhea import fill
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Place, Protein, Reaction

from sample import FakeFetcher, FakeLLM


def uniprot(*locations):
    return {"comments": [{"commentType": "SUBCELLULAR LOCATION",
                          "subcellularLocations": [{"location": {"value": v}} for v in locations]},
                         {"commentType": "FUNCTION", "texts": []}]}


def melatonin(place=None):
    """A melatonin-like step: serotonin to N-acetylserotonin, enzyme with a UniProt entry, no place stated."""
    pw = Pathway(name="Melatonin biosynthesis", organism="Homo sapiens", taxon=9606)
    pw.compounds += [Compound(id="c1", name="serotonin"), Compound(id="c2", name="N-acetylserotonin")]
    pw.proteins.append(Protein(id="p1", name="serotonin N-acetyltransferase", uniprot="Q16613"))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], enzymes=["p1"],
                                 place=place))
    return pw


def test_f2_one_location_gives_the_place_marked_from_uniprot():
    pw = melatonin()
    f = FakeFetcher({"Q16613.json": uniprot("Cytoplasm")})
    assert db_place.fill(pw, f) == ["r1"]
    r = pw.reactions[0]
    assert r.place == "cytosol" and r.place_inferred and r.place_from == "UniProt Q16613"
    assert not r.evidence  # a place source is not a step source (job 94): checks/off_route.py reads database evidence as one
    pl = pw.place("cytosol")
    assert pl is not None and pl.go == "GO:0005829" and pl.evidence[0].db == "UniProt"
    assert any("Place from UniProt Q16613" in n.text for n in pw.notes)
    assert "cc_subcellular_location" in f.calls[0]  # only the location field is asked for
    assert [p for p in pw.check() if "no evidence" not in p] == []  # the fixtures give the paper parts no evidence


def test_f2_two_locations_set_nothing_and_note_them():
    pw = melatonin()
    db_place.fill(pw, FakeFetcher({"Q16613.json": uniprot("Cytoplasm", "Mitochondrion")}))
    r = pw.reactions[0]
    assert r.place is None and not r.place_inferred and r.place_from is None and not pw.places
    assert any("Cytoplasm, Mitochondrion" in n.text and "no place was set" in n.text for n in pw.notes)


def test_f2_unknown_location_sets_nothing():
    pw = melatonin()
    db_place.fill(pw, FakeFetcher({"Q16613.json": uniprot("Cell projection, cilium")}))
    assert pw.reactions[0].place is None and any("no place was set" in n.text for n in pw.notes)


def test_f2_paper_place_is_never_overwritten():
    pw = melatonin(place="plastid")
    pw.places.append(Place(key="plastid", name="Plastid", evidence=[Evidence(kind="paper", paper="PMID:1", quote="q")]))
    f = FakeFetcher({"Q16613.json": uniprot("Cytoplasm")})
    assert db_place.fill(pw, f) == []
    r = pw.reactions[0]
    assert r.place == "plastid" and not r.place_inferred and r.place_from is None and not f.calls


def test_f2_neighbour_place_is_never_overwritten():
    pw = melatonin(place="mitochondrion")
    pw.reactions[0].place_inferred = True  # set by build/place_infer.py
    assert db_place.fill(pw, FakeFetcher({"Q16613.json": uniprot("Cytoplasm")})) == []
    assert pw.reactions[0].place == "mitochondrion"


# E1 ------------------------------------------------------------------------------------------------------------------
def part(coef, molid, name):
    return (f'<span class="participant"><span class="stoichiometry">{coef}</span><a data-molid="{molid}">{name}</a>'
            f'<span class="location"></span></span>')


def record(rid, left, right):
    return {"id": rid, "equation": "eq", "htmlequation": " + ".join(left) + " = " + " + ".join(right),
            "status": "Approved", "balanced": True, "transport": False}


# tyramine + H2O + O2 = 4-hydroxyphenylacetaldehyde + H2O2 + NH4(+)   (amine oxidase, EC 1.4.3.21)
AMINE_OX = record(25517, [part("", "chebi:327995", "tyramine"), part("", "chebi:15377", "H2O"),
                          part("", "chebi:15379", "O2")],
                  [part("", "chebi:15621", "(4-hydroxyphenyl)acetaldehyde"), part("", "chebi:16240", "hydrogen peroxide"),
                   part("", "chebi:28938", "NH4(+)")])


def tyrosol():
    pw = Pathway(name="Tyrosol biosynthesis", organism="Olea europaea")
    pw.compounds += [Compound(id="c1", name="tyramine", chebi="CHEBI:327995"),
                     Compound(id="c2", name="4-hydroxyphenylacetaldehyde", chebi="CHEBI:15621")]
    pw.proteins.append(Protein(id="p1", name="primary amine oxidase", ec=["1.4.3.21"]))
    pw.reactions.append(Reaction(id="r1", inputs=[Participant("c1", 2.0)], outputs=[Participant("c2")], enzymes=["p1"]))
    return pw


def names(pw, ps):
    return [pw.compound(p.ref).name for p in ps]


def test_e1_sure_match_adds_hydrogen_peroxide_from_rhea():
    pw = tyrosol()
    fill(pw, FakeFetcher({"ec:1.4.3.21": {"results": [AMINE_OX]}}), FakeLLM({}))
    r = pw.reactions[0]
    assert r.rhea == "RHEA:25517"
    assert "hydrogen peroxide" in names(pw, r.outputs)
    h2o2 = next(c for c in pw.compounds if c.name == "hydrogen peroxide")
    assert h2o2.chebi == "CHEBI:16240" and not h2o2.side
    assert any(e.db == "Rhea" and e.note == "from Rhea RHEA:25517" for e in h2o2.evidence)
    assert h2o2.id in pw.run["rhea_added"]["r1"]  # the drawing marks it as added by Rhea
    assert [p for p in pw.check() if "no evidence" not in p] == []  # the fixtures give the paper parts no evidence


def test_e1_paper_molecules_are_kept_and_not_changed():
    pw = tyrosol()
    fill(pw, FakeFetcher({"ec:1.4.3.21": {"results": [AMINE_OX]}}), FakeLLM({}))
    r = pw.reactions[0]
    assert r.inputs[0].ref == "c1" and r.inputs[0].coef == 2.0  # paper coefficient untouched
    assert r.outputs[0].ref == "c2" and [c.name for c in pw.compounds[:2]] == ["tyramine", "4-hydroxyphenylacetaldehyde"]
    assert all(p.ref in {x.ref for x in r.inputs + r.outputs} for p in (Participant("c1"), Participant("c2")))


def test_e1_a_molecule_the_step_already_names_is_not_added_twice():
    pw = tyrosol()
    pw.compounds.append(Compound(id="c3", name="Hydrogen peroxide"))  # paper names it, no id
    pw.reactions[0].outputs.append(Participant("c3"))
    fill(pw, FakeFetcher({"ec:1.4.3.21": {"results": [AMINE_OX]}}), FakeLLM({}))
    out = names(pw, pw.reactions[0].outputs)
    assert sum(1 for n in out if n.lower() == "hydrogen peroxide") == 1
    assert sum(1 for c in pw.compounds if c.name.lower() == "hydrogen peroxide") == 1


def test_e1_unsure_tied_match_only_notes():
    twin = dict(AMINE_OX, id=25518)
    pw = tyrosol()
    llm = FakeLLM({"rhea-pick": {"pick": "RHEA:25517", "why": "same"}})
    fill(pw, FakeFetcher({"ec:1.4.3.21": {"results": [AMINE_OX, twin]}}), llm)
    r = pw.reactions[0]
    assert r.rhea == "RHEA:25517" and llm.asked  # picked, but only by the LLM
    assert "hydrogen peroxide" not in names(pw, r.outputs)
    assert not any(c.name == "hydrogen peroxide" for c in pw.compounds)
    assert any('"hydrogen peroxide"' in n.text and "was not added" in n.text for n in pw.notes)
    assert "r1" not in pw.run["rhea_added"] or all(pw.compound(c).name != "hydrogen peroxide"
                                                  for c in pw.run["rhea_added"]["r1"])


def test_e1_single_fit_found_only_by_a_chebi_pair_only_notes():
    pw = tyrosol()
    pw.proteins.clear()
    pw.reactions[0].enzymes.clear()  # no enzyme, no EC: Rhea is asked by the ChEBI pair
    llm = FakeLLM({"rhea-pick": {"pick": "RHEA:25517", "why": "x"}})
    fill(pw, FakeFetcher({"chebi:327995 chebi:15621": {"results": [AMINE_OX]}}), llm)
    r = pw.reactions[0]
    assert r.rhea == "RHEA:25517" and llm.asked
    assert "hydrogen peroxide" not in names(pw, r.outputs)
    assert any('"hydrogen peroxide"' in n.text for n in pw.notes)


def test_e1_paper_molecule_without_an_id_is_not_drawn_twice():
    """tyramine -> 4-HPAA (no id) + hydrogen peroxide: the record's (4-hydroxyphenyl)acetaldehyde is the paper's 4-HPAA."""
    pw = tyrosol()
    pw.compounds[1] = Compound(id="c2", name="4-HPAA")  # no ChEBI id
    pw.compounds.append(Compound(id="c3", name="hydrogen peroxide", chebi="CHEBI:16240"))
    pw.reactions[0].outputs.append(Participant("c3"))
    fill(pw, FakeFetcher({"ec:1.4.3.21": {"results": [AMINE_OX]}}), FakeLLM({}))
    r = pw.reactions[0]
    assert r.rhea == "RHEA:25517"
    assert names(pw, r.outputs)[:2] == ["4-HPAA", "hydrogen peroxide"]  # NH4(+) is a side molecule and still added
    assert not any("acetaldehyde" in c.name for c in pw.compounds)
    assert any("may be the same one" in n.text for n in pw.notes)


def test_e1_compound_for_reuses_a_paper_compound_by_folded_name():
    from t2pw_slim.lookup.rhea import _compound_for
    pw = tyrosol()
    pw.compounds[1] = Compound(id="c2", name="4-hydroxyphenylacetaldehyde")  # no id
    c = _compound_for(pw, {"molid": "chebi:15621", "name": "(4-hydroxyphenyl)acetaldehyde"}, {})
    assert c.id == "c2" and len(pw.compounds) == 2
