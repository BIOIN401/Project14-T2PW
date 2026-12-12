"""OQ-40: the Rhea anchoring stage (``t2pw.service.final_payload_reactions``), offline.

Every answer comes from ``tests/data/oq40/recorded.json``: real Rhea (JSON search) and ChEBI (compound) answers recorded on
2026-12-10 for the BioW (pimelate => pimeloyl-CoA, RHEA:14781) and BioB (dethiobiotin => biotin, generic RHEA:22060) steps of the
biotin study pathway, plus the ChEBI entries of ATP, ADP, ATP(4-) and the pimelate / pimeloyl-CoA families. ChEBI records are trimmed to
the fields ``clean_model.fill.sources.chebi_compound`` reads. The two-candidate and the imbalance tests edit a recorded Rhea answer
(a second copy of the record under another id; a record with diphosphate removed): those two answers are synthetic and say so.
No network, no LLM (the one fake ``chat_fn`` below is a function in this file). The stage is OFF in code (``T2PW_RHEA_ANCHORING``); the autouse
fixture turns it on, and one test proves the default."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from t2pw.clean_model.fill.cache import Cache, request_key
from t2pw.clean_model.fill.http import FetchError
from t2pw.clean_model.fill import sources as S
from t2pw.service import final_payload_reactions as R
from t2pw.service import final_payload_stages as ST

DATA = Path(__file__).parent / "data" / "oq40" / "recorded.json"
TODAY = "2026-12-10"


@pytest.fixture(autouse=True)
def _switch_on(monkeypatch):
    monkeypatch.setenv(R.SWITCH, "1")


class Fake:
    """Replays the recorded answers; a request that was not recorded is a FetchError (an unrecorded question is a test bug)."""
    refused = 0
    circuit_open = False

    def __init__(self, extra=None):
        self.map = {request_key("json", e["url"], e["params"] or None): e["value"] for e in json.loads(DATA.read_text(encoding="utf-8"))}
        self.map.update(extra or {})
        self.calls = []

    def get_json(self, url, params=None):
        self.calls.append((url, params))
        k = request_key("json", url, params)
        if k not in self.map:
            raise FetchError(f"not recorded: {url} {params}")
        return copy.deepcopy(self.map[k])

    get_text = get_json


class Dead(Fake):
    """A fetcher whose budget is spent: every request is refused."""

    def get_json(self, url, params=None):
        self.refused += 1
        raise FetchError("budget exhausted")


def ctx(fetcher, **kw):
    return {"fetcher": fetcher, "cache": Cache(folder=None), "today": TODAY, "chat_fn": None, "offline": True, "state": None, "organism": "", **kw}


def _cmp(name, chebi, *syn):
    return {"name": name, "class": "compound", "chebi_id": chebi, "mapped_ids": {"chebi": chebi}, "synonyms": list(syn),
            "element_states": [{"biological_state": "cytoplasmic state"}]}


def biow(inputs=("pimelic acid",), outputs=("pimeloyl-CoA",)):
    """The biotin run's BioW step as the paper states it: no cofactor anywhere."""
    return {
        "entities": {
            "compounds": [_cmp("pimelic acid", "30531", "Pimelic acid", "Pimelate", "Heptanedioic acid", "6-Carboxyhexanoate"),
                          _cmp("pimeloyl-CoA", "15504", "pimeloyl-coa", "6-Carboxyhexanoyl-CoA")],
            "proteins": [{"name": "BioW", "uniprot": "Q6GE10", "ec_numbers": ["6.2.1.14"], "mapped_ids": {"uniprot": "Q6GE10"}}],
            "protein_complexes": [{"name": "BioW complex", "components": [{"name": "BioW", "mapped_ids": {"uniprot": "Q6GE10"}}]}]},
        "processes": {"reactions": [{"name": "pimelic acid to pimeloyl-CoA (BioW)", "inputs": list(inputs), "outputs": list(outputs),
                                     "enzymes": [{"entity": "BioW complex"}], "biological_state": "cytoplasmic state",
                                     "evidence": "BioW converts pimelic acid to pimeloyl-CoA"}]}}


def biow_unidentified(outputs=("pimeloyl-CoA",)):
    """The same step with an enzyme that has no identifier: the record can only be found by its substrate and product."""
    p = biow(outputs=outputs)
    p["entities"]["proteins"], p["entities"]["protein_complexes"] = [{"name": "BioW"}], []
    p["processes"]["reactions"][0]["enzymes"] = [{"entity": "BioW"}]
    return p


def biob():
    return {
        "entities": {
            "compounds": [_cmp("dethiobiotin", "42280", "Dethiobiotin", "Desthiobiotin"), _cmp("glycogen", "15956", "Biotin", "D-Biotin", "Vitamin H")],
            "proteins": [{"name": "BioB", "uniprot": "Q6G6P6", "ec_numbers": ["2.8.1.6"], "mapped_ids": {"uniprot": "Q6G6P6"}}],
            "protein_complexes": [{"name": "BioB complex", "components": [{"name": "BioB", "mapped_ids": {"uniprot": "Q6G6P6"}}]}]},
        "processes": {"reactions": [{"name": "DTB to biotin (BioB)", "inputs": ["dethiobiotin"], "outputs": ["glycogen"],
                                     "enzymes": [{"entity": "BioB complex"}], "biological_state": "cytoplasmic state",
                                     "evidence": "BioB converts dethiobiotin to biotin"}]}}


def completion(payload):
    return payload["processes"]["reactions"][0]["completion"]


def test_specific_anchor_adds_the_cofactors_with_coefficients():
    p = biow()
    rep = R.anchor_reactions(p, ctx(Fake()))
    rx = p["processes"]["reactions"][0]
    c = rx["completion"]
    assert (c["source"], c["rhea_id"], c["ec"], c["orientation"], c["balance"], c["via_query"]) == ("rhea", "RHEA:14781", "6.2.1.14", "as_written", "balanced", "uniprot:Q6GE10")
    assert c["equation"] == "heptanedioate + ATP + CoA = 6-carboxyhexanoyl-CoA + AMP + diphosphate"
    assert rx["inputs"] == ["pimelic acid", "ATP", "CoA"] and rx["outputs"] == ["pimeloyl-CoA", "AMP", "diphosphate"]  # names only, paper's first
    parts = {(q["side"], q["name"]): q for q in c["participants"]}
    assert parts[("input", "ATP")]["chebi_id"] == "CHEBI:30616" and parts[("input", "ATP")]["added"] and not parts[("input", "ATP")]["stated_by_paper"]
    assert parts[("input", "heptanedioate")]["stated_by_paper"] and parts[("input", "heptanedioate")]["name_at_anchoring"] == "pimelic acid" and parts[("input", "heptanedioate")]["slot"] == 0
    assert (parts[("input", "ATP")]["slot"], parts[("output", "diphosphate")]["slot"]) == (1, 2) and R.current_name(p, rx, parts[("input", "ATP")]) == "ATP"
    assert all(q["coefficient"] == 1 for q in c["participants"]) and c["paper_only"] == []
    assert (rep["anchored_specific"], rep["anchored_generic"], rep["participants_added"], rep["model_calls"]) == (1, 0, 4, 0)
    new = {r["name"]: r for r in p["entities"]["compounds"]}
    assert {k: new["diphosphate"]["db_added"][k] for k in ("source", "accession", "chebi_id")} == {"source": "rhea", "accession": "RHEA:14781", "chebi_id": "CHEBI:33019"}
    assert new["ATP"]["chebi_id"] == "30616" and new["ATP"]["element_states"] == [{"biological_state": "cytoplasmic state"}]
    lin = new["ATP"]["provenance_lineage"][0]
    assert lin["origin"] == "database_grounded" and {s["source_id"] for s in lin["sources"]} == {"RHEA:14781", "CHEBI:30616"}
    assert "RHEA:14781" in {s["source_id"] for s in rx["provenance_lineage"][-1]["sources"]}
    assert (c["enzyme"], c["enzyme_basis"], c["enzymes_stated"]) == ("BioW complex", "identifier", ["BioW complex"])
    assert "pimelic acid" in rx["inputs"] and len([r for r in p["entities"]["compounds"] if r["name"] == "pimelic acid"]) == 1  # nothing renamed, nothing duplicated


def test_coefficient_two_lives_in_the_completion_only():
    p = biob()
    R.anchor_reactions(p, ctx(Fake()))
    rx = p["processes"]["reactions"][0]
    by = {(q["side"], q["name"]): q for q in rx["completion"]["participants"]}
    assert by[("input", "S-adenosyl-L-methionine")]["coefficient"] == 2 and by[("output", "5'-deoxyadenosine")]["coefficient"] == 2
    assert rx["inputs"] == ["dethiobiotin", "S-adenosyl-L-methionine"] and rx["outputs"] == ["glycogen", "5'-deoxyadenosine", "L-methionine"]  # names, no coefficients


def test_generic_record_adds_only_the_concrete_molecules():
    p = biob()
    R.anchor_reactions(p, ctx(Fake()))
    rx = p["processes"]["reactions"][0]
    c = rx["completion"]
    assert c["source"] == "rhea_generic" and c["rhea_id"] == "RHEA:22060" and c["balance"].startswith("not_checked")
    assert {q["name"] for q in c["participants"] if q["added"]} == {"S-adenosyl-L-methionine", "5'-deoxyadenosine", "L-methionine"}
    assert {q["name"] for q in c["placeholders_not_added"]} == {"(sulfur carrier)-SH", "reduced [2Fe-2S]-[ferredoxin]", "(sulfur carrier)-H", "oxidized [2Fe-2S]-[ferredoxin]"}
    assert not any("ferredoxin" in n or "sulfur carrier" in n for n in rx["inputs"] + rx["outputs"])
    assert not any("ferredoxin" in str(r.get("name")) for r in p["entities"]["compounds"])


def test_a_stated_participant_on_the_wrong_side_blocks_the_anchor():
    p = biow(outputs=("pimeloyl-CoA", "ATP"))  # the paper has ATP as a product: the record consumes it
    before = copy.deepcopy(p)
    rep = R.anchor_reactions(p, ctx(Fake()))
    c = completion(p)
    assert c["source"] == "none" and c["reason"] == "no_fitting_record" and "other side" in c["detail"]
    assert p["processes"]["reactions"][0]["inputs"] == before["processes"]["reactions"][0]["inputs"]
    assert p["processes"]["reactions"][0]["outputs"] == ["pimeloyl-CoA", "ATP"] and p["entities"] == before["entities"]
    assert rep["anchored_specific"] == 0 and rep["not_anchored"] == {"no_fitting_record": 1}


def test_a_stated_cofactor_the_record_replaces_with_its_pair_partner_blocks_the_anchor():
    p = biow(outputs=("pimeloyl-CoA", "ADP"))  # the record releases AMP and diphosphate: ADP is a different reaction
    R.anchor_reactions(p, ctx(Fake()))
    c = completion(p)
    assert c["source"] == "none" and "same cofactor pair" in c["detail"]
    assert p["processes"]["reactions"][0]["outputs"] == ["pimeloyl-CoA", "ADP"]


def test_a_stated_cofactor_the_record_has_on_the_right_side_is_reused_not_duplicated():
    p = biow(inputs=("pimelic acid", "ATP"), outputs=("pimeloyl-CoA", "AMP"))
    R.anchor_reactions(p, ctx(Fake()))
    rx = p["processes"]["reactions"][0]
    assert rx["completion"]["source"] == "rhea"
    assert rx["inputs"] == ["pimelic acid", "ATP", "CoA"] and rx["outputs"] == ["pimeloyl-CoA", "AMP", "diphosphate"]
    stated = {(q["side"], q["name"]) for q in rx["completion"]["participants"] if q["stated_by_paper"]}
    assert ("input", "ATP") in stated and ("output", "AMP") in stated


def test_a_stated_participant_the_record_lacks_is_kept_and_listed_when_the_enzyme_is_identified():
    p = biow(outputs=("pimeloyl-CoA", "carbon dioxide"))
    R.anchor_reactions(p, ctx(Fake()))
    rx = p["processes"]["reactions"][0]
    assert rx["completion"]["source"] == "rhea" and rx["completion"]["paper_only"] == [{"side": "output", "name_at_anchoring": "carbon dioxide", "slot": 1}]
    assert "carbon dioxide" in rx["outputs"] and rx["outputs"][:2] == ["pimeloyl-CoA", "carbon dioxide"]


def test_without_an_enzyme_identifier_only_a_record_with_every_stated_participant_anchors():
    p = biow_unidentified()
    R.anchor_reactions(p, ctx(Fake()))
    c = completion(p)
    assert c["source"] == "rhea" and c["via"] == "chebi_pair" and c["chosen_by"] == "only_fitting_record" and c["rhea_id"] == "RHEA:14781"
    assert (c["enzyme"], c["enzyme_basis"], c["enzymes_stated"]) == (None, "name_only", ["BioW"])  # an enzyme is named, none has an identifier
    nobody = biow_unidentified()
    nobody["processes"]["reactions"][0]["enzymes"] = []  # no enzyme at all: the pair is the only tie (an open question for the product owner)
    R.anchor_reactions(nobody, ctx(Fake()))
    c = completion(nobody)
    assert c["source"] == "rhea" and (c["enzyme"], c["enzyme_basis"], c["enzymes_stated"]) == (None, "none_stated", [])
    q = biow_unidentified(outputs=("pimeloyl-CoA", "carbon dioxide"))  # the paper says CO2, the record has none: no identifier to vouch for the record
    R.anchor_reactions(q, ctx(Fake()))
    c = completion(q)
    assert c["source"] == "none" and "lacks the stated" in c["detail"] and q["processes"]["reactions"][0]["outputs"] == ["pimeloyl-CoA", "carbon dioxide"]


def _two_records(fake: Fake):
    k = request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})
    one = fake.map[k]
    twin = copy.deepcopy(one["results"][0])
    twin["id"] = "99999"  # SYNTHETIC: a second approved record with the same participants, to make the choice ambiguous
    fake.map[k] = {"count": 2, "results": one["results"] + [twin]}
    return fake


def test_two_fitting_records_and_no_model_leave_the_reaction_unanchored_with_the_candidates():
    p = biow()
    before = copy.deepcopy(p)
    rep = R.anchor_reactions(p, ctx(_two_records(Fake())))
    c = completion(p)
    assert c["source"] == "none" and c["reason"] == "several_fitting_records"
    assert sorted(k["rhea_id"] for k in c["candidates"]) == ["RHEA:14781", "RHEA:99999"]
    assert p["processes"]["reactions"][0]["inputs"] == before["processes"]["reactions"][0]["inputs"] and p["entities"] == before["entities"]
    assert rep["multi_candidate"] == 1 and rep["model_calls"] == 0


@pytest.mark.parametrize("answer,anchored", [("RHEA:14781", True), ("none", False), ("RHEA:55555", False)])
def test_the_model_may_only_choose_among_the_listed_records(monkeypatch, answer, anchored):
    monkeypatch.delenv("T2PW_FINAL_PAYLOAD_BUDGET_S", raising=False)
    seen, kws = [], []

    def chat(messages, **kw):
        seen.append(messages[1]["content"])
        kws.append(kw)
        return json.dumps({"items": [{"id": 0, "choice": answer, "reason": "test"}]})

    p = biow()
    rep = R.anchor_reactions(p, ctx(_two_records(Fake()), chat_fn=chat, offline=False))
    c = completion(p)
    assert rep["model_calls"] == 1 and "RHEA:14781" in seen[0] and "RHEA:99999" in seen[0] and "BioW converts pimelic acid" in seen[0]
    assert (c["source"] == "rhea") is anchored
    assert kws[0]["stage_name"] == R.CHOICE_STAGE_NAME and kws[0]["max_tokens"] == R.CHOICE_MAX_TOKENS  # its own label and a one-id token limit
    from t2pw.service import final_payload_compartments as C
    assert kws[0]["model_env_var"] == R.CHOICE_MODEL_ENV_VAR == "OPENROUTER_RHEA_CHOICE_MODEL" != C.MODEL_ENV_VAR  # its own model, not the Stage-1 one
    if anchored:
        assert c["chosen_by"] == "model" and c["rhea_id"] == "RHEA:14781"
    else:
        assert c["reason"] == "several_fitting_records" and p["processes"]["reactions"][0]["inputs"] == ["pimelic acid"]


def test_an_unbalanced_record_undoes_the_anchor():
    fake = Fake()
    k = request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})
    rec = fake.map[k]["results"][0]
    # SYNTHETIC: the recorded record with its diphosphate removed (heptanedioate + ATP + CoA = 6-carboxyhexanoyl-CoA + AMP)
    rec["htmlequation"] = rec["htmlequation"].rsplit(" + ", 1)[0]
    rec["equation"] = rec["equation"].rsplit(" + ", 1)[0]
    p = biow()
    before = copy.deepcopy(p)
    R.anchor_reactions(p, ctx(fake))
    c = completion(p)
    assert c["source"] == "none" and "imbalanced" in c["detail"]
    assert p["processes"]["reactions"][0]["inputs"] == ["pimelic acid"] and p["entities"] == before["entities"]


def test_offline_with_an_empty_cache_changes_nothing():
    for fetcher in (None, Dead()):
        p = biow()
        before = copy.deepcopy(p)
        rep = R.anchor_reactions(p, ctx(fetcher))
        assert p == before and "completion" not in p["processes"]["reactions"][0]
        assert rep["anchored_specific"] == rep["anchored_generic"] == rep["participants_added"] == 0
        assert rep["unavailable"] == 1 and "no Rhea lookup was answered" in rep["note"]


def test_no_reactions_is_a_noop():
    p = {"entities": {"compounds": []}}
    assert R.anchor_reactions(p, ctx(Fake()))["skipped"] == "no_reactions" and p == {"entities": {"compounds": []}}


def test_a_warm_cache_answers_without_a_fetcher_and_gives_the_same_payload():
    cache = Cache(folder=None)
    a = biow()
    R.anchor_reactions(a, {**ctx(Fake()), "cache": cache})
    b = biow()
    rep = R.anchor_reactions(b, {**ctx(None), "cache": cache})
    assert b == a and rep["net"]["requests"] == 0 and rep["net"]["cache_hits"] > 0


def test_idempotent_alone_and_in_the_stage_list():
    for make in (biow, biob):
        p = make()
        R.anchor_reactions(p, ctx(Fake()))
        once = copy.deepcopy(p)
        rep2 = R.anchor_reactions(p, ctx(Fake()))
        assert p == once and rep2["already_anchored"] == 1 and rep2["participants_added"] == 0
    assert ("reaction_anchoring", R.anchor_reactions) in ST.STAGES
    assert ST.non_idempotent_stages(biow(), ctx(Fake())) == []


def test_not_anchored_reactions_are_left_exactly_as_they_were_and_idempotent():
    p = biow(outputs=("pimeloyl-CoA", "ATP"))
    R.anchor_reactions(p, ctx(Fake()))
    once = copy.deepcopy(p)
    R.anchor_reactions(p, ctx(Fake()))
    assert p == once


def test_spontaneous_and_side_only_steps_are_not_anchored():
    p = biow()
    p["processes"]["reactions"][0]["spontaneous"] = True
    R.anchor_reactions(p, ctx(Fake()))
    assert "completion" not in p["processes"]["reactions"][0]  # nothing was asked of Rhea at all: the payload is as it was
    side_only = biow(inputs=("ATP",), outputs=("ADP",))
    R.anchor_reactions(side_only, ctx(Fake()))
    assert "completion" not in side_only["processes"]["reactions"][0]


# ---- same_molecule ---------------------------------------------------------------------------------------------------------

def _family():
    net = R._Net(Fake(), Cache(folder=None), TODAY)
    return R._Chebi(net).family


def test_same_molecule_on_neutral_and_charged_ids():
    fam = _family()
    assert R.same_molecule("CHEBI:15422", "CHEBI:30616") is None                      # as they stand: different ids
    assert R.same_molecule("CHEBI:15422", "CHEBI:30616", family=fam) == "chebi_family"  # ATP and ATP(4-): conjugates
    assert R.same_molecule(15422, 15422) == "chebi_id"
    assert R.same_molecule({"ids": ["CHEBI:30531"]}, {"ids": [36165]}, family=fam) == "chebi_family"  # pimelic acid, heptanedioate(2-)
    assert R.same_molecule("CHEBI:15422", "CHEBI:16761", family=fam) is None           # ATP is not ADP


def test_same_molecule_is_the_stages_identity_function():
    run = _run_with(_doc(32682, "L-arginine", "C6H14N4O2", ("is a", 29016)), _doc(29016, "arginine", "C6H14N4O2"))
    chebi = dict(family=run.chebi.family, parents=run.chebi.parents, skeleton=run.chebi.skeleton)
    arg, l_arg = {"ids": ["29016"], "names": ["arginine"]}, {"ids": ["32682"], "names": ["L-arginine"]}
    assert R.same_molecule("arginine", "L-arginine") is None                          # names only, no ChEBI behind it
    assert R.same_molecule(arg, l_arg, **chebi) == R.same_molecule(l_arg, arg, **chebi) == "generic_parent"
    part = run.part({"coef": 1, "name": "L-arginine", "molid": "chebi:32682", "location": ""})
    assert run.match(R.Mol(label="arginine", row=None, ids=["29016"], names={"arginine"}), part) == "generic_parent"  # what the stage decides
    side = {"ids": [], "names": ["atp"], "cur": "atp"}
    assert R.same_molecule(side, {"ids": [], "names": ["ATP(4-)"], "cur": "atp"}) == "currency_family"
    assert R.same_molecule(side, {"ids": ["29016"], "names": ["atp"]}) is None       # a side molecule never matches a main molecule


def test_same_molecule_on_names():
    assert R.same_molecule("ATP(4-)", "atp") == "name"
    assert R.same_molecule("L-Methionine", "l methionine") == "name"
    assert R.same_molecule("α-ketoglutarate", "alpha-ketoglutarate") == "name"
    assert R.same_molecule({"names": ["Pimelate", "Pimelic acid"]}, "pimelic acid") == "name"
    assert R.same_molecule("ATP", "ADP") is None
    assert R.same_molecule("Pi", "pi") is None  # a name under three characters is never evidence
    assert R.same_molecule("", "") is None and R.same_molecule(None, "x") is None
    assert R.same_molecule("L-arginine", "arginine") is None  # not stereo-aware by itself: the stage uses ChEBI's parent link for that


# ---- identity through ChEBI's own relations (small hand-made ChEBI answers: SYNTHETIC) ------------------------------------------

def _doc(i, name, formula, *rels):
    return {"id": i, "chebi_accession": f"CHEBI:{i}", "name": name, "ascii_name": name, "chemical_data": {"formula": formula, "charge": 0},
            "default_structure": {}, "names": {},
            "ontology_relations": {"outgoing_relations": [{"relation_type": t, "init_id": i, "final_id": j} for t, j in rels], "incoming_relations": []}}


def _run_with(*docs):
    extra = {request_key("json", f"{S.CHEBI}{d['id']}/", None): d for d in docs}
    net = R._Net(Fake(extra), Cache(folder=None), TODAY)
    return R._Run({"entities": {"compounds": []}}, net, R._Chebi(net))


def test_a_parent_entry_counts_only_when_it_has_the_same_atoms():
    run = _run_with(_doc(32682, "L-arginine", "C6H14N4O2", ("is a", 29016), ("is a", 33709)), _doc(29016, "arginine", "C6H14N4O2"), _doc(33709, "amino acid", ""))
    part = run.part({"coef": 1, "name": "L-arginine", "molid": "chebi:32682", "location": ""})
    assert run.match(R.Mol(label="arginine", row=None, ids=["29016"], names={"arginine"}), part) == "generic_parent"  # same atoms, no stereo
    assert run.match(R.Mol(label="amino acid", row=None, ids=["33709"], names={"aminoacid"}), part) is None            # a class is not the molecule


def test_one_sided_conjugate_links_still_join_two_forms():
    # ChEBI lists a conjugate pair on one entry only: 12575 says it is the base of 21549, which itself lists 17533 and 44337
    run = _run_with(_doc(12575, "N-acetyl-L-glutamate(2-)", "C7H9NO5", ("is conjugate base of", 21549)),
                    _doc(21549, "N-acetyl-L-glutamic acid", "C7H11NO5"), _doc(44337, "N-acetyl-L-glutamate(1-)", "C7H10NO5", ("is conjugate base of", 21549)))
    part = run.part({"coef": 1, "name": "N-acetyl-L-glutamate", "molid": "chebi:44337", "location": ""})
    assert run.match(R.Mol(label="N-Acetyl-L-glutamic acid", row=None, ids=["12575"], names={"nacetyllglutamicacid"}), part) == "chebi_family"


# ---- a name is not enough: the same atoms ------------------------------------------------------------------------------------

def test_a_name_match_needs_the_same_heavy_atom_skeleton():
    # SYNTHETIC: ChEBI entry 222 (a hexose) carries "lactate" as a synonym by mistake; the payload's lactate is entry 111 (C3H6O3)
    wrong = _doc(222, "glucose", "C6H12O6")
    wrong["names"] = {"SYNONYM": [{"name": "lactate"}]}
    right = _doc(333, "L-lactic acid", "C3H6O3")
    right["names"] = {"SYNONYM": [{"name": "lactate"}]}
    run = _run_with(wrong, right, _doc(111, "lactic acid", "C3H6O3"))
    lactate = R.Mol(label="lactate", row=None, ids=["111"], names={"lactate"})
    assert run.match(lactate, run.part({"coef": 1, "name": "glucose", "molid": "chebi:222", "location": ""})) is None
    assert run.match(lactate, run.part({"coef": 1, "name": "(S)-lactate", "molid": "chebi:333", "location": ""})) == "name"
    no_id = R.Mol(label="L-lactate", row=None, ids=[], names={"lactate"})  # nothing to compare the atoms of: a name alone is not enough for the stage
    assert run.match(no_id, run.part({"coef": 1, "name": "(S)-lactate", "molid": "chebi:333", "location": ""})) is None
    sk = run.chebi.skeleton
    assert R.same_molecule({"ids": ["111"], "names": ["lactate"]}, {"ids": ["222"], "names": ["lactate"]}) == "name"            # plain names: as before
    assert R.same_molecule({"ids": ["111"], "names": ["lactate"]}, {"ids": ["222"], "names": ["lactate"]}, skeleton=sk) is None  # with ChEBI behind it: no


# ---- direction ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("how", ["evidence_checks", "review_reasons"])
@pytest.mark.parametrize("check", ["evidence_names_no_participant", "evidence_is_pathway_name", "evidence_not_in_paper", "no_evidence"])
def test_a_step_whose_direction_has_no_evidence_is_not_anchored_and_rhea_is_not_asked(check, how):
    p = biow()
    rx = p["processes"]["reactions"][0]
    if how == "evidence_checks":
        rx["evidence_checks"] = [{"kind": "reaction", "check": check, "detail": "x"}]
    else:
        rx["review_reasons"] = [f"{check}: the quote names none of ['a'] (D-W24 6, L8)"]
    before = copy.deepcopy(p)
    fake = Fake()
    rep = R.anchor_reactions(p, ctx(fake))
    assert rep["not_anchored"] == {"direction_not_evidenced": 1} and rep["details"][0]["reason"] == "direction_not_evidenced"
    assert fake.calls == [] and p == before  # Rhea was not asked, so (like every answer that needs no Rhea lookup) nothing is written


def test_a_missing_quote_is_no_evidence_but_an_unrelated_flag_does_not_block():
    p = biow()
    del p["processes"]["reactions"][0]["evidence"]
    rep = R.anchor_reactions(p, ctx(Fake()))
    assert rep["details"][0]["reason"] == "direction_not_evidenced" and "completion" not in p["processes"]["reactions"][0]
    q = biow()
    rx = q["processes"]["reactions"][0]
    rx["evidence_checks"] = [{"kind": "reaction", "check": "step_skips_intermediate", "detail": "x"},
                             {"kind": "enzyme", "check": "enzyme_not_tied_to_step", "detail": "y"}]
    rx["review_reasons"] = ["step_skips_intermediate: x (D-W24 6, L8)", "compartment_not_stated: z"]
    R.anchor_reactions(q, ctx(Fake()))
    assert completion(q)["source"] == "rhea"


# ---- lineage: the paper label stays ------------------------------------------------------------------------------------------

def test_anchoring_keeps_the_paper_label_of_a_reaction_without_lineage():
    from t2pw.vision.payload import build_big_payload, row_provenance
    from t2pw.vision.view import PAPER_ONLY, view
    p = biow()
    rx = p["processes"]["reactions"][0]
    kinds = lambda r: [x["kind"] for x in row_provenance(r, {}, "paper")]  # noqa: E731
    assert kinds(rx) == ["paper"]
    base = copy.deepcopy(p)
    R.anchor_reactions(p, ctx(Fake()))
    assert rx["completion"]["source"] == "rhea" and kinds(rx) == ["paper", "database"]
    assert [e["origin"] for e in rx["provenance_lineage"]] == ["paper_stated", "database_grounded"]
    names = lambda q: [r["name"] for r in view(build_big_payload(q), PAPER_ONLY)["processes"]["reactions"]]  # noqa: E731
    assert names(base) == names(p) == ["pimelic acid to pimeloyl-CoA (BioW)"]  # the paper-only drawing keeps the reaction
    p2 = copy.deepcopy(p)
    R.anchor_reactions(p2, ctx(Fake()))
    assert p2 == p  # and a second run adds no second implicit entry


def test_a_reaction_with_lineage_gets_one_more_entry_and_a_rag_reaction_keeps_its_label():
    from t2pw.vision.payload import row_provenance
    p = biow()
    rx = p["processes"]["reactions"][0]
    rx["provenance_lineage"] = [{"stage": "paper_extraction", "origin": "paper_stated", "support": "direct", "paper_explicit": "explicit", "reason": "stated",
                                 "review_required": False, "uncertainty": "", "sources": [{"source_id": "PMC1", "source_type": "paper", "uri": "", "locator": ""}]}]
    R.anchor_reactions(p, ctx(Fake()))
    assert [e["origin"] for e in rx["provenance_lineage"]] == ["paper_stated", "database_grounded"]
    q = biow()
    qx = q["processes"]["reactions"][0]
    qx["rag_provenance"] = {"source_id": "seed_paper", "source_type": "paper"}
    assert [x["kind"] for x in row_provenance(qx, {}, "paper")] == ["other_paper"]
    R.anchor_reactions(q, ctx(Fake()))
    assert [x["kind"] for x in row_provenance(qx, {}, "paper")] == ["other_paper", "database"]


# ---- the list of candidates must be the whole list --------------------------------------------------------------------------

def _two_enzymes():
    p = biow()
    p["entities"]["proteins"].append({"name": "BioW2", "uniprot": "Q9XXX1", "mapped_ids": {"uniprot": "Q9XXX1"}})
    p["entities"]["protein_complexes"][0]["components"].append({"name": "BioW2", "mapped_ids": {"uniprot": "Q9XXX1"}})
    return p


def test_an_unanswered_query_of_the_deciding_tier_means_not_anchored():
    fake = Fake()
    k1 = request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})
    twin = copy.deepcopy(fake.map[k1]["results"][0])
    twin["id"] = "99999"  # SYNTHETIC second fitting record for the second enzyme
    k2 = request_key("json", S.RHEA, {"query": "uniprot:Q9XXX1", "format": "json"})
    answered = _two_enzymes()
    R.anchor_reactions(answered, ctx(Fake({k2: {"count": 1, "results": [twin]}})))
    assert completion(answered)["reason"] == "several_fitting_records"
    failed = _two_enzymes()
    rep = R.anchor_reactions(failed, ctx(Fake()))  # the second accession was not recorded: that request fails, like a spent budget
    c = completion(failed)
    assert c["source"] == "none" and c["reason"] == "candidates_incomplete" and "uniprot:Q9XXX1: no answer" in c["detail"]
    assert [x["rhea_id"] for x in c["candidates"]] == ["RHEA:14781"] and rep["not_anchored"] == {"candidates_incomplete": 1}
    assert failed["processes"]["reactions"][0]["inputs"] == ["pimelic acid"] and failed["entities"] == _two_enzymes()["entities"]
    again = copy.deepcopy(failed)  # not final: the next run, with the answer, anchors or declines on the whole list
    R.anchor_reactions(again, ctx(Fake({k2: {"count": 0, "results": []}})))
    assert completion(again)["source"] == "rhea"


def _pair_keys():
    f = Fake()
    R.anchor_reactions(biow_unidentified(), ctx(f))
    return [(u, q) for u, q in f.calls if q and " " in str(q.get("query", "")) and q.get("limit")]


def test_an_answer_cut_at_its_limit_means_not_anchored():
    keys = _pair_keys()
    assert keys and all(q["limit"] == 50 for _, q in keys)
    fake = Fake()
    fit = fake.map[request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})]["results"][0]
    for url, q in keys:
        filler = []
        for i in range(49):  # SYNTHETIC: records that cannot fit (a draft status), so that the one real record plus them are exactly the limit
            r = copy.deepcopy(fit)
            r["id"], r["status"] = str(90000 + i), "preliminary"
            filler.append(r)
        fake.map[request_key("json", url, q)] = {"count": 50, "results": [fit] + filler}
    p = biow_unidentified()
    rep = R.anchor_reactions(p, ctx(fake))
    c = completion(p)
    assert c["source"] == "none" and c["reason"] == "candidates_incomplete" and "stops at its limit of 50" in c["detail"]
    assert rep["not_anchored"] == {"candidates_incomplete": 1} and p["processes"]["reactions"][0]["inputs"] == ["pimelic acid"]
    short = Fake()  # control: the same answers one record shorter than the limit are complete
    for url, q in keys:
        k = request_key("json", url, q)
        short.map[k] = {"count": 49, "results": fake.map[k]["results"][:49]}  # the record and 48 fillers
    r = biow_unidentified()
    R.anchor_reactions(r, ctx(short))
    assert completion(r)["source"] == "rhea"


def test_uniprot_and_ec_answers_are_not_cut_by_the_stage_so_a_long_one_is_complete():
    fake = Fake()
    k = request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})
    rec = fake.map[k]["results"][0]
    padding = []
    for i in range(150):  # Rhea sends every record when no limit is passed (6877 for water on 2026-12-10)
        r = copy.deepcopy(rec)
        r["id"], r["status"] = str(80000 + i), "preliminary"
        padding.append(r)
    fake.map[k] = {"count": 151, "results": [rec] + padding}
    p = biow()
    R.anchor_reactions(p, ctx(fake))
    assert completion(p)["source"] == "rhea"
    assert not any("limit" in q for _, q in fake.calls if q and str(q.get("query", "")).startswith("uniprot"))


# ---- a class placeholder in a generic record -----------------------------------------------------------------------------------

def _part(chebi, name, coef=""):
    return f'<span class="participant"><span class="stoichiometry">{coef}</span><a data-molid="chebi:{chebi}">{name}</a><span class="location"></span></span>'


def test_a_stated_molecule_matches_a_class_placeholder_through_is_a_and_only_concrete_molecules_are_added():
    # SYNTHETIC end to end: "an alcohol + NAD+ = an aldehyde + NADH + H+" (a generic record), ethanol -> acetaldehyde with an enzyme that has an accession
    docs = [_doc(16236, "ethanol", "C2H6O", ("is a", 30879)), _doc(30879, "alcohol", "ROH"), _doc(15343, "acetaldehyde", "C2H4O", ("is a", 17478)),
            _doc(17478, "aldehyde", "RCHO"), _doc(57540, "NAD(+)", "C21H26N7O14P2"), _doc(57945, "NADH(2-)", "C21H27N7O14P2"), _doc(15378, "hydron", "H")]
    docs[1]["default_structure"] = {"is_r_group": True}
    docs[3]["default_structure"] = {"is_r_group": True}
    html = " + ".join([_part(30879, "an alcohol"), _part(57540, "NAD<small><sup>+</sup></small>")]) + " = " + " + ".join(
        [_part(17478, "an aldehyde"), _part(57945, "NADH"), _part(15378, "H<small><sup>+</sup></small>")])
    rec = {"id": "70001", "equation": "an alcohol + NAD(+) = an aldehyde + NADH + H(+)", "status": "approved", "balanced": False, "transport": False, "htmlequation": html}
    extra = {request_key("json", f"{S.CHEBI}{d['id']}/", None): d for d in docs}
    extra[request_key("json", S.RHEA, {"query": "uniprot:P00330", "format": "json"})] = {"count": 1, "results": [rec]}
    p = {"entities": {"compounds": [_cmp("ethanol", "16236", "Ethanol"), _cmp("acetaldehyde", "15343", "Acetaldehyde")],
                      "proteins": [{"name": "ADH1", "uniprot": "P00330", "mapped_ids": {"uniprot": "P00330"}}]},
         "processes": {"reactions": [{"name": "ethanol oxidation (ADH1)", "inputs": ["ethanol"], "outputs": ["acetaldehyde"], "enzymes": [{"entity": "ADH1"}],
                                      "biological_state": "cytoplasmic state", "evidence": "ADH1 oxidises ethanol to acetaldehyde"}]}}
    R.anchor_reactions(p, ctx(Fake(extra)))
    rx = p["processes"]["reactions"][0]
    c = rx["completion"]
    assert c["source"] == "rhea_generic" and c["rhea_id"] == "RHEA:70001" and c["balance"].startswith("not_checked") and c["enzyme"] == "ADH1"
    by = {(q["side"], q["name"]): q for q in c["participants"]}
    assert by[("input", "an alcohol")]["matched_by"] == "chebi_class" and by[("input", "an alcohol")]["name_at_anchoring"] == "ethanol" and by[("input", "an alcohol")]["placeholder"]
    assert by[("output", "an aldehyde")]["matched_by"] == "chebi_class" and by[("output", "an aldehyde")]["name_at_anchoring"] == "acetaldehyde"
    assert {q["name"] for q in c["participants"] if q["added"]} == {"NAD+", "NADH", "H+"}
    assert rx["inputs"] == ["ethanol", "NAD+"] and rx["outputs"] == ["acetaldehyde", "NADH", "H+"]   # the class participants are the stated molecules, never added as rows
    assert not any(r["name"] in ("an alcohol", "an aldehyde") for r in p["entities"]["compounds"]) and c["placeholders_not_added"] == []


# ---- the rest of review 1 ----------------------------------------------------------------------------------------------------

def test_the_stage_is_off_in_code_and_leaves_the_payload_alone(monkeypatch):
    monkeypatch.delenv(R.SWITCH, raising=False)
    p = biow()
    before = copy.deepcopy(p)
    fake = Fake()
    assert R.anchor_reactions(p, ctx(fake)) == {"skipped": "switch_off", "switch": R.SWITCH}
    assert p == before and fake.calls == []
    for off in ("", "0", "false", "off"):
        monkeypatch.setenv(R.SWITCH, off)
        assert not R.anchoring_enabled()
    monkeypatch.setenv(R.SWITCH, "True")
    assert R.anchoring_enabled()


def test_new_rows_carry_no_markup_in_their_synonyms():
    doc = _doc(15378, "hydron", "H")
    doc["names"] = {"SYNONYM": [{"name": "H<small><sup>+</small></sup>"}, {"name": "proton"}, {"name": "<small>L</small>-methionine"}]}
    run = _run_with(doc)
    row = R._new_row(run, {"chebi": "15378", "name": "H+"}, "RHEA:1", None)
    assert "<" not in " ".join(row["synonyms"]) and "proton" in row["synonyms"] and "L-methionine" in row["synonyms"] and "H+" in row["synonyms"] + [row["name"]]


def test_a_failure_after_the_first_write_leaves_the_reaction_as_it_was(monkeypatch):
    p = biow()
    before = copy.deepcopy(p)

    def boom(*a, **k):
        raise RuntimeError("lineage store down")

    monkeypatch.setattr(R.LIN, "record", boom)
    rep = R.anchor_reactions(p, ctx(Fake()))
    assert rep["unavailable"] == 1 and rep["errors"] == 1 and rep["anchored_specific"] == 0 and rep["participants_added"] == 0
    assert p == before  # no completion, no inputs or outputs, no new compound rows, no locations


# ---- review 2: an unanswered ChEBI look-up, a renamed row, two enzymes ---------------------------------------------------------

def _twin_on_another_coa_id():
    """(query key, Rhea answer, ChEBI key, ChEBI answer): the real RHEA:14781 and a SYNTHETIC twin RHEA:99999 whose CoA participant is
    ChEBI 999001, a copy of CoA's record under another id. Whether the twin fits depends on one more ChEBI look-up."""
    base = Fake()
    k = request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})
    rec = base.map[k]["results"][0]
    twin = copy.deepcopy(rec)
    twin["id"] = "99999"
    assert twin["htmlequation"].count('data-molid="chebi:57287"') == 1
    twin["htmlequation"] = twin["htmlequation"].replace('data-molid="chebi:57287"', 'data-molid="chebi:999001"')
    coa = copy.deepcopy(base.map[request_key("json", f"{S.CHEBI}57287/", None)])
    coa["id"] = 999001
    return k, {"count": 2, "results": [rec, twin]}, request_key("json", f"{S.CHEBI}999001/", None), coa


def test_a_chebi_lookup_that_goes_unanswered_never_leaves_a_rival_record_unjudged():
    k, answer, kc, coa = _twin_on_another_coa_id()
    control = biow()  # ChEBI answers: the twin fits as well, two fitting records and no model
    R.anchor_reactions(control, ctx(Fake({k: answer, kc: coa})))
    assert completion(control)["reason"] == "several_fitting_records"
    gap = biow()  # ChEBI 999001 does not answer: the twin could not be judged, so RHEA:14781 is not "the only fitting record"
    before = copy.deepcopy(gap)
    rep = R.anchor_reactions(gap, ctx(Fake({k: answer})))
    c = completion(gap)
    assert c["source"] == "none" and c["reason"] == "candidates_incomplete" and "ChEBI did not answer" in c["detail"]
    assert rep["not_anchored"] == {"candidates_incomplete": 1} and rep["participants_added"] == 0
    assert gap["processes"]["reactions"][0]["inputs"] == ["pimelic acid"] and gap["entities"] == before["entities"]
    again = copy.deepcopy(gap)  # not final: the next run, with the answer, judges the whole list
    again["processes"]["reactions"][0].pop("completion")
    R.anchor_reactions(again, ctx(Fake({k: answer, kc: coa})))
    assert completion(again)["reason"] == "several_fitting_records"


def test_the_gap_is_counted_for_every_reaction_that_uses_a_remembered_answer():
    k, answer, kc, coa = _twin_on_another_coa_id()
    p = biow()
    second = copy.deepcopy(p["processes"]["reactions"][0])
    second["name"] = "the same step again"
    p["processes"]["reactions"].append(second)
    rep = R.anchor_reactions(p, ctx(Fake({k: answer})))
    assert rep["not_anchored"] == {"candidates_incomplete": 2} and rep["anchored_specific"] == 0 and rep["participants_added"] == 0


class Quiet(Fake):
    """The recorded answers; any other request is "not found" (None), as the rest of the final-payload chain expects of a fetcher."""

    def get_json(self, url, params=None):
        try:
            return super().get_json(url, params)
        except FetchError:
            return None


def _through_the_seam(monkeypatch, payload, resolve):
    import t2pw.service.final_payload as FP
    monkeypatch.setenv("T2PW_FINAL_PAYLOAD", "1")
    monkeypatch.delenv("T2PW_OUTPUT_STAGES", raising=False)
    monkeypatch.setattr(ST, "STAGES", [("reaction_anchoring", R.anchor_reactions)])
    return FP.prefreeze_with_final_fill(payload, resolve, {"likely_organism": "Homo sapiens"}, {}, fetcher=Quiet(), cache=Cache(folder=None), today=TODAY)


RENAMES = {"ATP": "Adenosine 5'-triphosphate", "pimelic acid": "Pimelic acid", "diphosphate": "Pyrophosphate", "carbon dioxide": "Carbon dioxide"}


def _renaming_resolver(payload):
    """What the pre-freeze resolver does to a name (``prefreeze_resolution``): the row is renamed (the old name kept as ``raw_name``
    and a synonym) and every reference in ``inputs`` / ``outputs`` / the location rows is rewritten in place. ``completion`` is unknown to it."""
    for row in payload["entities"]["compounds"]:
        if row["name"] in RENAMES:
            row.setdefault("raw_name", row["name"])
            row["synonyms"] = list(row.get("synonyms") or []) + [row["name"]]
            row["name"] = RENAMES[row["name"]]
    for rx in payload["processes"]["reactions"]:
        for key in ("inputs", "outputs"):
            rx[key][:] = [RENAMES.get(n, n) for n in rx[key]]
    for loc in payload.get("element_locations", {}).get("compound_locations", []):
        loc["compound"] = RENAMES.get(loc["compound"], loc["compound"])
    return {"renamed": sorted(RENAMES)}


def test_a_participant_label_survives_a_rename_by_the_resolver_through_the_seam(monkeypatch):
    p = biow(outputs=("pimeloyl-CoA", "carbon dioxide"))
    p["entities"]["compounds"].append({"name": "carbon dioxide", "class": "compound"})  # the resolver renames rows, and the references with them
    _res, rep = _through_the_seam(monkeypatch, p, _renaming_resolver)
    rx = p["processes"]["reactions"][0]
    c = rx["completion"]
    assert c["source"] == "rhea" and rep["output_stages"]["reaction_anchoring"]["participants_added"] == 4
    rows = [r["name"] for r in p["entities"]["compounds"]]
    assert "Adenosine 5'-triphosphate" in rows and "ATP" not in rows and "Pimelic acid" in rows  # the resolver did rename
    for e in c["participants"] + c["paper_only"]:
        names = rx["inputs" if e["side"] == "input" else "outputs"]
        now = R.current_name(p, rx, e)
        assert now is not None and names.count(now) == 1, e  # one entry of inputs / outputs, and only one
    for e in c["participants"]:
        if e["added"] or e["stated_by_paper"]:
            assert rows.count(R.current_name(p, rx, e)) == 1, e  # and one compound row under that name
    by = {(e["side"], e["name"]): e for e in c["participants"]}
    assert R.current_name(p, rx, by[("input", "ATP")]) == "Adenosine 5'-triphosphate" and by[("input", "ATP")]["name_at_anchoring"] == "ATP"
    assert R.current_name(p, rx, by[("input", "heptanedioate")]) == "Pimelic acid" and by[("input", "heptanedioate")]["stated_by_paper"]
    assert R.current_name(p, rx, c["paper_only"][0]) == "Carbon dioxide"
    for side in ("input", "output"):  # one slot per participant
        slots = [e["slot"] for e in c["participants"] if e["side"] == side and e["slot"] is not None]
        assert len(slots) == len(set(slots))


def test_a_resolver_that_refuses_the_stages_change_leaves_no_completion_behind(monkeypatch):
    from t2pw.pwml.prefreeze_resolution import PrefreezeResolutionError

    def refuse_the_additions(payload):
        if "ATP" in payload["processes"]["reactions"][0]["inputs"]:
            raise PrefreezeResolutionError("c", "refused")
        return {"ok": True}

    p = biow()
    res, rep = _through_the_seam(monkeypatch, p, refuse_the_additions)
    rx = p["processes"]["reactions"][0]
    assert res == {"ok": True} and "PrefreezeResolutionError" in rep["output_stages_rolled_back_after_resolver_error"]
    assert rx["inputs"] == ["pimelic acid"] and rx["outputs"] == ["pimeloyl-CoA"] and "completion" not in rx
    assert not [r for r in p["entities"]["compounds"] if r.get("db_added")] and len(p["entities"]["compounds"]) == 2


def _step_with_a_second_enzyme():
    p = biow()
    p["entities"]["proteins"].append({"name": "BioX", "uniprot": "Q9XXX2", "mapped_ids": {"uniprot": "Q9XXX2"}})
    p["entities"]["protein_complexes"].append({"name": "BioX complex", "components": [{"name": "BioX", "mapped_ids": {"uniprot": "Q9XXX2"}}]})
    p["processes"]["reactions"][0]["enzymes"].append({"entity": "BioX complex"})
    return p


def test_a_step_is_not_anchored_when_another_identified_enzyme_has_no_fitting_record():
    k2 = request_key("json", S.RHEA, {"query": "uniprot:Q9XXX2", "format": "json"})
    record = copy.deepcopy(Fake().map[request_key("json", S.RHEA, {"query": "uniprot:Q6GE10", "format": "json"})])
    both = _step_with_a_second_enzyme()  # BioX's own accession leads to the same record: both enzymes vouch for it
    R.anchor_reactions(both, ctx(Fake({k2: record})))
    c = completion(both)
    assert c["source"] == "rhea" and c["enzyme"] == "BioW complex" and c["enzymes_stated"] == ["BioW complex", "BioX complex"]
    one = _step_with_a_second_enzyme()  # BioX has no record at all: the chemistry would be drawn on an enzyme it does not belong to
    before = copy.deepcopy(one)
    rep = R.anchor_reactions(one, ctx(Fake({k2: {"count": 0, "results": []}})))
    c = completion(one)
    assert c["source"] == "none" and c["reason"] == "enzymes_disagree" and "BioX complex" in c["detail"] and "BioW complex" in c["detail"]
    assert rep["not_anchored"] == {"enzymes_disagree": 1} and one["processes"]["reactions"][0]["inputs"] == ["pimelic acid"]
    assert one["entities"] == before["entities"] and [x["rhea_id"] for x in c["candidates"]] == ["RHEA:14781"]


# ---- review 3: the slot is trusted only while the entry still is that molecule; a remembered gap; enzymes never asked ----------------

def test_current_name_is_none_when_the_slot_no_longer_holds_that_molecule():
    p = biow()
    R.anchor_reactions(p, ctx(Fake()))
    rx = p["processes"]["reactions"][0]
    by = {(e["side"], e["name"]): e for e in completion(p)["participants"]}
    atp, coa = by[("input", "ATP")], by[("input", "CoA")]
    assert R.current_name(p, rx, atp) == "ATP" and R.current_name(p, rx, coa) == "CoA"
    rx["inputs"][atp["slot"]], rx["inputs"][coa["slot"]] = rx["inputs"][coa["slot"]], rx["inputs"][atp["slot"]]  # a later step reorders the list
    assert R.current_name(p, rx, atp) is None and R.current_name(p, rx, coa) is None  # never the other molecule's name
    rx["inputs"][atp["slot"]], rx["inputs"][coa["slot"]] = rx["inputs"][coa["slot"]], rx["inputs"][atp["slot"]]
    del rx["inputs"][atp["slot"]]  # a step drops a participant: the slot now holds CoA, or is past the end
    assert R.current_name(p, rx, atp) is None and R.current_name(p, rx, {**coa, "slot": 99}) is None
    p2 = biow()
    R.anchor_reactions(p2, ctx(Fake()))
    row = next(r for r in p2["entities"]["compounds"] if r["name"] == "ATP")  # a rename keeps the old name in raw_name or the synonyms: still ATP
    row["name"], row["raw_name"] = "Adenosine 5'-triphosphate", "ATP"
    p2["processes"]["reactions"][0]["inputs"][1] = "Adenosine 5'-triphosphate"
    e = next(x for x in completion(p2)["participants"] if x["name"] == "ATP")
    assert R.current_name(p2, p2["processes"]["reactions"][0], e) == "Adenosine 5'-triphosphate"
    row["raw_name"], row["synonyms"] = "something else", []  # the row no longer knows ATP: not this molecule
    assert R.current_name(p2, p2["processes"]["reactions"][0], e) is None


def test_a_gap_found_in_an_earlier_reaction_is_still_a_gap_for_a_reaction_that_reuses_its_answers():
    # The stated molecule's own ChEBI id (999006) is unanswered. Reaction 1 meets the gap while it identifies the molecule and
    # matches it; reaction 2 gets the identification and the match from memory and must count the same gap (it would otherwise read as
    # "no fitting record", a settled answer about records that were never judged).
    p = biow()
    p["entities"]["compounds"][0]["chebi_id"] = "999006"
    p["entities"]["compounds"][0]["mapped_ids"] = {"chebi": "999006"}
    second = copy.deepcopy(p["processes"]["reactions"][0])
    second["name"] = "the same step again"
    p["processes"]["reactions"].append(second)
    rep = R.anchor_reactions(p, ctx(Fake()))
    assert [r["completion"]["reason"] for r in p["processes"]["reactions"]] == ["candidates_incomplete", "candidates_incomplete"], rep["details"]
    assert rep["not_anchored"] == {"candidates_incomplete": 2} and rep["participants_added"] == 0


def _rk(query):
    return request_key("json", S.RHEA, {"query": query, "format": "json"})


def _step_with_enzymes(*extra):
    """BioW plus more enzymes; extra = (name, {"uniprot": ...} or {"ec_numbers": [...]}). Each is a complex of one protein."""
    p = biow()
    for name, ident in extra:
        ids = {"mapped_ids": {"uniprot": ident["uniprot"]}} if "uniprot" in ident else {}
        p["entities"]["proteins"].append({"name": name, **ident, **ids})
        p["entities"]["protein_complexes"].append({"name": f"{name} complex", "components": [{"name": name, **ids}]})
        p["processes"]["reactions"][0]["enzymes"].append({"entity": f"{name} complex"})
    return p


EMPTY = {"count": 0, "results": []}


def test_an_enzyme_with_only_an_ec_number_is_asked_even_when_the_accession_tier_already_found_the_record():
    record = Fake().map[_rk("uniprot:Q6GE10")]
    agree = _step_with_enzymes(("BioX", {"ec_numbers": ["1.1.1.1"]}))
    R.anchor_reactions(agree, ctx(Fake({_rk("ec:1.1.1.1"): copy.deepcopy(record)})))
    assert completion(agree)["source"] == "rhea" and completion(agree)["enzyme"] == "BioW complex"
    veto = _step_with_enzymes(("BioX", {"ec_numbers": ["1.1.1.1"]}))
    fake = Fake({_rk("ec:1.1.1.1"): EMPTY})
    rep = R.anchor_reactions(veto, ctx(fake))
    c = completion(veto)
    assert c["reason"] == "enzymes_disagree" and "BioX complex" in c["detail"] and rep["participants_added"] == 0
    assert veto["processes"]["reactions"][0]["inputs"] == ["pimelic acid"]
    assert [q["query"] for _u, q in fake.calls if q and "query" in q][:2] == ["uniprot:Q6GE10", "ec:1.1.1.1"]
    unknown = _step_with_enzymes(("BioX", {"ec_numbers": ["1.1.1.1"]}))  # its EC query is not answered: not agreement, not anchored
    R.anchor_reactions(unknown, ctx(Fake()))
    assert completion(unknown)["reason"] == "candidates_incomplete" and "ec:1.1.1.1: no answer" in completion(unknown)["detail"]
    assert unknown["processes"]["reactions"][0]["inputs"] == ["pimelic acid"]


def test_enzymes_past_the_query_caps_are_judged_too():
    record = Fake().map[_rk("uniprot:Q6GE10")]
    xs = [(f"BioX{i}", {"uniprot": f"Q9XXX{i}"}) for i in range(1, 6)]  # 6 accessions in all: the main loop asks the first four
    answers = {_rk(f"uniprot:Q9XXX{i}"): copy.deepcopy(record) for i in range(1, 5)}
    all_agree = _step_with_enzymes(*xs)
    R.anchor_reactions(all_agree, ctx(Fake({**answers, _rk("uniprot:Q9XXX5"): copy.deepcopy(record)})))
    assert completion(all_agree)["source"] == "rhea"
    last_disagrees = _step_with_enzymes(*xs)
    R.anchor_reactions(last_disagrees, ctx(Fake({**answers, _rk("uniprot:Q9XXX5"): EMPTY})))
    assert completion(last_disagrees)["reason"] == "enzymes_disagree" and "BioX5 complex" in completion(last_disagrees)["detail"]
    never_answered = _step_with_enzymes(*xs)
    R.anchor_reactions(never_answered, ctx(Fake(answers)))
    assert completion(never_answered)["reason"] == "candidates_incomplete"


# ---- review 4: each of the three places that count a remembered gap again is needed on its own ------------------------------------
# A look-up that went unanswered is counted every time an answer that depends on it is used (_Chebi.family, _Run.mol, _Run._memo). The
# three lines are not redundant: each test below builds a gap that reaches the second reaction through ONE of them only, and fails when
# only that line is removed (checked on three single-line mutants of the module).

def _again(p, label=None, product=None):
    """One more copy of reaction 0, the same step again. ``label`` / ``product`` replace the stated substrate / product by another
    name of the same compound row."""
    rx = copy.deepcopy(p["processes"]["reactions"][0])
    rx["name"] = f"the same step again {len(p['processes']['reactions'])}"
    if label:
        rx["inputs"] = [label if n == "pimelic acid" else n for n in rx["inputs"]]
    if product:
        rx["outputs"] = [product if n == "pimeloyl-CoA" else n for n in rx["outputs"]]
    p["processes"]["reactions"].append(rx)
    return p


def _reasons(p):
    return [(r.get("completion") or {}).get("reason") for r in p["processes"]["reactions"]]


class NoOls(Fake):
    """The recorded answers, but the ChEBI look-up by name (OLS4) is never answered."""

    def get_json(self, url, params=None):
        if url == S.OLS4:
            self.calls.append((url, params))
            raise FetchError("OLS4 unanswered")
        return super().get_json(url, params)


def test_a_name_lookup_that_goes_unanswered_is_a_gap_for_every_reaction_that_reuses_the_molecule():
    # "pimelic acid" has no ChEBI id on its row, so ChEBI is asked for it by name; OLS4 does not answer. Reaction 1 meets the gap in
    # _Run.mol. Reaction 2 gets the molecule from the Mol memo: no ChEBI request is made again, so the remembered count (Mol.gap, added
    # back in mol()) is the only way it learns that the molecule is unidentified. Without it reaction 2 reads "no_fitting_record", a
    # settled answer about records that were never judged against a molecule nobody could identify. A THIRD identical reaction is there
    # because a "count the gap on the first reuse only" fault would still tell reaction 2 and then go silent for reaction 3 (review 5).
    p = _again(_again(biow()))
    row = p["entities"]["compounds"][0]
    row.pop("chebi_id"), row.pop("mapped_ids")
    rep = R.anchor_reactions(p, ctx(NoOls()))
    assert _reasons(p) == ["candidates_incomplete"] * 3, rep["details"]
    assert rep["not_anchored"] == {"candidates_incomplete": 3} and rep["participants_added"] == 0


def _rival_joined_to_the_substrate_through_one_entry():
    """SYNTHETIC. The real RHEA:14781 plus a twin RHEA:99999 whose substrate is ChEBI 999002 (a copy of heptanedioate(2-) under another
    id and name, with no synonyms). 999002 is the same molecule as pimelic acid (30531) only through ChEBI entry 999777 ("is conjugate
    base of" 30531). Returns (the Rhea key, the Rhea answer, the three ChEBI answers by key, the key of 999777).
    With 999777 answered the twin fits as well as the real record (two fitting records); with 999777 unanswered it cannot be joined to
    pimelic acid, does not fit, and RHEA:14781 looks like the only fitting record."""
    base = Fake()
    k = _rk("uniprot:Q6GE10")
    rec = base.map[k]["results"][0]
    twin = copy.deepcopy(rec)
    twin["id"] = "99999"
    old = 'data-molid="chebi:36165">heptanedioate<'
    assert twin["htmlequation"].count(old) == 1
    twin["htmlequation"] = twin["htmlequation"].replace(old, 'data-molid="chebi:999002">twin dioate<')
    doc = copy.deepcopy(base.map[request_key("json", f"{S.CHEBI}36165/", None)])
    doc.update(id=999002, chebi_accession="CHEBI:999002", name="twin dioate", ascii_name="twin dioate", names={})
    doc["ontology_relations"] = {"outgoing_relations": [{"relation_type": "is conjugate base of", "init_id": 999002, "final_id": 999777}], "incoming_relations": []}
    link = _doc(999777, "twin dioate(1-)", "C7H11O4", ("is conjugate base of", 30531))
    docs = {request_key("json", f"{S.CHEBI}{d['id']}/", None): d for d in (doc, link)}
    return k, {"count": 2, "results": [rec, twin]}, docs, request_key("json", f"{S.CHEBI}999777/", None)


def _ran(p, extra):
    rep = R.anchor_reactions(p, ctx(Fake(extra)))
    return rep, _reasons(p)


def test_a_gap_met_inside_a_remembered_match_is_a_gap_for_the_reaction_that_reuses_it():
    # The same two reactions, word for word. Reaction 1 judges the twin: the match of pimelic acid with 999002 needs the family of
    # 999002, which needs 999777, which does not answer. Reaction 2 gets that match from the match memo (_Run._memo): neither
    # _Chebi.family nor any ChEBI request is made again, so the count stored with the memoised match is the only way it learns of the gap.
    # Without it reaction 2 anchors RHEA:14781 as "the only fitting record" on the twin's missing judgement, and adds ATP, CoA, AMP and
    # diphosphate; with every answer present neither reaction is anchored (two records fit).
    # Three identical reactions: the memoised count must be added on EVERY reuse, not only the first.
    k, answer, docs, link = _rival_joined_to_the_substrate_through_one_entry()
    full = _again(_again(biow()))
    _rep, why = _ran(full, {k: answer, **docs})
    assert why == ["several_fitting_records"] * 3  # control: the full answers
    gap = _again(_again(biow()))
    rep, why = _ran(gap, {k: answer, **{a: b for a, b in docs.items() if a != link}})
    assert why == ["candidates_incomplete"] * 3, rep["details"]
    assert rep["anchored_specific"] == 0 and rep["participants_added"] == 0 and len(gap["entities"]["compounds"]) == 2


def test_a_gap_met_inside_a_remembered_family_is_a_gap_for_the_reaction_that_reuses_it():
    # Reactions 2 and 3 state the same two rows under other names, on BOTH sides: no match of theirs is in the match memo, so each is
    # judged again, and that judgement asks for the family of 999002, which _Chebi remembers from reaction 1 together with the one
    # look-up (999777) that did not answer. Only the count kept with the remembered family (_Chebi.family) tells them about it, on every
    # reuse. Both sides are renamed because the twin's substrate is also matched against the stated PRODUCT: a reaction that kept
    # "pimeloyl-CoA" would get the gap through the match memo and hide a family count that is lost after its first reuse (review 5 left
    # that "first reuse only" fault alive with a three-reaction variant that renamed the substrate alone; traced in OQ-41's RESULT).
    k, answer, docs, link = _rival_joined_to_the_substrate_through_one_entry()

    def three():
        p = biow()
        p["entities"]["compounds"][1]["synonyms"].append("Pimeloyl coenzyme A")
        return _again(_again(p, "Pimelate", "6-Carboxyhexanoyl-CoA"), "Heptanedioic acid", "Pimeloyl coenzyme A")

    full = three()
    _rep, why = _ran(full, {k: answer, **docs})
    assert why == ["several_fitting_records"] * 3  # control: the full answers
    gap = three()
    rep, why = _ran(gap, {k: answer, **{a: b for a, b in docs.items() if a != link}})
    assert why == ["candidates_incomplete"] * 3, rep["details"]
    assert rep["anchored_specific"] == 0 and rep["participants_added"] == 0 and len(gap["entities"]["compounds"]) == 2
