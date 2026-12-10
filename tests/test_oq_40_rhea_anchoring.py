"""OQ-40: the Rhea anchoring stage (``t2pw.service.final_payload_reactions``), offline.

Every answer comes from ``tests/data/oq40/recorded.json``: real Rhea (JSON search) and ChEBI (compound) answers recorded on
2026-12-10 for the BioW (pimelate => pimeloyl-CoA, RHEA:14781) and BioB (dethiobiotin => biotin, generic RHEA:22060) steps of the
biotin study pathway, plus the ChEBI entries of ATP, ADP, ATP(4-) and the pimelate / pimeloyl-CoA families. ChEBI records are trimmed to
the fields ``clean_model.fill.sources.chebi_compound`` reads. The two-candidate and the imbalance tests edit a recorded Rhea answer
(a second copy of the record under another id; a record with diphosphate removed): those two answers are synthetic and say so.
No network, no LLM (the one fake ``chat_fn`` below is a function in this file)."""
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
                                     "enzymes": [{"entity": "BioB complex"}], "biological_state": "cytoplasmic state"}]}}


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
    assert parts[("input", "heptanedioate")]["stated_by_paper"] and parts[("input", "heptanedioate")]["payload_name"] == "pimelic acid"
    assert all(q["coefficient"] == 1 for q in c["participants"]) and c["paper_only"] == []
    assert (rep["anchored_specific"], rep["anchored_generic"], rep["participants_added"], rep["model_calls"]) == (1, 0, 4, 0)
    new = {r["name"]: r for r in p["entities"]["compounds"]}
    assert {k: new["diphosphate"]["db_added"][k] for k in ("source", "accession", "chebi_id")} == {"source": "rhea", "accession": "RHEA:14781", "chebi_id": "CHEBI:33019"}
    assert new["ATP"]["chebi_id"] == "30616" and new["ATP"]["element_states"] == [{"biological_state": "cytoplasmic state"}]
    lin = new["ATP"]["provenance_lineage"][0]
    assert lin["origin"] == "database_grounded" and {s["source_id"] for s in lin["sources"]} == {"RHEA:14781", "CHEBI:30616"}
    assert "RHEA:14781" in {s["source_id"] for s in rx["provenance_lineage"][-1]["sources"]}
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
    assert rx["completion"]["source"] == "rhea" and rx["completion"]["paper_only"] == [{"side": "output", "name": "carbon dioxide"}]
    assert "carbon dioxide" in rx["outputs"] and rx["outputs"][:2] == ["pimeloyl-CoA", "carbon dioxide"]


def test_without_an_enzyme_identifier_only_a_record_with_every_stated_participant_anchors():
    p = biow_unidentified()
    R.anchor_reactions(p, ctx(Fake()))
    c = completion(p)
    assert c["source"] == "rhea" and c["via"] == "chebi_pair" and c["chosen_by"] == "only_fitting_record" and c["rhea_id"] == "RHEA:14781"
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
    seen = []

    def chat(messages, **kw):
        seen.append(messages[1]["content"])
        return json.dumps({"items": [{"id": 0, "choice": answer, "reason": "test"}]})

    p = biow()
    rep = R.anchor_reactions(p, ctx(_two_records(Fake()), chat_fn=chat, offline=False))
    c = completion(p)
    assert rep["model_calls"] == 1 and "RHEA:14781" in seen[0] and "RHEA:99999" in seen[0] and "BioW converts pimelic acid" in seen[0]
    assert (c["source"] == "rhea") is anchored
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
