"""The PWML profile: works on a copy, records every change, leaves pathway.json alone."""
import copy
import json

import pytest

from t2pw_slim.model import Check, Compound, Evidence, Participant, Protein, Reaction, Transport
from t2pw_slim.pwml.ctx import StopProfile
from t2pw_slim.pwml.profile import profile, run_profile

from sample import make

EV = [Evidence(kind="paper", paper="PMID:1", quote="x")]


def data_files(tmp_path, short=None, skip=None):
    """A data_file function over tmp_path, with the two lists the id rules read."""
    short = short or {"not_synonym": [], "owned": [], "shared": [], "curated": [], "wrong_short_name": []}
    skip = skip or {"derivation_mismatch": [], "structure_errors": {}}
    (tmp_path / "pathbank_short_names.json").write_text(json.dumps(short))
    (tmp_path / "pwc_id_skip.json").write_text(json.dumps(skip))
    return lambda name: tmp_path / name


def test_pathway_json_bytes_unchanged(tmp_path):
    make().save(tmp_path / "pathway.json")
    raw = (tmp_path / "pathway.json").read_bytes()
    msg = run_profile(tmp_path)
    assert not msg.startswith("stopped"), msg
    assert (tmp_path / "pathway.json").read_bytes() == raw
    for name in ("pwml_ready.json", "changes.json", "changes.md", "pathway.pwml"):
        assert (tmp_path / name).exists()


def test_input_object_is_not_changed(tmp_path):
    # old bug: the strict contract mutated the payload it was given
    pw = make()
    before = copy.deepcopy(pw.to_dict())
    profile(pw, data=data_files(tmp_path))
    assert pw.to_dict() == before


def test_enzyme_without_uniprot_is_wrapped_with_the_placeholder(tmp_path):
    # old bugs: UGT71B7 dropped for no id; the Unknown placeholder only in strict mode
    pw = make()
    pw.proteins[0].name = "UGT71B7"
    ctx = profile(pw, data=data_files(tmp_path))
    p1 = ctx.pw.protein("p1")
    assert p1 is not None and p1.members == ["p_unknown"]
    unknown = ctx.pw.protein("p_unknown")
    assert unknown.name == "Unknown" and unknown.uniprot == "Unknown"
    assert any(c["action"] == "wrap" and c["element"] == "p1" for c in ctx.changes)
    assert ctx.pw.reactions[0].enzymes == ["p1"]


def test_every_left_out_element_has_a_record(tmp_path):
    pw = make()
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c2")], outputs=[Participant("c1")],
                                 place="cytosol", status="possible", evidence=EV))
    ctx = profile(pw, data=data_files(tmp_path))
    recorded = {c["element"] for c in ctx.changes if c["action"] == "leave_out"}
    recorded |= {e for c in ctx.changes for e in c.get("also_left_out") or []}
    assert "r2" in ctx.removed
    assert set(ctx.removed) <= recorded


def test_possible_steps_are_left_out(tmp_path):
    pw = make()
    pw.reactions[0].status = "possible"
    ctx = profile(pw, data=data_files(tmp_path))
    assert ctx.pw.by_id().get("r1") is None
    assert any(c["rule"] == "possible_steps" and c["element"] == "r1" for c in ctx.changes)


def test_stops_without_taxon_or_lineage(tmp_path):
    pw = make()
    pw.taxon, pw.lineage = None, ""
    with pytest.raises(StopProfile):
        profile(pw, data=data_files(tmp_path))
    pw.save(tmp_path / "pathway.json")
    assert run_profile(tmp_path).startswith("stopped")
    assert (tmp_path / "pwml_stopped.txt").exists()
    assert not (tmp_path / "pathway.pwml").exists()


def test_stops_on_a_broken_reference(tmp_path):
    pw = make()
    pw.reactions[0].inputs.append(Participant("c404"))
    with pytest.raises(StopProfile):
        profile(pw, data=data_files(tmp_path))


def test_shared_id_first_keeps_it(tmp_path):
    pw = make()
    pw.compounds[1].chebi = "CHEBI:1"
    ctx = profile(pw, data=data_files(tmp_path))
    assert ctx.pw.compound("c1").chebi == "CHEBI:1"
    assert not ctx.pw.compound("c2").chebi
    assert any(c["rule"] == "shared_id" and c["element"] == "c2" for c in ctx.changes)


def test_short_name_only_pathbank_id_is_stripped(tmp_path):
    pw = make()
    pw.compounds[0].pathbank = "PW_C000042"
    pw.compounds[1].pathbank = "PW_C000007"
    for cid in ("c1", "c2"):
        pw.checks.append(Check(name="pathbank_confirmed", about=cid, verdict="flag", source="pathbank"))
    short = {"not_synonym": [], "owned": [42], "shared": [], "curated": [], "wrong_short_name": []}
    ctx = profile(pw, data=data_files(tmp_path, short=short))
    assert not ctx.pw.compound("c1").pathbank      # 42 is owned by another compound
    assert ctx.pw.compound("c2").pathbank == "PW_C000007"


def test_missing_short_name_list_fails_closed(tmp_path):
    pw = make()
    pw.compounds[0].pathbank = "PW_C000007"
    pw.checks.append(Check(name="pathbank_confirmed", about="c1", verdict="flag", source="pathbank"))
    ctx = profile(pw, data=lambda name: tmp_path / "missing" / name)
    assert not ctx.pw.compound("c1").pathbank
    assert ctx.pwml["warnings"]


def test_large_transport_is_split_and_recorded(tmp_path):
    pw = make()
    pw.places.append(copy.deepcopy(pw.places[0]))
    pw.places[1].key, pw.places[1].name, pw.places[1].go = "mito", "Mitochondrion", "GO:0005739"
    for i in range(3, 8):
        pw.compounds.append(Compound(id=f"c{i}", name=f"X{i}", evidence=EV))
    pw.transports = [Transport(id="t1", cargo=[f"c{i}" for i in range(3, 8)], from_place="cytosol",
                               to_place="mito", evidence=EV)]
    ctx = profile(pw, data=data_files(tmp_path))
    cargo = [c for t in ctx.pw.transports for c in t.cargo]
    assert sorted(cargo) == sorted(f"c{i}" for i in range(3, 8))
    assert all(len(t.cargo) <= 3 for t in ctx.pw.transports) and len(ctx.pw.transports) == 2
    assert any(c["action"] == "split" for c in ctx.changes)


def test_name_in_text_flag_strips_nothing(tmp_path):
    # the old code never honoured NOT_IN_SOURCE_RULE; a flag is shown, not acted on
    pw = make()
    pw.checks.append(Check(name="name_in_text", about="c1", verdict="flag", source="rule"))
    ctx = profile(pw, data=data_files(tmp_path))
    assert ctx.pw.compound("c1").chebi == "CHEBI:1"


def test_db_match_rule_strips_the_flagged_field(tmp_path):
    # old bug: strict_db was ignored after ID_REJECT, so flagged ids reached the export
    pw = make()
    pw.compounds[0].kegg = "C00001"
    pw.checks.append(Check(name="db_match_rule", about="c1", verdict="flag", source="rule", field="kegg"))
    ctx = profile(pw, data=data_files(tmp_path))
    assert not ctx.pw.compound("c1").kegg and ctx.pw.compound("c1").chebi == "CHEBI:1"


def test_protein_with_uniprot_used_as_enzyme_gets_a_wrapper_complex(tmp_path):
    pw = make()
    pw.proteins[0].uniprot = "P12345"
    ctx = profile(pw, data=data_files(tmp_path))
    enz = ctx.pw.reactions[0].enzymes[0]
    cx = ctx.pw.protein(enz)
    assert cx.members == ["p1"] and cx.name == "enzyme A complex"


def test_same_name_compounds_with_agreeing_ids_merge(tmp_path):
    pw = make()
    pw.compounds.append(Compound(id="c3", name="a", chebi="CHEBI:1", evidence=EV))
    pw.reactions.append(Reaction(id="r2", inputs=[Participant("c3")], outputs=[Participant("c2")],
                                 enzymes=["p1"], place="cytosol", evidence=EV))
    ctx = profile(pw, data=data_files(tmp_path))
    assert ctx.pw.compound("c3") is None
    assert ctx.pw.reactions[1].inputs[0].ref == "c1"


def test_regulation_of_a_step_points_at_its_enzyme(tmp_path):
    ctx = profile(make(), data=data_files(tmp_path))
    g = ctx.pw.regulations[0]
    assert g.target == "p1" and ctx.pwml["interactions"]["g1"] == "Inhibition"


def test_changes_md_lists_counts(tmp_path):
    make().save(tmp_path / "pathway.json")
    run_profile(tmp_path, write_pwml=False)
    md = (tmp_path / "changes.md").read_text()
    assert "pathway.json is unchanged" in md and "Counts:" in md
    assert not (tmp_path / "pathway.pwml").exists()


def test_protein_species_filled(tmp_path):
    pw = make()
    pw.proteins.append(Protein(id="p2", name="B", uniprot="Q1", evidence=EV))
    pw.reactions[0].enzymes.append("p2")
    ctx = profile(pw, data=data_files(tmp_path))
    assert ctx.pw.protein("p2").taxon == 9606
