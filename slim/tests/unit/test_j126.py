"""Job 126: a solid step no database confirms is possible; it stays drawn, also above the drawing's cap. Literal pathways."""
from t2pw_slim.build.scope import dash_unconfirmed
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction, Transport
from t2pw_slim.out.drawing import DRAW_MAX, UNCONFIRMED, draw, to_drawing_model
from t2pw_slim.vendor import diagram

PAPER = [Evidence(kind="paper", paper="TEXT:1", quote="a makes b")]
DB = [Evidence(kind="db", db="KEGG", accession="R00001")]


def step(i, ev=PAPER, status="stated", **kw):
    return Reaction(id=i, inputs=[Participant("c1")], outputs=[Participant("c2")], status=status, evidence=list(ev), **kw)


def path(*reactions, transports=()):
    return Pathway(name="x", organism="Homo sapiens", compounds=[Compound(id="c1", name="a", evidence=PAPER), Compound(id="c2", name="b", evidence=PAPER)],
                   reactions=list(reactions), transports=list(transports))


def test_only_a_database_record_or_a_rhea_match_keeps_a_step_solid():
    t = Transport(id="t1", cargo=["c1"], from_place=None, to_place=None, evidence=PAPER)
    pw = path(step("r1"), step("r2", PAPER + DB), step("r3", rhea="RHEA:1"), step("r4", DB, "filled"),
              step("r5", [Evidence(kind="common_sense")]), step("r6", status="possible"), transports=[t])
    assert dash_unconfirmed(pw) == ["r1", "r5", "t1"]
    assert [r.status for r in pw.reactions] == ["possible", "stated", "stated", "filled", "possible", "possible"]
    assert [r.id for r in pw.reactions if r.unconfirmed] == ["r1", "r5"] and t.unconfirmed  # r6 was possible for its own reason
    assert [n.about for n in pw.notes] == ["r1", "r5", "t1"] and pw.check() == []
    assert dash_unconfirmed(pw) == []
    back = Pathway.from_dict(pw.to_dict())
    assert back.reactions[0].unconfirmed and back.transports[0].unconfirmed
    old = pw.to_dict()
    for s in old["reactions"] + old["transports"]:
        del s["unconfirmed"]
    assert not any(s.unconfirmed for s in Pathway.from_dict(old).reactions)


def test_a_confirmed_summary_is_shown_again_when_a_part_is_dashed():
    pw = path(step("r1", DB, summary_of=["r2", "r3"]), step("r2", DB), step("r3"),
              step("r4", summary_of=["r2", "r5"]), step("r5", DB), step("r6", DB, summary_of=["r2", "r5"]))
    pw.run["summary_steps"] = ["r1", "r4", "r6"]
    pw.note("r1", "info", "Summary step: the paper's sentence sums up r2, r3, which are shown in its place.")
    assert dash_unconfirmed(pw) == ["r3", "r4"]
    assert [r.summary_of for r in pw.reactions if r.id in ("r1", "r4", "r6")] == [[], ["r2", "r5"], ["r2", "r5"]]
    assert pw.run["summary_steps"] == ["r4", "r6"] and not any(n.text.startswith("Summary step:") for n in pw.notes)


def test_above_the_cap_the_unconfirmed_steps_are_still_drawn(tmp_path):
    n = DRAW_MAX + 2
    pw = path(*[step(f"r{i}") for i in range(n)], step("r90", DB), step("r91", status="possible"))
    dash_unconfirmed(pw)
    [line] = draw(pw, tmp_path)
    svg = (tmp_path / "pathway.svg").read_text(encoding="utf-8")
    assert f"1 dashed (possible) steps of {n + 2} are not drawn" in line and "with no database record" in line
    assert "rxn_r0" in svg and "rxn_r90" in svg and "rxn_r91" not in svg


def test_above_the_cap_with_nothing_left_out_no_notice_says_otherwise(tmp_path):
    pw = path(*[step(f"r{i}") for i in range(DRAW_MAX + 1)])
    dash_unconfirmed(pw)
    [line] = draw(pw, tmp_path)
    svg = (tmp_path / "pathway.svg").read_text(encoding="utf-8")
    assert f"all {DRAW_MAX + 1} steps are drawn" in line and "not drawn" not in svg and 'class="capnote"' not in svg


def test_a_dashed_transport_says_why_and_its_legend_line_passes_the_selfcheck(tmp_path):
    pw = path(step("r1", DB), transports=[Transport(id="t1", cargo=["c2"], from_place=None, to_place=None, evidence=PAPER)])
    dash_unconfirmed(pw)
    dm = to_drawing_model(pw)
    assert dm["processes"]["transports"][0]["basis"] == f"possible: {UNCONFIRMED}"
    svg = diagram.render_svg(dm)
    assert "possible transport: unclear, or no database record on it" in svg
    assert not [x for x in diagram.selfcheck(dm, svg)["failures"] if "legend" in x]
