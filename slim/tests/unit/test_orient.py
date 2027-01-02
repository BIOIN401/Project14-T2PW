"""Job 44 (ERRORS D8): the arrow reading, the EC filter and the promotion rule of build/orient.py are pure; the turning of whole runs is checked by the replay on the final43 runs."""
from t2pw_slim.build.orient import _cites, _verdict, parse_kgml
from t2pw_slim.model import Compound, Evidence, Participant, Pathway, Reaction

KGML = '''<reaction id="1" name="rn:R02391 rn:R02393" type="irreversible"><substrate id="2" name="cpd:C00500"/><product id="3" name="cpd:C00486"/></reaction>
<reaction id="4" name="rn:R02394" type="irreversible"><substrate id="5" name="cpd:C00486"/><product id="6" name="cpd:C00500"/></reaction>'''


def heme() -> Pathway:
    ev = [Evidence(kind="db", db="KEGG", accession="R02391", note="KEGG map map00860 (Porphyrin), reaction R02391, EC 1.3.1.24; hsa genes for EC 1.3.1.24: 644"),
          Evidence(kind="db", db="KEGG", accession="R02394", note="KEGG map map00860 (Porphyrin), reaction R02394, EC 1.3.3.5")]
    cs = [Compound(id="c1", name="bilirubin", kegg="C00486"), Compound(id="c2", name="biliverdin", kegg="C00500"),
          Compound(id="c3", name="heme", kegg="C00032")]
    return Pathway(name="x", organism="o", compounds=cs, reactions=[
        Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], status="possible", ec=["1.3.1.24"], evidence=ev),
        Reaction(id="r2", inputs=[Participant("c3")], outputs=[Participant("c2")], status="filled", evidence=[])])


def test_kgml_arrows_and_shared_reaction_names():
    a = parse_kgml(KGML, {})
    assert a["R02393"] == [("irreversible", {"C00500"}, {"C00486"})] and a["R02394"][0][1] == {"C00486"}


def test_the_step_is_turned_by_the_arrow_of_its_own_ec_only():
    pw, a = heme(), parse_kgml(KGML, {})
    r = pw.reactions[0]
    # R02394 (EC 1.3.3.5, oxygen) draws bilirubin -> biliverdin, the same way as the step; it is not the NAD step and must not count
    assert _verdict(pw, r, a, _cites(r), {})[0] == "opposite"
    r.ec = []  # no EC to tell them apart: the arrows disagree, so nothing is said
    assert _verdict(pw, r, a, _cites(r), {})[0] == ""


def test_a_module_of_the_steps_map_speaks_only_where_no_irreversible_arrow_does():
    pw = heme()
    r = pw.reactions[0]  # bilirubin -> biliverdin, read from map00860
    back = (["R02391"], ["C00500"], ["C00486"])  # a module that runs biliverdin -> bilirubin
    assert _verdict(pw, r, {}, _cites(r), {"00860": [back]})[0] == "opposite"
    assert _verdict(pw, r, {}, _cites(r), {"00860": [(["R02394"], *back[1:])]})[0] == ""  # another enzyme's reaction (EC 1.3.3.5) has no vote
    assert _verdict(pw, r, {}, _cites(r), {"00010": [back]})[0] == ""  # a module of another map says nothing
    assert _verdict(pw, r, {}, _cites(r), {"00860": [back, (["R02391"], ["C00486"], ["C00500"])]})[0] == ""  # modules that disagree
    same = {"R02394": [("irreversible", {"C00486"}, {"C00500"})]}
    r.ec = []
    assert _verdict(pw, r, same, _cites(r), {"00860": [back]})[0] == "opposite"  # the module outranks an arrow that says otherwise
    assert _verdict(pw, r, same, _cites(r), {"00860": [back, (["R02391"], ["C00486"], ["C00500"])]})[0] == "same"  # modules that disagree do not


def test_chemistry_guard_blocks_water_from_a_hydrolase_and_oxygen_from_an_oxidase():
    from t2pw_slim.build.orient import _unchemical
    cs = [Compound(id="c1", name="a", kegg="C00073"), Compound(id="c2", name="water", kegg="C00001"), Compound(id="c3", name="o2", kegg="C00007"),
          Compound(id="c4", name="b", kegg="C01180")]
    def step(ins, outs, ec):
        return Reaction(id="r1", inputs=[Participant(x) for x in ins], outputs=[Participant(x) for x in outs], ec=[ec])
    pw = Pathway(name="x", organism="o", compounds=cs)
    assert _unchemical(pw, step(["c1", "c2"], ["c4"], "3.4.13.12"))  # turning would make water the product of a peptidase (R00657)
    assert _unchemical(pw, step(["c4", "c3"], ["c1"], "1.4.3.2"))  # oxygen made by an oxidase (R00648)
    assert not _unchemical(pw, step(["c1", "c2"], ["c4"], "2.6.1.5"))  # a transferase may make water
    assert not _unchemical(pw, step(["c1", "c2"], ["c4"], "1.3.1.24"))  # not an EC 1.x.3 oxidase
    assert _unchemical(pw, step(["c4", "c3"], ["c1"], "1.13.11.81"))  # oxygen made by a dioxygenase (pterin R11037)
    assert _unchemical(pw, step(["c4", "c3"], ["c1"], "1.14.13.39"))  # oxygen made by a monooxygenase
    assert not _unchemical(pw, step(["c4", "c3"], ["c1"], "1.11.1.6"))  # a catalase is not an oxygenase
    assert not _unchemical(pw, step(["c4"], ["c1", "c3"], "1.13.11.49"))  # chlorite dismutase written as it runs: orient allows it (the frame and kegg_promote refuse it, O2 being made by EC 1.13)


def test_a_solid_step_turns_only_when_a_stated_step_gives_the_support():
    from t2pw_slim.build.orient import _keep
    # folate r17: the support (r26) is a database step, so the stated chain is empty: kept
    assert _keep("filled", {"A"}, {"B"}, made={"B"}, eaten=set(), s_made=set(), s_eaten=set())[0]
    # heme r23: a stated step uses the product (left now), nothing fits it as it is: turned
    assert not _keep("filled", {"A"}, {"B"}, made=set(), eaten={"A"}, s_made=set(), s_eaten={"A"})[0]
    # a solid step the chain already fits as it is stays, whatever the paper's steps say
    assert _keep("filled", {"A"}, {"B"}, made={"A"}, eaten=set(), s_made={"B"}, s_eaten=set())[0]
    # a possible step turns on the arrow alone when the route says nothing, and stays when the route fits it as it is
    assert not _keep("possible", {"A"}, {"B"}, set(), set(), set(), set())[0]
    assert _keep("possible", {"A"}, {"B"}, made={"A"}, eaten=set(), s_made=set(), s_eaten=set())[0]


def test_the_chain_guard_is_job_41s_set():
    from t2pw_slim.build.orient import GUARD
    from t2pw_slim.lookup.kegg_split import GUARD as G41
    assert GUARD is G41 and {"C00025", "C00022"} <= GUARD  # glutamate and pyruvate decide nothing about a direction


def test_the_one_chemistry_check_is_shared_by_kegg_link_frame_and_promote():
    from t2pw_slim.lookup.kegg_hold import unchemical
    assert unchemical({"C00007", "C00001"}, {"1.13.11.81"}) and unchemical({"C00001"}, {"3.5.3.1"})  # pterin R11037, arginase R00551
    assert not unchemical({"C00007"}, {"1.11.1.6"}) and not unchemical({"C00001"}, {"2.6.1.5"})  # catalase, a transferase


def test_a_solid_step_whose_direction_only_came_from_keggs_writing_turns_against_the_arrow():
    """Literal KGML in the in-memory cache: nothing is fetched."""
    from t2pw_slim.build.orient import orient
    from t2pw_slim.lookup.cache import Cache, CachedFetcher, request_key
    cache = Cache(None)
    for path, text in (("get/rn00860/kgml", KGML), ("link/module/map00860", "")):
        url = "https://rest.kegg.jp/" + path
        cache.put(request_key("text", url, None), url, None, text, "2026-12-22")

    def run(weak: list, after: tuple = ()) -> str:
        pw = heme()
        r = pw.reactions[0]
        r.status, r.inputs, r.outputs = "filled", [Participant("c1")], [Participant("c2")]  # bilirubin -> biliverdin, against R02391's arrow
        r.evidence, pw.reactions = r.evidence[:1], [r, *after]
        pw.run["weak_direction"] = weak
        orient(pw, CachedFetcher(None, cache, "2026-12-22"))
        return r.inputs[0].ref

    assert run(["r1"]) == "c2"  # turned
    assert run([]) == "c1"  # a solid step the paper's steps do not ask to turn stays
    uses = Reaction(id="r3", inputs=[Participant("c2")], outputs=[Participant("c3")], status="filled")  # the route fits bilirubin -> biliverdin
    assert run(["r1"], (uses,)) == "c2"  # job 119: it holds no direction that only KEGG's writing gave


def test_a_side_of_currency_alone_is_judged_with_all_its_compounds():
    ev = [Evidence(kind="db", db="KEGG", accession="R00787", note="KEGG map map00910 (N), reaction R00787")]
    pw = Pathway(name="x", organism="o", compounds=[Compound(id="c1", name="ammonia", kegg="C00014"), Compound(id="c2", name="nitrite", kegg="C00088")])
    r = Reaction(id="r1", inputs=[Participant("c1")], outputs=[Participant("c2")], evidence=ev)
    arrow = {"R00787": [("irreversible", {"C00088"}, {"C00014"})]}
    assert _verdict(pw, r, arrow, _cites(r), {})[0] == "opposite"
    module = {"00910": [(["R00787"], ["C00088"], ["C00014"])]}
    assert _verdict(pw, r, {}, _cites(r), module)[0] == ""  # a module speaks only for a step with a main compound on both sides


def test_one_reaction_solid_both_ways_is_one_step():
    from t2pw_slim.build.orient import one_way
    cs = [Compound(id="c1", name="malate", kegg="C00149"), Compound(id="c2", name="fumarate", kegg="C00122"), Compound(id="c3", name="water", kegg="C00001"),
          Compound(id="c4", name="ATP", kegg="C00002")]

    def step(i, ins, outs, status="filled", place=None):
        return Reaction(id=i, inputs=[Participant(x) for x in ins], outputs=[Participant(x) for x in outs], status=status, place=place)

    def run(*steps, against=(), agreed=()):
        pw = Pathway(name="x", organism="o", compounds=cs, reactions=list(steps), run={"orient": {"kept_by_route": list(against), "agreed": list(agreed)}})
        one_way(pw)
        return pw.run["orient"]["mirrored"]

    assert run(step("r1", ["c1"], ["c2", "c3"]), step("r2", ["c2"], ["c1"])) == ["r2"]  # water does not count
    assert run(step("r1", ["c1"], ["c2"]), step("r2", ["c2"], ["c1"], "stated")) == ["r1"]  # the paper's step stays
    assert run(step("r1", ["c1"], ["c2"]), step("r2", ["c2"], ["c1"]), against=["r1"]) == ["r1"]  # KEGG runs it the other way
    assert run(step("r1", ["c1"], ["c2"]), step("r2", ["c2"], ["c1"], "stated"), agreed=["r1"]) == []  # KEGG agrees with the database step
    assert run(step("r1", ["c1"], ["c2"], "stated"), step("r2", ["c2"], ["c1"], "stated")) == []
    assert run(step("r1", ["c1"], ["c2"], place="cytosol"), step("r2", ["c2"], ["c1"], place="mitochondrion")) == []
    assert run(step("r1", ["c1", "c4"], ["c2"]), step("r2", ["c2"], ["c1"])) == []  # another cofactor pair is another reaction
    quoted = step("r1", ["c1"], ["c2"])
    quoted.evidence = [Evidence(kind="paper", quote="x")]
    assert run(quoted, step("r2", ["c2"], ["c1"], "stated")) == []  # a paper's step is never dashed, filled or not


def test_the_chemistry_guard_yields_to_a_module_only_for_a_one_product_hydrolysis():
    from t2pw_slim.build.orient import _blocked
    ev = [Evidence(kind="db", db="KEGG", accession="R01993", note="KEGG map map00240 (N), reaction R01993")]
    cs = [Compound(id="c1", name="dihydroorotate", kegg="C00337"), Compound(id="c2", name="carbamoyl aspartate", kegg="C00438"),
          Compound(id="c3", name="water", kegg="C00001"), Compound(id="c4", name="acetate", kegg="C00033")]
    r = Reaction(id="r1", ec=["3.5.2.3"], inputs=[Participant("c1"), Participant("c3")], outputs=[Participant("c2")], evidence=ev)
    pw = Pathway(name="x", organism="o", compounds=cs, reactions=[r])
    module = {"00240": [(["R01993"], ["C00438"], ["C00337"])]}
    assert _blocked(pw, r, _cites(r), {})  # an arrow alone never puts water on the product side of a hydrolase
    assert not _blocked(pw, r, _cites(r), module)
    r.outputs.append(Participant("c4"))
    assert _blocked(pw, r, _cites(r), module)  # it splits the molecule in two


def test_the_whole_side_is_read_only_when_the_main_compounds_match_no_arrow():
    cs = [Compound(id="c1", name="oxidised carrier", kegg="C00343"), Compound(id="c2", name="dADP", kegg="C00206"),
          Compound(id="c3", name="reduced carrier", kegg="C00342"), Compound(id="c4", name="ADP", kegg="C00008")]
    r = Reaction(id="r1", inputs=[Participant("c1"), Participant("c2")], outputs=[Participant("c3"), Participant("c4")])
    pw = Pathway(name="x", organism="o", compounds=cs, reactions=[r])
    ecs, drawn = {"R02017": set()}, {"R02017": [("irreversible", {"C00008"}, {"C00206"})]}  # KEGG draws ADP -> dADP, both currency here
    assert _verdict(pw, r, drawn, ecs, {})[0] == "opposite"
    both = {"R02017": drawn["R02017"] + [("irreversible", {"C00343"}, {"C00342"})]}  # a main-compound match is enough: ADP is not read
    assert _verdict(pw, r, both, ecs, {})[0] == "same"


def test_a_loop_step_whose_note_names_no_map_reads_the_maps_of_its_record():
    """Job 172. Literal KEGG record and KGML in the in-memory cache: a request past them raises, and nothing is fetched."""
    from t2pw_slim.build.orient import orient
    from t2pw_slim.llm.agent_ground import LOOP
    from t2pw_slim.lookup.cache import Cache, CachedFetcher, request_key
    from t2pw_slim.lookup.http import FetchError

    class Shut:
        def get_text(self, url, params=None):
            raise FetchError("not cached")

    def arrow(kind: str) -> str:
        return f'<reaction id="1" name="rn:R01835" type="{kind}"><substrate id="2" name="cpd:C00280"/><product id="3" name="cpd:C03772"/></reaction>'

    def run(maps: dict, ins: str = "c1") -> str:
        cache = Cache(None)
        record = "ENTRY       R01835\nEQUATION    C03772 + C00006 <=> C00080 + C00005 + C00280\nPATHWAY     " + \
            "\n            ".join(f"rn{m}  x" for m in ["01100", *maps]) + "\n///\n"
        for path, text in [("get/rn:R01835", record), *((f"get/rn{m}/kgml", arrow(k)) for m, k in maps.items() if k)]:
            url = "https://rest.kegg.jp/" + path
            cache.put(request_key("text", url, None), url, None, text, "2026-12-25")
        cs = [Compound(id="c1", name="5beta-androstanedione", kegg="C03772"), Compound(id="c2", name="androstenedione", kegg="C00280")]
        ev = [Evidence(kind="db", db="KEGG", accession="R01835", note=f"KEGG reaction R01835, {LOOP}: listed")]
        r = Reaction(id="r1", inputs=[Participant(ins)], outputs=[Participant("c2" if ins == "c1" else "c1")], status="filled", evidence=ev)
        orient(Pathway(name="x", organism="o", compounds=cs, reactions=[r]), CachedFetcher(Shut(), cache, "2026-12-25"))
        return r.inputs[0].ref

    assert run({"00140": "irreversible"}) == "c2"  # written as KEGG writes it, against the only arrow: turned (the global map 01100 is not read)
    assert run({"00140": "irreversible", "00150": "reversible"}) == "c1"  # one of its maps draws it both ways
    assert run({"00140": "irreversible", "01200": "reversible"}) == "c1"  # an overview map (012xx) counts like any other, only the global maps do not
    assert run({"00140": "irreversible", "00150": ""}) == "c1"  # one of its maps cannot be read: not judged
    assert run({"00140": "irreversible"}, ins="c2") == "c2"  # it runs as the arrow says


def test_a_side_with_no_kegg_id_is_silent_and_the_other_side_says():
    from t2pw_slim.build.orient import _say
    assert _say(set(), {"C2"}, {"C1"}, {"C2"}) == {"same"}  # step ? -> C2, KEGG C1 -> C2
    assert _say(set(), {"C1"}, {"C1"}, {"C2"}) == {"opposite"}
    assert _say(set(), set(), {"C1"}, {"C2"}) == set()  # both silent
    assert _say({"C1"}, {"C2"}, {"C1"}, {"C3"}) == set()  # both known: both must fit, as before


def test_a_database_copy_runs_against_the_papers_kegg_step_is_dropped_with_its_cofactors_apart():
    from t2pw_slim.build.orient import one_way
    cs = [Compound(id="c1", name="phytyl-PP", kegg="C05427"), Compound(id="c2", name="GGPP", kegg="C00353"), Compound(id="c3", name="NADPH", kegg="C00005"),
          Compound(id="c4", name="NADP+", kegg="C00006")]

    def run(ec_db):
        paper = Reaction(id="r1", ec=["1.3.1.83"], inputs=[Participant("c2")], outputs=[Participant("c1")], status="stated",
                         evidence=[Evidence(kind="db", db="KEGG", accession="R02063")])
        copy = Reaction(id="r2", ec=[ec_db], inputs=[Participant("c1"), Participant("c4")], outputs=[Participant("c2"), Participant("c3")], status="filled",
                        evidence=[Evidence(kind="db", db="Rhea", accession="RHEA:26229")])
        pw = Pathway(name="x", organism="o", compounds=cs, reactions=[paper, copy])
        one_way(pw)
        return pw.run["orient"]["mirrored"]
    assert run("1.3.1.83") == ["r2"]
    assert run("2.7.1.35") == []  # another enzyme class is another reaction (a kinase beside a phosphatase)
