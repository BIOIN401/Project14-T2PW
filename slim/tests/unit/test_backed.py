"""Job 91: the pure parts of tests/set/backed.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "set"))
import backed as B  # noqa: E402


def keys(*names):
    return B.keys_of(names)


def test_record_is_the_step_either_way_round_and_side_molecules_do_not_matter():
    left, right = [keys("ATP"), keys("D-glucose")], [keys("ADP"), keys("D-glucose 6-phosphate")]
    assert B.same_reaction([keys("alpha-D-glucose")], [keys("D-glucose 6-phosphate")], left, right)
    assert B.same_reaction([keys("D-glucose 6-phosphate")], [keys("D-glucose")], left, right)
    assert not B.same_reaction([keys("D-glucose")], [keys("D-fructose 6-phosphate")], left, right)
    assert not B.same_reaction([keys("D-glucose"), keys("ADP")], [keys("ATP")], left, [keys("D-glucose 6-phosphate")])


def test_a_name_inside_a_longer_name_or_an_enzyme_is_no_mention():
    names = {"a": ["glucose"], "b": ["glucose 6-phosphate"], "c": ["ornithine"], "d": ["citrulline", "Cit"]}
    assert B.mentions("Glucose-6-phosphate is oxidised.", names, []) == {"b"}
    assert B.mentions("Glucose becomes glucose 6-phosphate.", names, []) == {"a", "b"}
    assert B.mentions("ornithine transcarbamylase makes citrulline", names, []) == {"d"}
    assert B.mentions("the glucose dehydrogenase", names, []) == set()
    assert B.mentions("by ornithine decarboxylase 1", names, ["ornithine decarboxylase 1"]) == set()
    assert B.mentions("T4 to T3", {"a": ["T4"], "b": ["T3"], "c": ["no"]}, []) == {"a", "b"}
    assert B.mentions("no AdoMet here", {"a": ["AdoMet"], "b": ["adomet"], "c": ["no"]}, []) == {"a", "b"}


def test_currency_stays_only_when_a_side_has_nothing_else():
    comp = {"a": {"name": "ATP"}, "b": {"name": "glucose"}, "c": {"name": "ADP"}}
    assert B.mains(comp, [{"ref": "a"}, {"ref": "b"}]) == ["b"]
    assert B.mains(comp, [{"ref": "c"}]) == ["c"]
    assert B.currency({"name": "[Reduced NADPH---hemoprotein reductase]"})
    assert not B.currency({"name": "[thyroglobulin]-L-thyroxine"}) and not B.currency({"name": "Dodecanoyl-[acp]"})


def test_species_of_a_record_and_of_a_quote():
    assert B.of_species("Homo sapiens", "Reactome", "R-HSA-70555")
    assert not B.of_species("Saccharomyces cerevisiae", "Reactome", "R-HSA-70555")
    assert B.of_species("Arabidopsis thaliana", "PlantCyc", "1.1.1.1")
    assert not B.of_species("Homo sapiens", "KEGG", "R00001")
    assert B.names_species("Homo sapiens", "in human liver", "")
    assert B.names_species("Homo sapiens", "the enzyme was purified", "A human enzyme")
    assert not B.names_species("Homo sapiens", "in E. coli the enzyme was purified", "A human enzyme")
    assert not B.names_species("Homo sapiens", "the enzyme was purified", "A bacterial enzyme")


def test_a_map_or_module_title_is_about_the_name_only_with_all_its_words():
    assert B.about("Histidine metabolism", "Histidine metabolism")
    assert B.about("Alpha-linolenic acid and linoleic acid metabolism", "Linoleic acid metabolism")
    assert B.about("Urea cycle", "Urea cycle")
    assert B.about("D-galactose degradation", "Galactose metabolism")
    assert not B.about("Cysteine metabolism", "Cysteine and methionine metabolism")


def test_belongs_needs_both_sides_or_a_skipped_intermediate():
    known = {"a", "b", "c"}
    assert B.belongs(["a"], ["b"], known, [])
    assert not B.belongs(["a"], ["x"], known, [])
    assert B.belongs(["a"], ["x"], known, [({"a"}, {"x"}), ({"x"}, {"c"})])
    assert not B.belongs(["a"], ["x"], known, [({"a"}, {"x"}), ({"x"}, {"a"})])
    assert not B.belongs(["y"], ["x"], known, [({"x"}, {"c"}), ({"y"}, {"b"})])


def test_covered_counts_dashed_apart_and_tally_keeps_cannot_tell_out_of_backed():
    pw = {"compounds": [{"id": "1", "name": "serine"}, {"id": "2", "name": "glycine"}],
          "reactions": [{"inputs": [{"ref": "1"}], "outputs": [{"ref": "2"}], "status": "possible"}]}
    gold = {"steps": [{"inputs": ["serine"], "outputs": ["glycine"]}]}
    assert B.covered(pw, gold) == (0, 1, 1)
    t = B.tally([{"a": "pass", "b": "pass", "c": "pass"}, {"a": "cannot", "b": "pass", "c": "pass"},
                 {"a": "fail", "b": "cannot", "c": "fail"}])
    assert (t["solid"], t["backed"], t["cannot"], t["fail a"], t["fail b"], t["fail c"]) == (3, 1, 1, 1, 0, 1)


def test_an_outside_compound_with_no_id_cannot_be_judged_not_failed():
    known = {"a", "b"}
    assert B.part_c(["a"], ["b"], known, [], {"b"}) == "pass"
    assert B.part_c(["a"], ["x"], known, [], {"x"}) == "cannot"
    assert B.part_c(["a"], ["x"], known, [], set()) == "fail"
    assert B.part_c(["a"], ["x"], known, [], {"a"}) == "fail"
    assert B.part_c([], [], known, [], set()) == "cannot"


def test_a_run_folder_names_its_map_row_however_it_is_written():
    assert [B.row_number(n) for n in ("19", "p_19", "019", "19_rerun", "p_019")] == ["19"] * 5
    assert B.row_number("s_urea") == B.row_number("g_19") == ""


def test_a_run_that_died_or_was_refused_is_not_scored(tmp_path):
    assert B.unscored(tmp_path) == ""
    (tmp_path / "agent.jsonl").write_text("", encoding="utf-8")
    assert B.unscored(tmp_path) == "no finished run"
    (tmp_path / "summary.json").write_text('{"status": "incomplete"}', encoding="utf-8")
    assert B.unscored(tmp_path) == "incomplete run"
    (tmp_path / "summary.json").write_text('{"status": "ok"}', encoding="utf-8")
    assert B.unscored(tmp_path) == ""


def test_an_ortholog_gene_of_the_species_for_the_steps_reaction_passes_and_none_proves_nothing():
    ko = {"R00001": ["K00001", "K00002"]}
    assert B.ortholog_hit("xxx", ko, {"K00002": ["G1", "G2"]}) == "xxx gene G1 for K00002 of KEGG R00001"
    assert B.ortholog_hit("xxx", ko, {"K09999": ["G1"]}) == ""
    assert B.ortholog_hit("xxx", {}, {}) == ""
