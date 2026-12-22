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
