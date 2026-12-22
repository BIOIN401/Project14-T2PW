"""The go tool of the search loop: pure functions on literal inputs."""
from t2pw_slim.llm.agent_tools import Tools
from t2pw_slim.lookup.uniprot_go import choose, key, reactions
from t2pw_slim.model import Pathway


def bp(i, name, **kw):
    return {"id": i, "name": name, "aspect": "biological_process", "isObsolete": False, **kw}


def test_pathway_and_go_names_fold_together():
    assert key("Proline Degradation") == key("L-proline catabolic process")
    assert key("Heme Biosynthesis") == key("heme biosynthetic process")
    assert key("Uracil Degradation III") == key("uracil catabolic process")
    assert key("Sulfur Metabolism") != key("sulfur compound metabolic process")
    assert key("D-Proline Degradation") != key("L-proline catabolic process")


def test_only_an_exact_name_is_picked_and_noise_is_no_choice():
    found = [bp("GO:1", "heme biosynthetic process"), bp("GO:2", "regulation of heme biosynthetic process"), bp("GO:3", "heme transport"),
             bp("GO:4", "heme catabolic process"), bp("GO:5", "heme binding", aspect="molecular_function")]
    pick, choices = choose("Heme Biosynthesis", found)
    assert pick["id"] == "GO:1" and [c["id"] for c in choices] == ["GO:1", "GO:4"]
    pick, choices = choose("Citric acid cycle", [bp("GO:6", "tricarboxylic acid cycle"), bp("GO:7", "citric acid secretion"),
                                                  bp("GO:8", "electron transport chain")])
    assert pick is None and [c["id"] for c in choices] == ["GO:6", "GO:7", "GO:8"]
    pick, choices = choose("Porphyrin and Heme Metabolism", found)
    assert pick is None and [c["id"] for c in choices] == ["GO:1", "GO:4"]


def entry(gene, *comments, protein="An enzyme"):
    return {"genes": [{"geneName": {"value": gene}}], "comments": list(comments),
            "proteinDescription": {"recommendedName": {"fullName": {"value": protein}}}}


def activity(rhea, name, ec=None):
    return {"reaction": {"name": name, "reactionCrossReferences": [{"database": "Rhea", "id": rhea}], **({"ecNumber": ec} if ec else {})}}


def test_reactions_join_genes_skip_transports_and_count_strains_once():
    a = activity("RHEA:1", "4 porphobilinogen + H2O = hydroxymethylbilane + 4 NH4(+)", ec="2.5.1.61")
    b = activity("RHEA:2", "b + NADP(+) = a + NADPH")
    t = activity("RHEA:5", "H(+)(in) = H(+)(out)")
    rx, bare, genes = reactions([entry("g1", a, b, t), entry("g1", a), entry("g2", a), entry("g3"), entry("g3")])
    assert [r["id"] for r in rx] == ["RHEA:1", "RHEA:2"] and rx[0]["genes"] == ["g1", "g2"] and rx[0]["ec"] == "2.5.1.61"
    assert rx[0]["left"] == ["porphobilinogen", "H2O"] and rx[0]["right"] == ["hydroxymethylbilane", "NH4(+)"]
    assert rx[1]["equation"] == "b + NADP(+) = a + NADPH" and rx[1]["ec"] == "-"
    assert bare == ["g3"] and genes == 3


def test_each_enzyme_once_before_any_twice_and_protein_changes_last():
    rx, _, _ = reactions([entry("g1", activity("RHEA:1", "L-seryl-[protein] + ATP = ADP"), activity("RHEA:2", "a = b"),
                                activity("RHEA:3", "c = d")), entry("g2", activity("RHEA:4", "e = f"))])
    assert [r["id"] for r in rx] == ["RHEA:4", "RHEA:2", "RHEA:3", "RHEA:1"]


def test_a_listed_id_needs_no_ec_and_beats_an_earlier_no():
    t = Tools(Pathway(name="p", organism=""), None, None)
    assert t.organism_reason("RHEA:1") == "the run has no organism to check"
    t.proven.add("RHEA:1")
    assert t.organism_reason("RHEA:1") == ""
