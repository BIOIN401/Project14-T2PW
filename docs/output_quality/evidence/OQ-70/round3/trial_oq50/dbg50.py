import os
import sys

TREE = "C:/t/vis-runs/scratch/oq/OQ-70/trial50"
sys.path.insert(0, TREE + "/src")
sys.path.insert(0, TREE + "/tests")
os.environ["T2PW_OFFLINE_CURATOR"] = "1"
import test_oq_70_sbml_completeness as T  # noqa: E402

p = T.payload()
p["entities"]["compounds"][0]["raw_name"] = "compound alpha"
p["processes"]["reactions"] = [T.rx("r", ["A"], ["B"], stated_stoichiometry={"compound alpha": 2, "ghost": 3}, stoichiometry_evidence="q")]
root = T.doc(p)
print("species", sorted(T.sp_name(root).values()))
r = T.rxs(root)["r"]
print("in", T.by_name(root, r, "in"))
for n in r.iter(T.TW + "stoichiometryNote"):
    print("note", n.text)

# test 2 and 3: print the species / places
import inspect  # noqa: E402
for nm in ("test_a_link_with_no_sign_or_with_a_target_in_no_reaction_stays_an_annotation_only",
           "test_a_regulator_the_data_places_once_keeps_its_place_and_is_never_a_second_species"):
    print("=====", nm)
    print(inspect.getsource(getattr(T, nm)))
