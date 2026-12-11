"""OQ-40 review 3: do the new tests fail on the mutants? Each mutant = a copy of rr/tree_r6 (the committed code) with one source edit;
the named test functions are called in a child process (the reviewer's rv3_mut_child.py). Mutant "none" is the control."""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path("C:/t/vis-runs/scratch/oq/OQ-40/rr")
CHILD = Path("C:/t/vis-runs/scratch/oq/review3-OQ-40/rv3_mut_child.py")
MOD = "src/t2pw/service/final_payload_reactions.py"
RC1 = ("        self.chebi.gaps += store[key][1]\n", "")
RC2 = ("            self.gaps += lost\n", "")
RC3 = ("            self.chebi.gaps += self._mols[key].gap\n", "")
MUTANTS = {
    "none": [],
    "no_recounts_at_all": [RC1, RC2, RC3],
    "memo_gap_not_recounted": [RC1],
    "family_gap_not_recounted": [RC2],
    "mol_gap_not_recounted": [RC3],
    "no_enzyme_pass": [("    if tier_fits:  # an identified enzyme without", "    if False:  # an identified enzyme without")],
    "current_name_trusts_slot": [("    return names[i] if any(_nk(was) in own(r) for r in rows) else None\n", "    return names[i]\n"),
                                 ("        return names[i] if _nk(names[i]) == _nk(was) else None\n", "        return names[i]\n")],
}
TESTS = [
    "test_a_gap_found_in_an_earlier_reaction_is_still_a_gap_for_a_reaction_that_reuses_its_answers",
    "test_an_enzyme_with_only_an_ec_number_is_asked_even_when_the_accession_tier_already_found_the_record",
    "test_enzymes_past_the_query_caps_are_judged_too",
    "test_current_name_is_none_when_the_slot_no_longer_holds_that_molecule",
    "test_the_gap_is_counted_for_every_reaction_that_uses_a_remembered_answer",
    "test_a_chebi_lookup_that_goes_unanswered_never_leaves_a_rival_record_unjudged",
    "test_a_step_is_not_anchored_when_another_identified_enzyme_has_no_fitting_record",
]
for name, edits in MUTANTS.items():
    d = HERE / "mut6" / name
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(HERE / "tree_r6", d)
    f = d / MOD
    s = f.read_text(encoding="utf-8")
    for old, new in edits:
        assert s.count(old) == 1, (name, old)
        s = s.replace(old, new)
    f.write_text(s, encoding="utf-8")
    out = subprocess.run([sys.executable, "-I", "-X", "utf8", str(CHILD), str(d)] + [f"{t}|" for t in TESTS], capture_output=True, text=True, timeout=200)
    print(f"== mutant {name}: rc {out.returncode}")
    print(out.stdout.strip())
    if out.stderr.strip():
        print("STDERR", out.stderr.strip()[-1200:])
print("MUT6_DONE")
