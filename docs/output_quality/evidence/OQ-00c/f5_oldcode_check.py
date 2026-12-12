"""Run the new test against the OLD output_checks (git show of 164386c3) and the working tree one."""
import importlib.util
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, "C:/t/oq/OQ-00c/src")
sys.path.insert(0, "C:/t/oq/OQ-00c/tests")
old = subprocess.run(["git", "-C", "C:/t/oq/OQ-00c", "show", "164386c3:src/t2pw/vision/checks/output_checks.py"], capture_output=True, check=True).stdout
open("C:/t/vis-runs/scratch/oq/old_output_checks.py", "wb").write(old)
import test_oq_00c_output_checks as T  # noqa: E402
from t2pw.vision.checks import output_checks as NEW  # noqa: E402

spec = importlib.util.spec_from_file_location("old_output_checks", "C:/t/vis-runs/scratch/oq/old_output_checks.py")
OLD = importlib.util.module_from_spec(spec)
sys.modules["old_output_checks"] = OLD
spec.loader.exec_module(OLD)
for tag, mod in (("old", OLD), ("new", NEW)):
    T.OC = mod
    for name in ("test_r5_two_steps_sharing_a_cofactor_pair_do_not_excuse_each_others_products", "test_r5_one_payload_step_for_two_reference_steps_is_not_accused_of_the_other_steps_molecules"):
        try:
            getattr(T, name)()
            print(tag, name, "PASS")
        except AssertionError as e:
            print(tag, name, "FAIL", repr(e)[:200])
