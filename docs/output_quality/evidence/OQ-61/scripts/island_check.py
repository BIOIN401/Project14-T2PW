"""island_check.py: call the OQ-61 test functions that need no fixtures, directly (a dev check; the real run is the queued pytest)."""
import os
import sys

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-61/src")
sys.path.insert(0, "C:/t/oq/OQ-61/tests")
sys.stdout.reconfigure(encoding="utf-8")
import test_oq_61_cycle_ring as T  # noqa: E402

for name, fn, args in [
    ("box urea", T.test_4_every_drawing_lies_inside_the_box_of_its_own_place, (T.urea(),)),
    ("box island", T.test_4_every_drawing_lies_inside_the_box_of_its_own_place, (T.urea_with_island(),)),
    ("regulated tall", T.test_4_both_regulation_views_of_a_ring_pass_selfcheck_and_every_node_is_in_the_geometry, ("tall",)),
    ("regulated wide", T.test_4_both_regulation_views_of_a_ring_pass_selfcheck_and_every_node_is_in_the_geometry, ("wide",)),
    ("ring drawing island tall", T.test_4_the_ring_drawing_passes_selfcheck_and_draws_every_node_once, (T.urea_with_island(), "tall")),
]:
    try:
        fn(*args)
        print("PASS", name)
    except Exception as e:  # noqa: BLE001
        import traceback
        print("FAIL", name, repr(e)[:300])
        traceback.print_exc(limit=3)
