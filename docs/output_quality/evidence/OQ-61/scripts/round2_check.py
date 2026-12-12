"""round2_check.py: the three new OQ-61 round-2 tests, run directly with a MonkeyPatch (a dev check; the real run is the queued pytest)."""
import os
import sys
import traceback

os.environ["T2PW_OFFLINE_CURATOR"] = "1"
sys.path.insert(0, "C:/t/oq/OQ-61/src")
sys.path.insert(0, "C:/t/oq/OQ-61/tests")
sys.stdout.reconfigure(encoding="utf-8")
from _pytest.monkeypatch import MonkeyPatch  # noqa: E402
import test_oq_61_cycle_ring as T  # noqa: E402

for fn in (T.test_3_a_selfcheck_that_raises_on_the_ring_leaves_the_ordinary_drawing,
           T.test_3_a_ring_is_not_offered_with_as_many_selfcheck_failures_as_the_best_drawing,
           T.test_1_a_search_that_runs_out_of_its_budget_says_so_and_draws_no_ring):
    mp = MonkeyPatch()
    try:
        fn(mp)
        print("PASS", fn.__name__)
    except Exception as e:  # noqa: BLE001
        print("FAIL", fn.__name__, repr(e)[:300])
        traceback.print_exc(limit=4)
    finally:
        mp.undo()
