"""Test-only worker run-fn: spawn a grandchild sleeper, record pids, then sleep (W9K stop-path proof)."""
import os
import subprocess
import sys
import time
from pathlib import Path

from t2pw.service.pathway import PathwayResult, STATUS_PASS, STAGE_INIT


def run_pathway(req):
    gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
    Path("/data/sleeper.pids").write_text(f"{os.getpid()} {gc.pid}\n")
    time.sleep(3600)
    return PathwayResult(status=STATUS_PASS, stage=STAGE_INIT)
