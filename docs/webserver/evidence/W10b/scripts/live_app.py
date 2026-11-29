"""W10b live check: the worktree's site on 127.0.0.1:8822 with the freshly built index and the PWML mirror exported from the DB."""
import os
import sys

sys.path.insert(0, "C:/t/ws-search2/src")
from dotenv import load_dotenv

load_dotenv("C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.env", override=False)  # LLM + NCBI settings; never printed
os.environ["T2PW_PATHBANK_INDEX"] = "C:/t/ws-search2-work/index/pathbank_index.sqlite"
os.environ["T2PW_PATHBANK_FILES"] = "C:/t/ws-search2-work/mirror"
import uvicorn

from t2pw.web.app import create_app

app = create_app("C:/t/ws-search2-work/live/jobs.sqlite", "C:/t/ws-search2-work/live/work", "", rate_limit=50)
uvicorn.run(app, host="127.0.0.1", port=8822, log_level="info")
