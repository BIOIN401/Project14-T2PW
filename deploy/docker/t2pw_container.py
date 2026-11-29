"""Container glue for the T2PW web server (Linux twin of deploy/local/t2pw_deploy.py). Not product code.

* ``t2pw_container:create_app``  - uvicorn ``--factory``: ``create_app_from_env`` plus the
  deployment caps ``T2PW_RATE_LIMIT`` (submissions per IP per 24 h) and ``T2PW_MAX_QUEUED``.
* ``t2pw_container:run_pathway`` - worker ``--run-fn``: the real pipeline entry point. The worker
  already runs it in its own process group, so there is no wrapper and no heavy lock: the one
  worker process is the only heavy job on a server.
"""

from __future__ import annotations

import os

from t2pw.service.pathway import run_pathway  # noqa: F401  (re-exported as the worker run-fn)


def create_app():
    from t2pw.web import app as web_app, jobs, limits

    limits.RATE_LIMIT_SUBMISSIONS = int(os.environ.get("T2PW_RATE_LIMIT", "2"))
    jobs.MAX_QUEUED_ITEMS = int(os.environ.get("T2PW_MAX_QUEUED", "5"))
    return web_app.create_app(os.environ["T2PW_DB"], os.environ["T2PW_WORK_ROOT"],
                              os.environ.get("T2PW_BASE_URL", ""),
                              rate_limit=limits.RATE_LIMIT_SUBMISSIONS,
                              trusted_proxies=os.environ.get("T2PW_TRUSTED_PROXIES"))
