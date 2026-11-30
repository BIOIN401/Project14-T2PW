"""W9K: the container glue builds the app with the env caps and re-exports the real run_pathway."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "docker"))


def test_create_app_applies_caps_and_run_fn(tmp_path, monkeypatch):
    import t2pw_container
    from t2pw.service.pathway import run_pathway
    from t2pw.web import jobs, limits

    monkeypatch.setenv("T2PW_DB", str(tmp_path / "j.sqlite"))
    monkeypatch.setenv("T2PW_WORK_ROOT", str(tmp_path / "w"))
    monkeypatch.setenv("T2PW_RATE_LIMIT", "7")
    monkeypatch.setenv("T2PW_MAX_QUEUED", "9")
    monkeypatch.setattr(limits, "RATE_LIMIT_SUBMISSIONS", 2)
    monkeypatch.setattr(jobs, "MAX_QUEUED_ITEMS", 5)
    app = t2pw_container.create_app()
    assert limits.RATE_LIMIT_SUBMISSIONS == 7 and jobs.MAX_QUEUED_ITEMS == 9
    assert app.state.rate["limit"] == 7
    assert t2pw_container.run_pathway is run_pathway
