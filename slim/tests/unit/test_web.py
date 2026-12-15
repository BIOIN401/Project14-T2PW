"""Local web page: submit, job page, file serving, nothing outside the run folder."""
import time
import urllib.request
from types import SimpleNamespace

from sample import settings

from t2pw_slim.web.app import serve


def test_submit_and_fetch(tmp_path):
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    (run_dir / "pathway.json").write_text('{"name": "x"}')
    (run_dir / "secret.env").write_text("no")
    seen = []

    def runner(req, s):
        seen.append(req)
        return SimpleNamespace(status="ok", run_dir=run_dir, message="")
    srv = serve(settings(tmp_path), port=0, runner=runner, block=False)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        body = b"pmids=38170905%2C+1&name=&organism=Homo+sapiens&text="
        req = urllib.request.Request(base + "/submit", data=body,
                                     headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req) as r:
            page = r.read().decode()
            url = r.geturl()
        assert "/job/" in url and "Job" in page
        for _ in range(50):
            if srv.jobs.jobs[url.rsplit("/", 1)[1]]["state"] == "ok":
                break
            time.sleep(0.05)
        assert seen[0].pmids == ["38170905", "1"] and seen[0].organism == "Homo sapiens"
        with urllib.request.urlopen(url + "/file/pathway.json") as r:
            assert r.read() == b'{"name": "x"}'
        for bad in ("/file/secret.env", "/file/..%2Fx"):
            try:
                urllib.request.urlopen(url + bad)
                raise AssertionError("served " + bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()
