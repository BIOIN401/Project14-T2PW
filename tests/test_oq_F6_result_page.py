"""OQ-F6: the drawing on the result page and the SBML it offers come from the same payload; a job that cannot
give them says so in plain words.

Offline: FastAPI test client, a fake child-process runner (the real one is exercised by
``test_oq_F6_every_input.py``). Found by tracing the page: it showed ``pathway.png`` (the review step's draft
graph, or the PathBank-style render of the PWML) while the SBML link made the file from ``final_mapped.json``
through ``vision.generate``, so the picture and the file were two different drawings of two different models.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from t2pw.service.pathway import PathwayResult
from t2pw.vision import serve
from t2pw.web.app import create_app
from t2pw.web.jobs import JobStore, result_to_dict

FIXTURE = Path(__file__).parent / "data" / "vision" / "generate" / "run56_final_mapped.json"
SID_RX = re.compile(r"/job/([0-9a-f]{32})$")
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32


class Site:
    def __init__(self, tmp: Path):
        self.db, self.work = tmp / "jobs.sqlite", tmp / "work"
        self.app = create_app(self.db, self.work, "https://t2pw.test", rate_limit=100, rate_secret=b"k")
        self.client = TestClient(self.app, follow_redirects=False)
        self.calls = []
        self.fixture = FIXTURE

    def job(self, result=None, *, payload=True, image=True, pwml=True) -> str:
        r = self.client.post("/submit", data={"name_1": "glycolysis", "organism_1": "Homo sapiens", "consent": "1"})
        assert r.status_code == 303, r.text
        sid = SID_RX.search(r.headers["location"]).group(1)
        st = JobStore(self.db)
        item = st.claim_next(3600)
        out = self.work / ("item-%d" % item["id"]) / "attempt-1" / "out"
        out.mkdir(parents=True)
        d = result_to_dict(PathwayResult(status="pass"))
        d.update(release_status={"status": "release_ready"})
        if pwml:
            (out / "pathway.pwml").write_bytes(b"<pwml/>")
            d["pwml_path"] = str(out / "pathway.pwml")
        if image:
            (out / "pathway.png").write_bytes(PNG)
            d["image_path"] = str(out / "pathway.png")
        if payload:
            (out / "final_mapped.json").write_bytes(self.fixture.read_bytes())
        d.update(result or {})
        st.finish(item["id"], 1, d, 0)
        st.close()
        self.out = out
        return sid


@pytest.fixture
def site(tmp_path, monkeypatch):
    s = Site(tmp_path)
    s.refuse = None

    def fake(run_dir, slug, fmt, **kw):
        s.calls.append((Path(run_dir), slug, fmt))
        if s.refuse is not None:
            raise s.refuse
        p = serve.cache_dir(run_dir) / ("%s.%s" % (serve.fs_slug(slug), fmt))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"FAKE-" + fmt.encode())
        return p

    monkeypatch.setattr(serve, "run_generate", fake)
    monkeypatch.setenv("T2PW_OFFLINE_CURATOR", "1")
    return s


def test_the_page_shows_the_drawing_the_sbml_is_made_from_and_not_the_draft_picture(site):
    sid = site.job()
    page = site.client.get("/job/%s/0" % sid).text
    assert 'hx-get="/job/%s/0/vision"' % sid in page
    assert "/file/image" not in page and "/file/svg" not in page and "Pathway diagram" not in page, "a second, different drawing"
    assert "Preparing the drawing and the SBML file" in page, "the visitor is told what is loading"
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "/job/%s/0/download/svg?scope=default&amp;inline=1" % sid in panel, "the drawing of the default view is in the panel"
    assert "/job/%s/0/download/sbml?scope=default" % sid in panel, "and the SBML of that same view is offered beside it"
    assert site.calls == [(site.out.resolve(), "default", "svg")], "the panel makes the default view first, as the view page does"


@pytest.mark.parametrize("scope", ["paper", "default", "full", "hops:3"])
def test_every_scope_draws_and_offers_the_sbml_of_the_same_scope(site, scope):
    sid = site.job()
    page = site.client.get("/job/%s/0/view" % sid, params={"scope": scope}).text
    slug = "default" if scope == "default" else scope
    assert "/download/svg?scope=%s&amp;inline=1" % slug in page and "/download/sbml?scope=%s" % slug in page
    assert ("/file/image" in page) is False


def test_a_view_that_cannot_be_made_says_why_and_offers_no_file(site):
    site.refuse = serve.Refused("quarantine boundary refused the view: a step with an empty side")
    sid = site.job()
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "No file for this view" in panel and "a step with an empty side" in panel
    assert "download/sbml" not in panel and "download/svg" not in panel


def test_a_busy_server_is_said_in_the_panel(site):
    site.refuse = serve.Busy("the server is busy making another view, try again shortly")
    sid = site.job()
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "busy" in panel and "download/sbml" not in panel


def test_without_a_stored_payload_the_old_picture_stays_and_says_it_has_no_sbml(site):
    sid = site.job(payload=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "/file/image" in page, "the picture the run made is not taken away"
    assert "no sbml file" in page.lower()
    assert site.client.get("/job/%s/0/vision" % sid).text == ""


@pytest.mark.parametrize("res", [
    dict(status="fail", stage="post_pipeline", failure_kind="contract", release_status={"status": "diagnostic_only"}, pwml_path=None),
    dict(status="fail", stage="pwml_export", failure_kind="contract", message="PWML export failed: PWML required-field gate failed: x",
         release_status=None, pwml_path=None),
    dict(status="fail", stage="stage1", failure_kind="no_reactions", message="no reactions", release_status=None, pwml_path=None),
    dict(status="error", stage="init", failure_kind="crash", message="boom", release_status=None, pwml_path=None),
    dict(status="timeout", stage="init", failure_kind="timeout", message="killed", release_status=None, pwml_path=None),
])
def test_a_job_with_no_drawing_says_so_in_plain_words(site, res):
    sid = site.job(res, payload=False, image=False, pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "no drawing and no sbml file" in page.lower(), page[page.find("<h1"):][:1500]
    assert "Traceback" not in page and "[server path]" not in page


@pytest.mark.parametrize("message", [
    "PWML export failed: PWML required-field gate failed.",
    "PWML export failed: PWML IR validation failed.",
    "PWML export failed: PWML export stopped by the quarantine boundary: strict database check",
])
def test_a_run_only_the_pwml_file_failed_still_gets_drawing_and_sbml_and_one_plain_line(site, message):
    sid = site.job(dict(status="fail", stage="pwml_export", failure_kind="contract", message=message,
                        release_status=None, pwml_path=None), pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "PathWhiz (PWML) file could not be made" in page
    assert "Traceback" not in page  # (the attempts table and the panel quote the exporter's refusal, as before F6)
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "download/sbml" in panel and "download/svg" in panel
    assert site.client.get("/job/%s/0/download/sbml?scope=default" % sid).status_code == 200


def test_a_pwml_only_failure_without_a_kept_payload_does_not_promise_a_drawing(site):
    sid = site.job(dict(status="fail", stage="pwml_export", failure_kind="contract",
                        message="PWML export failed: PWML required-field gate failed.", release_status=None, pwml_path=None),
                   payload=False, pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "no drawing and no sbml file" in page.lower() and "Drawing and files ready" not in page


@pytest.mark.parametrize("message", [
    "PWML export failed: stopped by validation-only pre-export Stage 3 revalidation",
    "PWML export failed: Pre-freeze canonicalization failed: x",
])
def test_a_run_whose_content_the_gates_refused_shows_no_draft_picture_as_the_result(site, message):
    sid = site.job(dict(status="fail", stage="pwml_export", failure_kind="contract", message=message,
                        release_status=None, pwml_path=None), pwml=False)  # the draft picture and a payload are on disk
    page = site.client.get("/job/%s/0" % sid).text
    assert "/file/image" not in page and "Pathway diagram" not in page
    assert "no drawing and no sbml file" in page.lower()
    assert site.client.get("/job/%s/0/vision" % sid).text == ""


def test_a_diagnostic_only_run_shows_no_draft_picture_as_the_result(site):
    sid = site.job(dict(status="fail", stage="post_pipeline", failure_kind="contract", pwml_path=None,
                        release_status={"status": "diagnostic_only", "reasons": ["strict_technical_gates_blocked_export"]}), pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "/file/image" not in page and "no drawing and no sbml file" in page.lower()


def test_a_pathbank_answer_says_it_is_not_a_run_and_offers_the_run_button():
    src = (Path(__file__).parents[1] / "src" / "t2pw" / "web" / "templates" / "pathbank.html").read_text(encoding="utf-8")
    assert "not a T2PW run" in src and "Generate from literature instead" in src and "no T2PW drawing or SBML" in src


SCOPES_DIFFER = Path(__file__).parent / "data" / "vision" / "generate" / "pmc11487621_scopes_differ_final_mapped.json"  # PMC11487621: paper and default differ


def test_each_scope_serves_its_own_drawing_and_its_own_sbml_for_a_pathway_whose_scopes_differ(site, monkeypatch):
    """Review S4: the sour-taste fixture draws the same in every scope, so it cannot catch a scope mix-up. Here the real generator makes
    the files (in this process); the served drawing and SBML of each scope must be that scope's, agree with each other, and differ between scopes."""
    import json
    import sys

    from t2pw.vision import generate as G
    from t2pw.vision.payload import big_from_run
    sys.path.insert(0, str(Path(__file__).parent))
    import oq_f6_agree as agree

    def real(run_dir, slug, fmt, **kw):
        big = big_from_run(run_dir)
        p = serve.cache_dir(run_dir) / ("%s.%s" % (serve.fs_slug(slug), fmt))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(G.generate(big, G.parse_scope(slug), fmt, offline=True))
        return p

    monkeypatch.setattr(serve, "run_generate", real)
    site.fixture = SCOPES_DIFFER
    sid = site.job()
    got = {}
    for scope in ("paper", "default", "full", "hops:2"):
        svg = site.client.get("/job/%s/0/download/svg?scope=%s&inline=1" % (sid, scope))
        sbml = site.client.get("/job/%s/0/download/sbml?scope=%s" % (sid, scope))
        assert svg.status_code == 200 and sbml.status_code == 200, scope
        got[scope] = (svg.text, sbml.text)
        assert agree.agree(*got[scope]) == [], scope
        big = big_from_run(site.out)
        assert svg.content == G.generate(big, G.parse_scope(scope), "svg", offline=True), "the served drawing is not %s's own" % scope
        assert sbml.content == G.generate(big, G.parse_scope(scope), "sbml", offline=True), "the served SBML is not %s's own" % scope
    assert got["paper"][0] != got["default"][0] and got["paper"][1] != got["default"][1], "the scopes of this pathway must differ"
    del json


def test_an_unsupported_view_is_said_in_plain_words_and_the_page_does_not_claim_a_drawing(site):
    """Review B1 on the page: the view refused for lack of any supported step shows the reason, no files, and not "Drawing and files ready"."""
    from t2pw.vision.generate import NO_SUPPORT_REASON
    site.refuse = serve.Refused(NO_SUPPORT_REASON)
    sid = site.job(dict(status="fail", stage="pwml_export", failure_kind="contract", message="PWML export failed: PWML required-field gate failed.",
                        release_status=None, pwml_path=None), pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "Drawing and files ready" not in page
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "No step of this pathway has support" in panel and "download/sbml" not in panel and "download/svg" not in panel
    assert "PWML export refused" not in panel


def test_a_busy_drawing_answers_at_once_and_the_panel_asks_again_by_itself(site):
    site.refuse = serve.Busy("the server is busy making other drawings, reload in a moment")
    sid = site.job()
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "Busy, reload in a moment" in panel and 'hx-trigger="load delay:5s"' in panel and "download/sbml" not in panel


def test_waiting_drawings_never_use_up_the_threads_that_serve_pages(tmp_path, monkeypatch):
    """Review S1: with one drawing running, only MAX_WAITERS requests may wait; the others get Busy at once."""
    import threading
    import time
    monkeypatch.setattr(serve, "LOCK_WAIT_S", 5.0)
    monkeypatch.setattr(serve, "MAX_WAITERS", 2)
    import subprocess

    def no_child(*a, **k):
        raise subprocess.TimeoutExpired("child", 1)  # the two that do get the lock must not start a real drawing
    monkeypatch.setattr(serve.subprocess, "run", no_child)
    assert serve._LOCK.acquire(timeout=5)  # one drawing is running
    results = []
    gate = threading.Event()

    def call(i):
        gate.wait()
        t0 = time.monotonic()
        try:
            serve.run_generate(tmp_path / ("r%d" % i), "default", "svg")
        except serve.Busy as e:
            results.append((time.monotonic() - t0, str(e)))
        except Exception as e:  # noqa: BLE001
            results.append((time.monotonic() - t0, type(e).__name__))

    ts = [threading.Thread(target=call, args=(i,)) for i in range(10)]
    [t.start() for t in ts]
    gate.set()
    time.sleep(1.0)
    fast = [r for r in results if r[0] < 1.0 and "other drawings" in r[1]]
    assert len(fast) == 8, results  # 10 requests, 2 may wait, 8 answered busy at once
    serve._LOCK.release()
    [t.join(30) for t in ts]
    assert serve._WAITING == 0


_REAL_RUN_GENERATE = serve.run_generate  # the fixture replaces it on `serve`; this is the real one


def test_a_page_is_served_in_under_a_second_while_forty_five_drawings_wait(site, monkeypatch):
    """Review S1, measured: 45 panel loads wait on one running drawing; /help must still answer at once (it took 29 s before the bound)."""
    import subprocess
    import threading
    import time
    monkeypatch.setattr(serve, "run_generate", _REAL_RUN_GENERATE)
    monkeypatch.setattr(serve, "LOCK_WAIT_S", 20.0)
    monkeypatch.setattr(serve.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired("child", 1)))
    sid = site.job()
    assert serve._LOCK.acquire(timeout=5)  # one drawing is running
    try:
        with TestClient(site.app, follow_redirects=False) as c:
            codes = []
            ts = [threading.Thread(target=lambda: codes.append(c.get("/job/%s/0/vision" % sid).status_code)) for _ in range(45)]
            [t.start() for t in ts]
            time.sleep(2.0)
            t0 = time.monotonic()
            assert c.get("/help").status_code == 200
            took = time.monotonic() - t0
            assert took < 1.0, "/help took %.1f s with 45 drawings waiting" % took
            serve._LOCK.release()
            [t.join(60) for t in ts]
            assert len(codes) == 45 and all(x == 200 for x in codes)
    finally:
        if serve._LOCK.locked():
            try:
                serve._LOCK.release()
            except RuntimeError:
                pass


ID_CODES = ["gate.protein_psat_is_missing_a_uniprot_or_drugbank_identifier", "gate.protein_x_is_missing_species_organism",
            "gate.generated_protein_complex_c_component_protein_p_is_missing_a_uniprot_or_drugb"]


def _diag(codes, reasons=("strict_technical_gates_blocked_export",)):
    return dict(status="fail", stage="post_pipeline", failure_kind="contract", issue_codes=list(codes), pwml_path=None,
                release_status={"status": "diagnostic_only", "reasons": list(reasons)})


def test_a_diagnostic_only_run_stopped_only_for_missing_identifiers_gets_drawing_and_sbml_with_a_plain_flag(site):
    """Review S5: 15 of the 32 saved post-pipeline stops name only missing identifiers or species (PWML-only)."""
    sid = site.job(_diag(ID_CODES), pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "drawn and marked" in page and "Diagnostic only" not in page and "no drawing and no sbml file" not in page.lower()
    panel = site.client.get("/job/%s/0/vision" % sid).text
    assert "download/sbml" in panel and "download/svg" in panel
    assert site.client.get("/job/%s/0/download/sbml?scope=default" % sid).status_code == 200
    assert "Done" in site.client.get("/job/%s" % sid).text or "No PWML" in site.client.get("/job/%s" % sid).text


@pytest.mark.parametrize("other", ["gate.protein_has_degree_after_normalization", "gate.gate_lifecycle", "gate.registry_validation_failed",
                                   "gate.unknown_protein_modifier_reference", "gate.generated_protein_complex_wrapper_c_must_be_listed"])
def test_a_diagnostic_only_run_with_any_content_gate_stays_refused(site, other):
    sid = site.job(_diag(ID_CODES + [other]), pwml=False)
    page = site.client.get("/job/%s/0" % sid).text
    assert "no drawing and no sbml file" in page.lower() and "/file/image" not in page
    assert site.client.get("/job/%s/0/vision" % sid).text == ""


def test_the_job_list_and_the_result_page_agree_when_the_pathway_data_is_gone(site):
    sid = site.job(dict(status="fail", stage="pwml_export", failure_kind="contract",
                        message="PWML export failed: PWML required-field gate failed.", release_status=None, pwml_path=None), payload=False, pwml=False)
    lst = site.client.get("/job/%s" % sid).text
    assert "Drawing and files ready" not in lst and "drawing and SBML below" not in lst


def test_the_email_counts_a_pwml_only_failure_with_a_drawing_as_finished():
    from t2pw.vision.refusal import pwml_only_result
    assert pwml_only_result(dict(status="fail", stage="pwml_export", message="PWML export failed: PWML required-field gate failed."))
    assert pwml_only_result(_diag(ID_CODES)) and not pwml_only_result(_diag(ID_CODES + ["gate.gate_lifecycle"]))
    assert not pwml_only_result(_diag(ID_CODES, reasons=("strict_technical_gates_blocked_export", "x")))


def test_the_open_original_link_serves_the_drawing_under_the_policy_that_lets_it_style_itself(site):
    from t2pw.web.app import SVG_FILE_CSP
    sid = site.job()
    r = site.client.get("/job/%s/0/download/svg?scope=default&inline=1" % sid)
    assert r.headers["content-security-policy"] == SVG_FILE_CSP
    r = site.client.get("/job/%s/0/download/sbml?scope=default" % sid)
    assert "style-src" not in r.headers["content-security-policy"]
