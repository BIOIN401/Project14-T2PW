"""Job 106: a reply that trickles has a total time limit, and a failed model try that may be billed is counted.
A real local HTTP server on 127.0.0.1; no network, no fake replies."""
import contextlib
import http.server
import json
import threading
import time
import urllib.request

import pytest

from t2pw_slim.llm.client import LLM, LLMError, urllib_transport
from t2pw_slim.lookup.http import FetchError, Throttle, UrllibFetcher
from t2pw_slim.out.report import llm_use

from sample import settings


@contextlib.contextmanager
def server(status=200, body=b"", trickle=False):
    """One answer for every request. trickle: a blank every 0.1 s for ever, so no single read is ever slow."""
    stop = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status)
            self.end_headers()
            if not trickle:
                self.wfile.write(body)
                return
            with contextlib.suppress(OSError):
                while not stop.wait(0.1):
                    self.wfile.write(b" ")
                    self.wfile.flush()
        do_POST = do_GET

        def log_message(self, *a):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{s.server_address[1]}/"
    finally:
        stop.set()
        s.shutdown()
        s.server_close()


def test_a_trickling_lookup_ends():
    with server(trickle=True) as url:
        f = UrllibFetcher(Throttle(0), retries=0, timeout=0.2)
        t = time.monotonic()
        with pytest.raises(FetchError, match="tries"):
            f.get_text(url)
    assert time.monotonic() - t < 10  # the reply never ends


def test_trickling_model_replies_end_the_calls_and_are_counted(tmp_path):
    with server(trickle=True) as url:
        llm = LLM(settings(tmp_path), transport=lambda _u, h, b, _t: urllib_transport(url, h, b, 0.3), sleep=lambda x: None)
        t = time.monotonic()
        with pytest.raises(LLMError, match="twice in a row"):
            llm.ask_json("s", "u", "v:1")
    assert time.monotonic() - t < 10
    use = llm_use(llm.calls)
    assert use["live_calls"] == 2 and use["cost_credits"] == "not reported"


def test_an_error_inside_a_200_reply_is_counted_with_its_usage(tmp_path):
    body = json.dumps({"error": {"code": 400, "message": "x"}, "usage": {"cost": 0.5}}).encode()
    with server(body=body) as url:
        llm = LLM(settings(tmp_path), transport=lambda _u, h, b, t: urllib_transport(url, h, b, t))
        with pytest.raises(LLMError):
            llm.ask_json("s", "u", "v")
    assert llm_use(llm.calls)["cost_credits"] == 0.5


def test_a_refused_status_and_a_request_that_never_left_are_not_counted(tmp_path):
    with server(status=429, body=b"{}") as url:
        llm = LLM(settings(tmp_path), transport=lambda _u, h, b, t: urllib_transport(url, h, b, t), sleep=lambda x: None)
        with pytest.raises(LLMError, match="retries"):
            llm.ask_json("s", "u", "v")
        assert llm.calls == []
    llm = LLM(settings(tmp_path), transport=lambda _u, h, b, t: urllib_transport("nope://x", h, b, t), sleep=lambda x: None)
    with pytest.raises(LLMError, match="retries"):  # URLError before anything is sent
        llm.ask_json("s", "u", "v2")
    assert llm.calls == []
