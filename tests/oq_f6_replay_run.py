"""F6 test helper, run in the worker's child process: ``run_pathway`` over the recorded sour-taste answers.

``t2pw.web.worker`` starts ``python -m t2pw.web.worker --child tests_module:run`` and the child calls
``run(request)``. Here ``run`` is the real ``t2pw.service.pathway.run_pathway`` under the recorded LLM, HTTP and
database answers of ``tests/fixtures/equivalence`` (the equivalence tests' own replay), in an isolated project
root. The only thing replaced is the part that reaches the network or a PDF parser, per ``F6_REPLAY_MODE``:

* ``text``   nothing: the pasted or uploaded text is the recorded paper;
* ``name``   the paper search returns the recorded paper (the search itself needs the network);
* ``pmids``  the PubMed-ID lookup returns the recorded paper;
* ``pdf``    the PDF parser returns the recorded paper's text for the uploaded file;
* ``mix``    pasted text, a PubMed ID and an uploaded text file each carry one third of the recorded paper (split at
  blank lines, see :func:`split3`), and the app joins them in the order it always does, so the pipeline reads the paper;
* ``fail_*`` the real input code with the network answering "no", "outage", or a PDF with no text, or the run
  crashing: no pipeline, no model call.

So the pipeline, the audit, the mapping, the export and the result writer all run for real; the answers are the
recorded ones. A prompt the recording does not hold is a ``ReplayMiss`` and fails the job.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import List

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

AUDIT_TIMEOUT_SECONDS = 1800  # as the equivalence tests: the audit loop must end by its own data, not by the clock
CRASH_TEXT = "boom at C:/secret_server_dir/pipeline/stage1.py line 12"


def split3(text: str) -> List[str]:
    """The paper as three parts, cut at the spaces nearest to a third and two thirds. The app joins parts with a blank line, so the
    text the pipeline reads differs from the paper in whitespace only; the child puts the exact recorded text back (``mix`` mode)
    after checking that the words are the same, so the recorded answers still apply."""
    text = text.strip()
    cuts = [text.index(" ", len(text) * k // 3) for k in (1, 2)]
    return [text[:cuts[0]].strip(), text[cuts[0]:cuts[1]].strip(), text[cuts[1]:].strip()]


def run(request):
    import pytest

    from equivalence import harness, llm_replay
    from t2pw.service import defaults, inputs
    from t2pw.service.pathway import run_pathway

    fixture = harness.load_fixture()
    case = fixture["case"]
    mode = os.environ.get("F6_REPLAY_MODE", "text")
    mp = pytest.MonkeyPatch()
    harness.replay_env(mp, fixture)
    root = harness.new_root(Path(tempfile.mkdtemp(prefix="f6-root-", dir=os.environ["F6_REPLAY_BASE"])) / "root")
    cassette = llm_replay.Cassette("replay", fixture["entries"])
    cassette.install(mp)
    harness.isolate(mp, root)
    harness.freeze_clock(mp)
    mp.setattr(defaults, "AUDIT_TIMEOUT_SECONDS", AUDIT_TIMEOUT_SECONDS)

    if mode == "name":
        from t2pw.batch.fetch import BatchPaper

        paper = BatchPaper(paper_id=case["paper_id"], title=case["title"], requested_pathway=case["requested_pathway"],
                           requested_organism=case["requested_organism"], topic=case["topic"], full_text=case["full_text"])
        mp.setattr(inputs, "resolve_name", lambda pathway, organism="", count=1, **kw: inputs.NameInputs(
            inputs.name_to_spec(pathway, organism, count), inputs.name_to_spec(pathway, organism, count).requested_scope(),
            [paper], [], {}, ""))
    elif mode in ("pmids", "mix"):
        text = case["full_text"] if mode == "pmids" else split3(case["full_text"])[1]
        mp.setattr(inputs, "resolve_pmids", lambda pmids, **kw: [
            inputs.PmidResult(str(p), inputs.OK, pmcid=case["paper_id"], text=text) for p in pmids])
    elif mode == "pdf":
        mp.setattr(inputs, "parse_pdf", lambda path, **kw: {"text": case["full_text"], "method": "text", "error": ""})
    elif mode == "fail_name_none":  # the real search code, a search that finds nothing
        real = inputs.resolve_name
        mp.setattr(inputs, "resolve_name", lambda pathway, organism="", count=1, **kw: real(
            pathway, organism, count, fetch_fn=lambda specs, stats=None, **k: ([], [])))
    elif mode == "fail_name_outage":  # the real search code, the search service not answering
        real = inputs.resolve_name
        reason = sorted(inputs._SEARCH_ERRORS)[0]
        mp.setattr(inputs, "resolve_name", lambda pathway, organism="", count=1, **kw: real(
            pathway, organism, count, fetch_fn=lambda specs, stats=None, **k: ([], [{"reason": reason}])))
    elif mode == "fail_pmid_no_fulltext":  # the real PubMed-ID code: the ID has no open-access full text
        mp.setattr(inputs, "_idconv", lambda ids, http, throttle=None: {i: "" for i in ids})
        mp.setattr(inputs, "HttpClient", lambda *a, **k: object())
    elif mode == "fail_pmid_outage":  # the real PubMed-ID code: the lookup service not answering
        def down(ids, http, throttle=None):
            raise ConnectionError("lookup service down at C:/secret_server_dir/net.py")
        mp.setattr(inputs, "_idconv", down)
        mp.setattr(inputs, "HttpClient", lambda *a, **k: object())
    elif mode == "fail_crash":
        raise RuntimeError(CRASH_TEXT)
    elif mode == "fail_exit":
        os._exit(3)

    if mode == "mix":
        from t2pw.service import extraction
        real_assemble = extraction.assemble_inputs

        def assemble(*args, **kw):
            got = real_assemble(*args, **kw)
            assert got.failure is None and " ".join(got.text.split()) == " ".join(case["full_text"].split()), \
                "the three inputs did not add up to the recorded paper"
            return type(got)(text=case["full_text"])
        mp.setattr(extraction, "assemble_inputs", assemble)

    try:
        result = run_pathway(request)
    finally:
        assert not cassette.misses and not cassette.refused, (cassette.misses[:3], cassette.refused[:3])
    return result
