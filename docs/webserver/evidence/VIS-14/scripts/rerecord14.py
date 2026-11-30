"""VIS-14: re-record the byte pins of tests/fixtures/equivalence/sour_taste_v2_strict.json.gz.
usage: rerecord14.py OUTDIR old|new [--write]   (old = writer step switched off: must reproduce the OLD pin)"""
import gzip, json, sys, tempfile, types
from pathlib import Path
ROOT = Path("C:/t/vis14"); sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import pytest
from equivalence import harness, llm_replay
from t2pw.pwml import writer
out = Path(sys.argv[1]); label = sys.argv[2]; out.mkdir(parents=True, exist_ok=True)
fx = harness.load_fixture(); rec = fx["recorded"]
mp = pytest.MonkeyPatch(); harness.replay_env(mp, fx)
if label == "old": mp.setattr(writer.DeterministicPwmlBuilder, "_short_protein_labels", lambda self: None)
with tempfile.TemporaryDirectory() as d:
    app = harness.run_app_arm(Path(d) / "a", llm_replay.Cassette("replay", fx["entries"]), 240.0, fx["case"])
(out / f"pathway_{label}.pwml").write_bytes(app["xml"])
sha, n = harness.sha256(app["xml"]), len(app["xml"])
print("RESULT", label, sha, n, app["pwml_files"], "| pin", rec["pwml_sha256"], rec["pwml_bytes"], rec["pwml_files"])
if label == "old":
    print("old matches pin:", sha == rec["pwml_sha256"] and app["pwml_files"] == rec["pwml_files"])
if "--write" in sys.argv:
    oldn = rec["pwml_bytes"]
    rec["pwml_sha256"] = sha; rec["pwml_files"] = app["pwml_files"]; rec["pwml_bytes"] = n
    rec["outcome"]["message"] = rec["outcome"]["message"].replace(str(oldn), str(n))
    print("message:", rec["outcome"]["message"])
    text = json.dumps(fx, indent=1, sort_keys=True, ensure_ascii=False)
    harness.FIXTURE.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
