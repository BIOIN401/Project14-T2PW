"""VIS-15: replay one equivalence fixture's app arm with the KEGG-SID change switched off (old) or on (new), and with
--write re-record the fixture's live pins from the new arm. One process per mode (replay_env needs a fresh interpreter).
usage: rerecord15.py sour|farnesol OUTDIR old|new [--write]
farnesol needs PYTHONHASHSEED=0 set when the interpreter starts (harness.SECOND_CASE), so it runs without -I.
--write (new only): recorded.canonical_payload = the new replay payload with every retrieved_at stamp taken back from the
live payload (the replay freezes the clock; the live stamps stay), its sha; for sour also the PWML sha / files / bytes and
the byte count in outcome.message."""
import gzip, json, os, sys, tempfile
from pathlib import Path

ROOT = Path("C:/t/vis15")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import pytest  # noqa: E402
from equivalence import harness, llm_replay  # noqa: E402

case_name, out, mode = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
spec = harness.CASES["sour_taste_v2" if case_name == "sour" else "farnesol_research"]
if case_name == "farnesol" and os.environ.get("PYTHONHASHSEED") != spec["hash_seed"]:
    sys.exit("farnesol needs PYTHONHASHSEED=%s" % spec["hash_seed"])
fx = harness.load_fixture(spec["fixture"])
rec = fx["recorded"]
mp = pytest.MonkeyPatch()
harness.replay_env(mp, fx)
from t2pw.mapping import enrich_entities  # noqa: E402
from t2pw.pwml import writer  # noqa: E402
from t2pw.pipeline.gate_reports import payload_sha256  # noqa: E402

if mode == "old":  # the three VIS-15 changes undone: KEGG link parsed as pubchem_id, no rename, writer's old or-chain
    real_parse = enrich_entities._parse_kegg_entry_text

    def old_parse(text):
        parsed = real_parse(text)
        refs = parsed.get("cross_references") or {}
        if "pubchem_sid" in refs:
            parsed["cross_references"] = {("pubchem_id" if k == "pubchem_sid" else k): v for k, v in refs.items()}
        return parsed
    mp.setattr(enrich_entities, "_parse_kegg_entry_text", old_parse)
    mp.setattr(enrich_entities, "_kegg_pubchem_is_a_sid", lambda source: source)
    mp.setattr(writer, "_pubchem_cid_not_a_kegg_sid",
               lambda record, db_row, mapped_ids: db_row.get("pubchem_cid") or record.get("pubchem_cid") or mapped_ids.get("pubchem") or None)

with tempfile.TemporaryDirectory() as d:
    app = harness.run_app_arm(Path(d) / "a", llm_replay.Cassette("replay", fx["entries"]), 240.0, fx["case"])
payload = app["canonical_payload"]
(out / f"payload_{mode}.json").write_text(json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
if app["xml"]:
    (out / f"pathway_{mode}.pwml").write_bytes(app["xml"])
live = rec["canonical_payload"]
L, R = harness.leaves(live), harness.leaves(payload)
diff = sorted(k for k in set(L) | set(R) if L.get(k, "<absent>") != R.get(k, "<absent>") and not k.endswith("/retrieved_at"))
summary = {"case": case_name, "mode": mode, "misses": len(app["misses"]), "refused": len(app["refused"]),
           "outcome": {k: app["outcome"].get(k) for k in ("status", "stage", "message")},
           "pwml_sha256": harness.sha256(app["xml"]) if app["xml"] else None, "pwml_bytes": len(app["xml"]),
           "pin_pwml_sha256": rec.get("pwml_sha256"), "pin_pwml_bytes": rec.get("pwml_bytes"),
           "pwml_matches_pin": (harness.sha256(app["xml"]) if app["xml"] else None) == rec.get("pwml_sha256"),
           "payload_leaves_differing_from_live_except_stamps": [[k, L.get(k, "<absent>"), R.get(k, "<absent>")] for k in diff]}
(out / f"summary_{mode}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
print("RESULT", case_name, mode, "misses", summary["misses"], "refused", summary["refused"], "pwml", summary["pwml_sha256"],
      summary["pwml_bytes"], "matches_pin", summary["pwml_matches_pin"], "payload_leaves_differing", len(diff))
for row in summary["payload_leaves_differing_from_live_except_stamps"]:
    print("  LEAF", row)


def with_live_stamps(new, old):
    if isinstance(new, dict):
        return {k: (old[k] if k == "retrieved_at" and isinstance(old, dict) and k in old else
                    with_live_stamps(v, old.get(k) if isinstance(old, dict) else None)) for k, v in new.items()}
    if isinstance(new, list):
        return [with_live_stamps(v, old[i] if isinstance(old, list) and i < len(old) else None) for i, v in enumerate(new)]
    return new


if "--write" in sys.argv:
    assert mode == "new"
    orig = gzip.decompress(spec["fixture"].read_bytes()).decode("utf-8")
    assert json.dumps(harness.load_fixture(spec["fixture"]), indent=1, sort_keys=True, ensure_ascii=False) == orig  # round trip
    new_live = with_live_stamps(payload, live)
    NL = harness.leaves(new_live)
    left = sorted(k for k in set(NL) | set(R) if NL.get(k) != R.get(k) and not k.endswith("/retrieved_at"))
    assert not left, left[:5]
    old_sha = rec["canonical_payload_sha256"]
    rec["canonical_payload"] = new_live
    rec["canonical_payload_sha256"] = payload_sha256(new_live)
    print("canonical_payload_sha256", old_sha, "->", rec["canonical_payload_sha256"])
    if rec.get("pwml_sha256") and app["xml"] and harness.sha256(app["xml"]) != rec["pwml_sha256"]:
        oldn, n = rec["pwml_bytes"], len(app["xml"])
        print("pwml_sha256", rec["pwml_sha256"], "->", harness.sha256(app["xml"]), "bytes", oldn, "->", n)
        rec["pwml_sha256"], rec["pwml_files"], rec["pwml_bytes"] = harness.sha256(app["xml"]), app["pwml_files"], n
        rec["outcome"]["message"] = rec["outcome"]["message"].replace(str(oldn), str(n))
        print("message:", rec["outcome"]["message"])
    text = json.dumps(fx, indent=1, sort_keys=True, ensure_ascii=False)
    spec["fixture"].write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    print("WROTE", spec["fixture"])
mp.undo()
