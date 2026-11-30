"""VIS-14: new sha/bytes of the replayed sour-taste leg PWML (orch768), same setup as tests/test_orch768_replay_corpus.py.
usage: rerecord14b.py OUTDIR [--write]"""
import gzip, hashlib, importlib.util, json, os, sys, tempfile
from pathlib import Path
ROOT = Path("C:/t/vis14"); sys.path[:0] = [str(ROOT / "src")]
os.environ["T2PW_FINAL_PAYLOAD"] = "0"; os.environ["T2PW_PWML_LAYOUT"] = "v1"; os.environ["T2PW_OFFLINE_CURATOR"] = "1"
FIX = ROOT / "tests/fixtures/orch768"
spec = importlib.util.spec_from_file_location("h", ROOT / "docs/pwml_recovery_sprint/evidence/orch768_replay_corpus.py")
H = importlib.util.module_from_spec(spec); spec.loader.exec_module(H)
SOUR = "ORCH-767/sour_taste_v2-strict/2026-10-24_0042"
legs = json.loads((FIX / "legs.json").read_text(encoding="utf-8"))["legs"]
inputs = Path(tempfile.mkdtemp()); out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for leg in legs:
    for meta in leg["inputs"].values():
        if meta["path"]:
            raw = meta["path"][:-3]; (inputs / raw).parent.mkdir(parents=True, exist_ok=True)
            (inputs / raw).write_bytes(gzip.decompress((FIX / meta["path"]).read_bytes())); meta["path"] = raw
T = H.load_tree(None); H.probe_offline()
leg = [l for l in legs if l["id"] == SOUR][0]
od = Path(tempfile.mkdtemp()) / "o"
rec = H.replay_leg(T, leg, od, primary=inputs); H.Offline.uninstall()
files = list(od.rglob("pathway.review_required.pwml")); assert len(files) == 1, files
b = files[0].read_bytes(); new = hashlib.sha256(b).hexdigest()
old = leg["inputs"]["pathway.review_required.pwml"]
print("RESULT", old["sha256"], old["bytes"], "->", new, len(b), "matches_leg", rec.get("pwml_matches_leg"))
(out / "orch768_sour_new.pwml").write_bytes(b)
if "--write" in sys.argv:
    for p in (FIX / "legs.json", ROOT / "docs/pwml_recovery_sprint/evidence/orch768_corpus_manifest.json"):
        s = p.read_bytes().decode("utf-8"); assert s.count(old["sha256"]) == 1, p
        s = s.replace(old["sha256"], new)
        ob, nb = f'"bytes": {old["bytes"]},', f'"bytes": {len(b)},'
        i = s.index(new); j = s.rfind(ob, 0, i); assert j > 0 and i - j < 200, (p, j, i)
        s = s[:j] + nb + s[j + len(ob):]
        p.write_bytes(s.encode("utf-8"))
    print("WROTE")
