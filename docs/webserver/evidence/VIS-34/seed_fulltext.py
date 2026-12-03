"""Seed the full-text cache the way a pinned run would: seed_fulltext.py <tree> <topics-dir> [--cache-dir DIR]

Calls the tree's own fetch_full_text(CandidatePaper(id=PMCID, source="pinned")), the exact call
batch/fetch.py makes for a pinned topic, so the cache key (sha256 of {id.lower(), source}[:32]) and file
(<root>/fulltext/<key>.json) match a real run. Default root = <tree>/data/rag_index/acquire_cache (git-ignored).
--cache-dir redirects the root (test only). A failed fetch writes nothing (VIS-23); it is reported as FAIL.
"""
import re
import sys
from pathlib import Path

args = sys.argv[1:]
cache_dir = None
if "--cache-dir" in args:
    i = args.index("--cache-dir")
    cache_dir = Path(args[i + 1])
    del args[i:i + 2]
tree, topics = Path(args[0]), Path(args[1])
sys.path.insert(0, str(tree / "src"))

from t2pw.rag import acquire  # noqa: E402

root = (cache_dir or acquire._default_cache_dir()) / "fulltext"
print(f"tree={tree} cache_root={root}")
bad = 0
for f in sorted(topics.glob("*.txt")):
    for line in f.read_text(encoding="utf-8").splitlines():
        m = re.search(r"PMC\d+", line)
        if not m:
            continue
        pmcid = m.group(0)
        cand = acquire.CandidatePaper(id=pmcid, source="pinned")
        text = acquire.fetch_full_text(cand, cache_dir=cache_dir)
        key = acquire._hash_key({"id": pmcid.lower(), "source": "pinned"})
        path = root / f"{key}.json"
        if text.strip() and path.exists():
            head = " ".join(text[:80].split())
            print(f"OK   {f.name} {pmcid} {path} len={len(text)} head={head!r}")
        else:
            bad += 1
            print(f"FAIL {f.name} {pmcid} {path} len={len(text)} cache_entry={path.exists()}")
print(f"DONE failures={bad}")
sys.exit(1 if bad else 0)
