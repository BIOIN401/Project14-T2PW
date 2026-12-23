"""Disk-cached KEGG/UniProt fetcher, at most 3 requests a second; only those two hosts."""
import hashlib, os, sys
from pathlib import Path
S = Path("/tmp/claude-0/s/582243059558/scratchpad")
sys.path.insert(0, str(S / "wt/slim"))
from t2pw_slim.lookup.http import UrllibFetcher
C = S / "cache"
class F(UrllibFetcher):
    live = 0
    def get_text(self, url, params=None):
        assert url.startswith(("https://rest.kegg.jp/", "https://rest.uniprot.org/")), url
        k = C / hashlib.sha1((url + repr(params)).encode()).hexdigest()
        if k.exists():
            t = k.read_text(encoding="utf-8")
            return None if t == "\0none" else t
        F.live += 1
        t = super().get_text(url, params)
        k.write_text("\0none" if t is None else t, encoding="utf-8")
        return t
