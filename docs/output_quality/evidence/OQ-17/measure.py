"""OQ-17: run map_ids._paper_full_name over every paper text under C:/t/vis-runs (every lexicon pair) and over every
compound row name of the four study runs. argv: <tree> <out.tsv>. Offline."""
import json
import os
import sys
from pathlib import Path

tree, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, tree + "/src")
from t2pw.mapping import map_ids  # noqa: E402
from t2pw.pipeline.paper_lexicon import PaperLexicon, spelling_key  # noqa: E402

print("map_ids:", map_ids.__file__)
rows = []
texts = {}
for r, dirs, files in os.walk("C:/t/vis-runs"):
    dirs[:] = [d for d in dirs if d not in ("scratch", "cache", "logs", "__pycache__")]
    if "01_source_text.txt" in files:
        texts.setdefault(Path(r).name, Path(r) / "01_source_text.txt")
print("papers:", len(texts))
for paper, path in sorted(texts.items()):
    lex = PaperLexicon(path.read_text(encoding="utf-8", errors="replace"))
    for key, pair in sorted(lex.pairs.items(), key=lambda kv: str(kv[0])):
        abbr = str(pair[0])
        full = map_ids._paper_full_name(abbr, lex)
        keyed = spelling_key(abbr)
        rows.append(("LF", paper, abbr, abbr, full, str(len(full.split())), str(sum(c.isalnum() for c in abbr)),
                     str(sum(c.isascii() and c.isalnum() for c in abbr)), str(sum(c.isalnum() for c in keyed))))

base = "C:/t/vis-runs/new1203-out/legs/"
study = {
    "biotin": "biotin/2026-12-04_1652/papers/PMC12642757/strict",
    "irinotecan": "irinotecan/2026-12-04_1856/papers/PMC13246723/strict",
    "urea_cycle": "urea_cycle-r2/2026-12-04_1953/papers/PMC13252948/strict",
    "artemisinin": "artemisinin-r2/2026-12-04_2040/papers/PMC12022088/strict",
}
for slug, rel in study.items():
    root = Path(base + rel)
    lex = PaperLexicon((root.parent / "01_source_text.txt").read_text(encoding="utf-8", errors="replace"))
    d = json.loads((root / "merged_payload.json").read_text(encoding="utf-8"))
    comps = d.get("entities", d).get("compounds", [])
    for c in comps:
        name = str(c.get("name") or "")
        full = map_ids._paper_full_name(name, lex)
        rows.append(("STUDY", slug, name, name, full, str(len(full.split())), str(sum(ch.isalnum() for ch in name)), "", ""))
    print("study", slug, "compound rows:", len(comps), "pairs in paper:", len(lex.pairs))
Path(out).write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
print("rows:", len(rows))
