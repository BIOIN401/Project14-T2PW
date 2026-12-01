"""VIS-16 A/B, byte level: every replayed output file, base vs head, matched by its path RELATIVE to the arm's root
(review round 1, N2: the first version built the head path with a '/'-string replace that never matched Windows glob
paths, so the showcase half compared each file with itself). Corpus: replay/c16base vs replay/<HEAD>; showcases:
show/base vs show/<HEAD>. A differing replay.json is also diffed line by line. usage: bytecmp.py HEADLABEL OUT.txt"""
import difflib, hashlib, sys
from pathlib import Path

W = Path("C:/t/vis16-work")
hl, out = sys.argv[1], sys.argv[2]
arms = [("corpus", W / "replay" / "c16base", W / "replay" / ("c16" + hl), ("pwml", "ir")),
        ("show", W / "show" / "base", W / "show" / hl, (".",))]
h = lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "MISSING"
lines, tot = [], {}
for name, base, head, subs in arms:
    files = sorted(f.relative_to(base) for s in subs for f in (base / s).rglob("*") if f.is_file())
    heads = sorted(f.relative_to(head) for s in subs for f in (head / s).rglob("*") if f.is_file())
    assert base != head and files, (base, head)
    diff = [r for r in files if h(base / r) != h(head / r)]
    only_head = sorted(set(heads) - set(files))
    tot[name] = (len(files), len(files) - len(diff), len(diff), len(only_head))
    lines.append(f"{name}: {base} vs {head}: {len(files)} files, {len(files) - len(diff)} identical, {len(diff)} differ, {len(only_head)} only in head")
    for r in diff:
        lines.append(f"  DIFF {r.as_posix()}")
        if r.name == "replay.json":
            a = (base / r).read_text(encoding="utf-8").splitlines(); b = (head / r).read_text(encoding="utf-8").splitlines()
            lines += ["    " + d for d in difflib.unified_diff(a, b, lineterm="", n=0) if not d.startswith(("---", "+++", "@@"))]
    lines += [f"  ONLY_HEAD {r.as_posix()}" for r in only_head]
Path(out).write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:60]))
