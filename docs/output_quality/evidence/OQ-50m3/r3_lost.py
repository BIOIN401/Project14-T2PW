"""Lines one side added (base -> side) that the merge result no longer holds, per source file.
usage: r3_lost.py <repo> <base> <side-a> <side-b> <result> ; prints, per file and side, the added lines missing from <result>, counted as a multiset by stripped text."""
import subprocess
import sys
from collections import Counter

repo, base, a, b, res = sys.argv[1:6]


def git(*args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def text(rev, f):
    return git("show", f"{rev}:{f}").replace("\r", "")


def added(f, rev):
    """lines in rev that are not in base (multiset difference)"""
    return Counter(x.strip() for x in text(rev, f).split("\n") if x.strip()) - Counter(x.strip() for x in text(base, f).split("\n") if x.strip())


files = sorted(set(git("diff", "--name-only", base, a, "--", "src").split()) & set(git("diff", "--name-only", base, b, "--", "src").split()))
only = sorted(set(git("diff", "--name-only", base, b, "--", "src").split()) | set(git("diff", "--name-only", base, a, "--", "src").split()))
for f in only:
    resc = Counter(x.strip() for x in text(res, f).split("\n") if x.strip())
    for name, rev in (("A", a), ("B", b)):
        lost = added(f, rev) - resc
        lost = {k: v for k, v in lost.items() if len(k) > 3}
        print(f"{f} side {name}: added {sum(added(f, rev).values())} lines, missing from result {sum(lost.values())}")
        for k in sorted(lost):
            print("    -", k[:200])
print("both sides touched:", files)
