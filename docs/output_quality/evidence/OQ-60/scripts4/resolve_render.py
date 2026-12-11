import re
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8", newline="").read()
nl = "\r\n" if "\r\n" in s else "\n"
s = s.replace("\r\n", "\n")
pat = re.compile(r"<<<<<<< HEAD\n(.*?)=======\n(.*?)>>>>>>> [0-9a-f]+\n", re.S)
hunks = []


def pick(m):
    ours, theirs = m.group(1), m.group(2)
    hunks.append((ours, theirs))
    i = len(hunks)
    if i == 1:  # database name: keep OQ-60's single line, drop OQ-50's elif
        return theirs
    if i == 2:  # merged copy of a step: OQ-60's marks, regulators linked late (OQ-50)
        return theirs.replace("            add_regulators(r, J0, ck)\n", "            late_regs.append((r, J0, ck))  # OQ-50 B\n")
    raise SystemExit("unexpected hunk %d" % i)


s = pat.sub(pick, s)
open(p, "w", encoding="utf-8", newline="").write(s.replace("\n", nl))
print("hunks", len(hunks))
