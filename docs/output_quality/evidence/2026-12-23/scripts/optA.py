import sys
from upo import *
from rows import rows
for n, (name, org) in rows().items():
    p = pick(name, CODE[org]); print("##", n, name, "|", org, "| subjects", subjects(name), way(name), "| reactions", len(p))
    for l in sorted({re.sub(r": step.*", "", l) for x in p.values() for l in x["labels"]}): print("     -", l)
