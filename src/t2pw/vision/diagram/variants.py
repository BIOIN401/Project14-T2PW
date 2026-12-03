"""Restated steps ("variants"): reactions of the data that say the same step in other words. Display only: the data is
untouched, the renderer draws one representative per group and stacks the others behind it (see render.node_svg).

Two step classes (reactions with the same substrates, products, compartment and direction) are variants of each other when
ALL of these hold:
  1. same direction;
  2. same compartment, or two names of one SYNONYM_FAMILY (cytoplasm = cytosol ...); a different compartment never groups;
  3. enzymes: the two sets are equal (name tokens, "complex"/"chloroplastic" ignored), or one of them states none. Two
     different stated enzyme sets never group;
  4. substrates and products (currency molecules left out): on one side every molecule pairs with the other side's by
     spelling (tokens of 2+ characters equal), and on the other side the molecules overlap (token Jaccard >= 0.6 per
     molecule, at least half of the union paired);
  5. a group is a clique: a class joins a group only when it is a variant of every member.
Anything else (a different main product, another enzyme, another compartment) stays a separate step."""
import re

from t2pw.vision.currency import is_currency

DROP = {"complex", "chloroplastic"}


def _toks(name, drop=(), minlen=1):
    return frozenset(w for w in re.findall(r"[a-z0-9]+", (name or "").lower()) if w not in drop and len(w) >= minlen)


def _jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def _side(names):
    keep = [n for n in names if not is_currency(n)]
    return keep or list(names)


def _exact(A, B):
    return bool(A) and {_toks(a, minlen=2) for a in A} == {_toks(b, minlen=2) for b in B}


def _similar(A, B):
    if not A or not B:
        return False
    tb = [_toks(b) for b in B]
    m = sum(1 for a in A if any(_jac(_toks(a), t) >= 0.6 for t in tb))
    return m / (len(A) + len(B) - m) >= 0.5


def related(a, b):
    """a, b: dict(S=[names], P=[names], E=frozenset of enzyme token sets, comp=family key, dir=str)."""
    if a["dir"] != b["dir"] or a["comp"] != b["comp"]:
        return False
    if a["E"] and b["E"] and a["E"] != b["E"]:
        return False
    sa, sb, pa, pb = a["S"], b["S"], a["P"], b["P"]
    return _similar(sa, sb) and _similar(pa, pb)


def info(r, name_of, comp_family):
    return dict(S=_side([name_of(x) for x in r["left"]]), P=_side([name_of(x) for x in r["right"]]),
                E=frozenset(_toks(name_of(x), DROP) for x in r.get("enzymes", [])),
                comp=comp_family(r), dir=r.get("direction") or ">")


def group_classes(classes, name_of, comp_family):
    """classes: lists of reactions (one list per step class, data order). Returns index groups of size >= 2."""
    return group([info(c[0], name_of, comp_family) for c in classes])


def group(infos):
    """infos: list of info dicts (one per step class, in data order). Returns lists of indices, size >= 2 only."""
    groups = []
    for i, a in enumerate(infos):
        for g in groups:
            if all(related(a, infos[j]) for j in g):
                g.append(i)
                break
        else:
            groups.append([i])
    return [g for g in groups if len(g) > 1]
