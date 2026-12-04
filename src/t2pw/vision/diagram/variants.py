"""Restated steps ("variants"): reactions of the data that state the same step with other spellings. Display only: the data
is untouched, the renderer draws one of a group as the representative and stacks the others behind it.

Two step classes (reactions with the same substrates, products, compartment and direction by entity key) are one group only
when ALL of these hold after display-name normalisation (case, punctuation, "0" for "o", whitespace):
  1. same direction;
  2. same compartment family (same name or a SYNONYM_FAMILY synonym such as cytoplasm = cytosol) and same cell type;
  3. identical substrates, identical products and identical enzyme sets, name for name, and every reaction of both classes
     states the same names (a class whose own copies differ is never grouped).
Names compare as ORDERED word sequences (locants keep their place: 3-methyl-2-oxo is not 2-methyl-3-oxo). Stereo descriptors
are never dropped: d, l, r, s and alpha are kept apart from the other words, and two names match only if their descriptors
are the same or one name states none, or states a subsequence of the other's (a name with NO descriptor may match one that
states ONE; D versus L, (R) versus (S), alpha versus beta never match). Parenthesised locant forms such as (2R) and the words
beta, cis, trans, e, z stay ordinary words and must match exactly. A step that lacks or adds a participant or an enzyme is NOT
grouped. Of a group the representative is the member whose molecules are drawn elsewhere most (fewest orphan nodes); a tie goes
to the first in data order."""
import re

STEREO = {"d", "r", "l", "s", "alpha"}


def spell(name, drop=()):
    """Spelling key of a name: (ordered words without descriptors, ordered descriptors)."""
    t = re.sub("α", " alpha ", (name or "").lower())
    t = re.sub("β", " beta ", t)
    ws = ["o" if w == "0" else w for w in re.findall(r"[a-z0-9]+", t) if w not in drop]
    return tuple(w for w in ws if w not in STEREO), tuple(w for w in ws if w in STEREO)


def _subseq(a, b):
    it = iter(b)
    return all(x in it for x in a)


def same_name(a, b):
    """Spelling keys a and b name the same molecule: same words, descriptors equal or one a subsequence of the other."""
    return a[0] == b[0] and (_subseq(a[1], b[1]) or _subseq(b[1], a[1]))


def has_match(k, keys):
    return any(same_name(k, x) for x in keys)


def same_names(A, B):
    """Two lists of spelling keys pair off one to one by same_name."""
    if len(A) != len(B):
        return False
    rest = list(B)
    for a in A:
        i = next((i for i, b in enumerate(rest) if same_name(a, b)), None)
        if i is None:
            return False
        rest.pop(i)
    return True


def comp_family(name):
    from t2pw.vision.diagram.render import SYNONYM_FAMILY
    n = re.sub(r"\s+", " ", (name or "").strip().lower())
    return SYNONYM_FAMILY.get(n, n)


def info(r, name_of, comp_key):
    drop = {"complex", "chloroplastic"}
    return dict(S=[spell(name_of(x)) for x in r["left"]], P=[spell(name_of(x)) for x in r["right"]],
                E=[spell(name_of(x), drop) for x in r.get("enzymes", [])], comp=comp_key(r), dir=r.get("direction") or ">")


def same_step(m, rep):
    return m["comp"] == rep["comp"] and m["dir"] == rep["dir"] and all(same_names(m[k], rep[k]) for k in "SPE")


def _refs(cls):
    return {(x["entity_type"], x["entity_key"]) for r in cls for x in r["left"] + r["right"] + r.get("enzymes", [])}


def group_classes(classes, name_of, comp_key, other_refs=()):
    """classes: lists of reactions (one list per step class, data order). Returns [(rep index, [stacked indexes])].
    other_refs: entity refs drawn by things that are not reactions (transports), which also count as drawn elsewhere."""
    infos = [[info(r, name_of, comp_key) for r in c] for c in classes]
    ok = [all(same_step(m, v[0]) for m in v) for v in infos]
    groups, done = [], set()
    for i in range(len(classes)):
        if i in done or not ok[i]:
            continue
        mem = [j for j in range(i + 1, len(classes)) if j not in done and ok[j] and same_step(infos[j][0], infos[i][0])]
        if mem:
            done.update(mem)
            groups.append([i] + mem)
    refs = [_refs(c) for c in classes]
    out = []
    for g in groups:
        outside = set(other_refs).union(*(refs[j] for j in range(len(classes)) if j not in g))
        rep = max(g, key=lambda j: (len(refs[j] & outside), -j))
        out.append((rep, [j for j in g if j != rep]))
    return out
