"""Restated steps ("variants"): reactions of the data that state the same step with other spellings. Display only: the data
is untouched, the renderer draws the first of a group as the representative and stacks the others behind it.

Two step classes (reactions with the same substrates, products, compartment and direction by entity key) are one group only
when ALL of these hold after display-name normalisation (case, punctuation, "0" for "o", whitespace, stereo letters d/r/l/s
and "alpha"; "beta" is kept):
  1. same direction;
  2. same compartment family (same name or a SYNONYM_FAMILY synonym such as cytoplasm = cytosol) and same cell type;
  3. identical substrates, identical products and identical enzyme sets, name for name.
A step that lacks or adds a participant or an enzyme is NOT grouped, and distinct molecules are never merged (similar is not
the same). Every molecule of the data therefore stays drawn on the representative."""
import re

STEREO = {"d", "r", "l", "s", "alpha"}


def spell(name, drop=()):
    """Spelling key of a molecule or enzyme name."""
    t = re.sub("α", " alpha ", (name or "").lower())
    t = re.sub("β", " beta ", t)
    return frozenset("o" if w == "0" else w for w in re.findall(r"[a-z0-9]+", t) if w not in STEREO and w not in drop)


def comp_family(name):
    from t2pw.vision.diagram.render import SYNONYM_FAMILY
    n = re.sub(r"\s+", " ", (name or "").strip().lower())
    return SYNONYM_FAMILY.get(n, n)


def info(r, name_of, comp_key):
    drop = {"complex", "chloroplastic"}
    return dict(S=frozenset(spell(name_of(x)) for x in r["left"]), P=frozenset(spell(name_of(x)) for x in r["right"]),
                E=frozenset(spell(name_of(x), drop) for x in r.get("enzymes", [])),
                comp=comp_key(r), dir=r.get("direction") or ">")


def same_step(m, rep):
    return all(m[k] == rep[k] for k in ("S", "P", "E", "comp", "dir"))


def group(infos):
    """Returns [(representative index, [stacked indexes])]; the representative is the first in data order."""
    out, done = [], set()
    for i in range(len(infos)):
        if i not in done:
            mem = [j for j in range(i + 1, len(infos)) if j not in done and same_step(infos[j], infos[i])]
            if mem:
                done.update(mem)
                out.append((i, mem))
    return out


def group_classes(classes, name_of, comp_key):
    """classes: lists of reactions (one list per step class, data order). Returns [(rep index, [stacked indexes])]."""
    return group([info(c[0], name_of, comp_key) for c in classes])
