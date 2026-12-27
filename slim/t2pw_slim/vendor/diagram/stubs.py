"""Slim job 259 (ERRORS.md H9): no side label of a step is left under or over another box. render.place_view calls clear_stubs last,
after the grid snap and the two older nudges, on the chosen drawing only (diagram._draw), so it never changes which style is chosen."""
from __future__ import annotations

PAD = 4  # the gap a moved label keeps, so lines and arrowheads still have room beside it


def _meets(a, b, pad=-1):  # pad -1: a touch of a px is no overlap
    return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad


def _inside(box, x, y):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def legs(stubs):
    """The thin boxes of the short legs the other side labels hang on (route_edges draws them), by stub: a label must not sit on one."""
    out = []
    for s in stubs:
        j = getattr(s, "stub_of", None)
        if j is not None and getattr(s, "slot", None):
            yb = j.y + s.slot_side * (j.h / 2 + 4)
            out.append((s, (s.x - 1, min(yb, s.y), s.x + 1, max(yb, s.y))))
            out.append((s, (min(j.x, s.x), yb - 1, max(j.x, s.x), yb + 1)))
    return out


def crowded(nodes):
    """True when a side label meets another box: only then is a drawing made again with clear_stubs."""
    return any(_meets(s.rect(), n.rect()) for s in nodes if s.side for n in nodes if n is not s)


def clear_stubs(nodes, texts, areas, W, H, cell):
    """Move each side label that meets another box or a text to the nearest free spot, sideways first. ``areas`` are the drawn place
    boxes (x0, y0, x1, y1): a label never crosses one's border, so it stays in its compartment. One with no free spot stays; none is
    dropped. A label moved off its row loses its short leg (slot), and the router draws its line round the boxes."""
    stubs = [n for n in nodes if n.side]
    offsets = sorted(((dx * cell, dy * cell) for dx in range(-40, 41) for dy in range(-30, 31)),
                     key=lambda o: (abs(o[0]) + 1.5 * abs(o[1]), o))
    for s in stubs:
        a = s.rect()
        others = [n.rect() for n in nodes if n is not s]
        if not any(_meets(a, b) for b in others + texts):
            continue
        own = [b for b in areas if _inside(b, s.x, s.y)]
        foreign = [b for b in areas if b not in own]
        blocked = others + texts + [r for z, r in legs(stubs) if z is not s]
        for dx, dy in offsets:
            r = (a[0] + dx, a[1] + dy, a[2] + dx, a[3] + dy)
            if r[0] < PAD or r[1] < PAD or r[2] > W - PAD or r[3] > H - PAD:
                continue
            if any(not (_inside(b, r[0], r[1]) and _inside(b, r[2], r[3])) for b in own) or any(_meets(r, b, 0) for b in foreign):
                continue
            if any(_meets(r, b, PAD) for b in blocked):
                continue
            s.x, s.y = s.x + dx, s.y + dy
            j = getattr(s, "stub_of", None)
            if j is not None and (abs(dy) > 2 * cell or (s.y - j.y) * s.slot_side <= 0):
                s.slot = None
            break
