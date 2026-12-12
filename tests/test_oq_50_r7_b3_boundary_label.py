"""OQ-50 round 7 B3: the "cell boundary" label of an interface band is never under a node (sour-taste: the OTOP1 box covered half of it)."""
from __future__ import annotations

from types import SimpleNamespace as NS

from t2pw.vision.diagram import render as R


class _Box(NS):
    def rect(self, pad=0):
        return (self.x - self.w / 2 - pad, self.y - self.h / 2 - pad, self.x + self.w / 2 + pad, self.y + self.h / 2 + pad)


BAND = NS(x=30, y=530, w=600, h=40, label="cell boundary")  # the label sits at y 545, x from 52


def _free(x, node):
    w, y = R.tw(BAND.label, True) + 4, BAND.y + BAND.h / 2 - 5
    a = node.rect()
    return not (a[0] < x + w and x < a[2] and a[1] < y + 3 and y - 10 < a[3])


def test_a_pill_over_the_label_moves_it_to_the_right_of_the_pill():
    pill = _Box(x=95, y=525, w=57, h=28)
    assert not _free(BAND.x + 22, pill)  # the scene is a real overlap
    x = R.iface_label_x(BAND, [pill])
    assert x > BAND.x + 22 and _free(x, pill)


def test_a_label_with_nothing_over_it_stays():
    assert R.iface_label_x(BAND, [_Box(x=400, y=525, w=57, h=28)]) == BAND.x + 22
