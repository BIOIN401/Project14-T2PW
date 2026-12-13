"""F10: "(+)" (optical rotation, "H(+)") is part of one name, never a composite separator."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2pw.pipeline.process_normalizer import _has_plus_token, _split_composite  # noqa: E402


@pytest.mark.parametrize("name", [
    "cis-(+)-12-oxophytodienoic acid", "(+)-7-isojasmonate", "NADP(+)", "H(+)",
])
def test_optical_rotation_plus_is_not_a_separator(name):
    assert not _has_plus_token(name)


@pytest.mark.parametrize("name", ["A + B", "glucose+fructose", "ATP + (+)-OPDA"])
def test_real_composites_still_split(name):
    assert _has_plus_token(name)


@pytest.mark.parametrize("name, parts", [
    ("ATP + (+)-OPDA", ["ATP", "(+)-OPDA"]), ("NAD+ + H+", ["NAD+", "H+"]), ("A + B", ["A", "B"]), ("glucose+fructose", ["glucose", "fructose"]),
])
def test_split_composite_keeps_charge_and_rotation_signs(name, parts):
    assert _split_composite(name) == parts


@pytest.mark.parametrize("name", ["A+ B", "ATP +H2O", "NAD+ +H+"])
def test_oddly_spaced_composites_still_split(name):
    assert len(_split_composite(name)) == 2


@pytest.mark.parametrize("name", ["A + B +C", "A+ B + C"])
def test_a_second_oddly_spaced_plus_splits_too(name):
    parts = _split_composite(name)
    assert len(parts) == 3 and not any("+" in p for p in parts)


@pytest.mark.parametrize("name", ["A+ B", "ATP +H2O", "NAD+ +H+", "A + B +C", "A+ B + C", "ATP + (+)-OPDA", "NAD+ + H+"])
def test_no_part_is_left_a_plus_token(name):
    assert not any(_has_plus_token(p) for p in _split_composite(name))
