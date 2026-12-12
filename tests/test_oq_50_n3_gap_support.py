"""OQ-50 round 5 N3: the gap resolver's default is read from the lineage's support, not by searching its free text for the word "default"."""
from __future__ import annotations

from test_oq_50_n2_gap_default import DEFAULT, SYNTH

from t2pw.vision import drawing_model as D


def test_the_gap_default_is_read_from_support_not_from_the_free_text():
    worded = [dict(DEFAULT[0], uncertainty="no location evidence; the compartment is a fallback, not a reported one")]  # no word "default" in the text
    assert D._gap_made(dict(provenance_lineage=worded)) == "default"
    plain = [dict(SYNTH[0], uncertainty="the default of nothing in particular")]  # the word is there, the support is derived
    assert D._gap_made(dict(provenance_lineage=plain)) == "db"
