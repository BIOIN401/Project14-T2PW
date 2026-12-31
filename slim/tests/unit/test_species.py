"""Job 404 part A: a run with no species is refused. Pure check on literal input."""
from t2pw_slim.run import MISSING_SPECIES, species_error


def test_blank_species_is_missing():
    for blank in ("", "   ", "\t\n", None):
        assert species_error(blank) == MISSING_SPECIES
    assert "species is missing" in MISSING_SPECIES


def test_given_species_passes():
    assert species_error("Homo sapiens") == ""
    assert species_error(" ath ") == ""


def test_run_without_species_fails_before_any_request(tmp_path):
    from sample import FakeFetcher, FakeLLM, settings

    from t2pw_slim.run import Request, run
    f = FakeFetcher()
    res = run(Request(pathway_name="Shikimate", organism="  "), settings(tmp_path), out_dir=tmp_path / "o",
              fetcher=f, llm=FakeLLM({}))
    assert res.status == "failed" and res.message == MISSING_SPECIES
    assert not getattr(f, "calls", [])
