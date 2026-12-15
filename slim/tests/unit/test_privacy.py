"""Fix 11: no key, password, email or database login in a run's files or on the console."""
import json

from sample import FakeLLM

from t2pw_slim import config
from t2pw_slim.lookup.cache import Cache
from t2pw_slim.lookup.http import FetchError, UrllibFetcher
from t2pw_slim.run import Request, run

ENV = {"OPENROUTER_API_KEY": "sk-or-v1-abcdef0123456789", "NCBI_EMAIL": "someone.private@uni.example",
       "NCBI_API_KEY": "ncbikey0123456789", "PATHBANK_DB_HOST": "db.private-host.example",
       "PATHBANK_DB_PORT": "4417", "PATHBANK_DB_USER": "slimreader", "PATHBANK_DB_PASSWORD": "pa55-w0rd-xyz",
       "PATHBANK_DB_SCHEMA": "pathbank_live"}
PRIVATE = [v for k, v in ENV.items() if k != "PATHBANK_DB_PORT"]


def load(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("\n".join(f"{k}={v}" for k, v in ENV.items()))
    return config.load(env_file=env_file, environ={"SLIM_CACHE_DIR": str(tmp_path / "cache"),
                                                    "SLIM_OUT_DIR": str(tmp_path / "runs")})


def test_public_settings_and_config_print_hold_no_private_value(tmp_path):
    s = load(tmp_path)
    assert s.pathbank_db_password == "pa55-w0rd-xyz"  # read, just never shown
    text = json.dumps(s.public()) + "\n".join(config.describe(s))
    for v in PRIVATE + ["4417"]:
        assert v not in text, v
    assert str(tmp_path) not in json.dumps(s.public())  # local folders stay off the run files (the console may show them)
    assert s.public()["pathbank_db_set"] == "True" and s.public()["model"] == s.model
    assert config.mask("NCBI_EMAIL", "a@b.c") == "(set)" and config.mask("NCBI_EMAIL", "") == "(empty)"
    assert config.mask("SLIM_MODEL", "gemma") == "gemma"


class LeakyFetcher:
    """Every lookup fails with a message that carries the NCBI email and key, as a library error could."""
    def get_json(self, url, params=None):
        raise FetchError(f"HTTP 500 for {url}?email={ENV['NCBI_EMAIL']}&api_key={ENV['NCBI_API_KEY']}"
                         f" (mysql {ENV['PATHBANK_DB_USER']}@{ENV['PATHBANK_DB_HOST']})")
    get_text = get_json


TEXT = "Shikimate kinase phosphorylates shikimate to shikimate 3-phosphate in the chloroplast."
EXTRACT = {"steps": [{"kind": "reaction", "inputs": [{"name": "shikimate"}], "outputs": [{"name": "shikimate 3-phosphate"}],
                      "enzymes": [{"name": "shikimate kinase"}], "place": "chloroplast", "quote": TEXT}]}


def test_no_private_value_in_any_run_file_or_the_console(tmp_path, capsys):
    s = load(tmp_path)
    res = run(Request(texts=[TEXT], pathway_name="shikimate pathway", organism="Arabidopsis thaliana"), s,
              out_dir=tmp_path / "out", fetcher=LeakyFetcher(), llm=FakeLLM({"extract": EXTRACT}))
    files = [p for p in res.run_dir.rglob("*") if p.is_file()]
    assert any(p.name == "pathway.json" for p in files)
    blob = "\n".join(p.read_text(errors="replace") for p in files) + res.message + capsys.readouterr().out
    assert "(hidden)" in blob  # the leaky errors were kept, with the values taken out
    for v in PRIVATE:
        assert v not in blob, v
        assert v.replace("@", "%40") not in blob, v


def test_fetch_errors_and_cache_files_hide_email_and_key(tmp_path):
    f = UrllibFetcher(opener=lambda url, headers, timeout: (400, {}, b""), retries=0)
    try:
        f.get_json("https://eutils.example/esearch.fcgi", {"term": "x", "email": ENV["NCBI_EMAIL"],
                                                            "api_key": ENV["NCBI_API_KEY"]})
        raise AssertionError("no error")
    except FetchError as e:
        assert ENV["NCBI_EMAIL"].split("@")[0] not in str(e) and ENV["NCBI_API_KEY"] not in str(e)
        assert "term=x" in str(e)
    c = Cache(str(tmp_path / "c"))
    c.put("k1", "https://x", {"email": ENV["NCBI_EMAIL"], "api_key": ENV["NCBI_API_KEY"], "db": "pubmed"}, None, "2026-12-15")
    stored = "".join(p.read_text() for p in (tmp_path / "c").rglob("*.json"))
    assert ENV["NCBI_EMAIL"] not in stored and ENV["NCBI_API_KEY"] not in stored and "pubmed" in stored


def test_name_search_file_is_clean_too(tmp_path):
    s = load(tmp_path)
    res = run(Request(pathway_name="shikimate pathway", organism="Arabidopsis thaliana"), s,
              out_dir=tmp_path / "out", fetcher=LeakyFetcher(), llm=FakeLLM({}))
    files = [p for p in res.run_dir.rglob("*") if p.is_file()]
    assert any(p.name == "search.json" for p in files)
    blob = "\n".join(p.read_text(errors="replace") for p in files) + res.message
    for v in PRIVATE:
        assert v not in blob, v


def test_scrub_leaves_ordinary_words_alone(tmp_path):
    env = dict(ENV, PATHBANK_DB_USER="root", PATHBANK_DB_HOST="db7", PATHBANK_DB_SCHEMA="pathbank")
    (tmp_path / ".env").write_text("\n".join(f"{k}={v}" for k, v in env.items()))
    s = config.load(env_file=tmp_path / ".env", environ={})
    text = ("Place: root. pathbank_db, http://db7x.example/x, rootstock; Access denied for user 'root'@'db7' "
            "(user=root, root@db7)")
    assert s.scrub(text) == ("Place: root. pathbank_db, http://db7x.example/x, rootstock; Access denied for user "
                             "'(hidden)'@'(hidden)' (user=(hidden), (hidden)@(hidden))")
    no_login = config.load(env_file=tmp_path / "none.env", environ={"PATHBANK_DB_SCHEMA": "pathbank"})
    assert no_login.scrub("lookup/pathbank_db.py root") == "lookup/pathbank_db.py root"
