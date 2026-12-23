"""Settings. The only file that reads the environment.

Order: slim/.env, then the real environment (wins), then defaults. No T2PW_ name is read, so the
old repo's .env can sit beside this one without effect. A setting changes a value, a limit, a path
or a model. It never switches a rule or a stage on or off, except the three optional extras:
SLIM_RAG, SLIM_VERIFY and SLIM_EXTEND.
"""
from __future__ import annotations

import os
import re
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

SLIM_DIR = Path(__file__).resolve().parent.parent  # the slim/ folder
SHARED_DIR = Path.home() / ".t2pw-slim"  # job 138: one folder per user for every tree, shell and cache (lookup/limit.py)

# name -> (default, help). Order is the order `config` prints.
SPEC: dict[str, tuple[str, str]] = {
    "OPENROUTER_API_KEY": ("", "LLM key (required for runs)"),
    "SLIM_MODEL": ("google/gemma-4-31b-it", "model for extraction and the relevance check"),
    "SLIM_TEMPERATURE": ("0", "sampling temperature"),
    "SLIM_CHUNK_WORDS": ("12000", "paper size above which the text is split"),
    "SLIM_SEARCH_PAPERS": ("3", "papers a name-only run keeps"),
    "SLIM_HTTP_INTERVAL": ("0.34", "seconds between two requests to one host (per process)"),
    "NCBI_EMAIL": ("", "sent to NCBI"),
    "NCBI_API_KEY": ("", "NCBI key, raises the rate from 3 to 10 per second"),
    "SLIM_CACHE_DIR": (str(SLIM_DIR / ".cache"), "HTTP and LLM reply cache"),
    "SLIM_OUT_DIR": (str(SLIM_DIR / "runs"), "where run folders go"),
    "SLIM_RAG": ("off", "on = pick chunks of long papers by embedding (needs LM Studio)"),
    "RAG_EMBEDDING_BASE_URL": ("http://127.0.0.1:1234/v1", "embedding server, only when SLIM_RAG=on"),
    "RAG_EMBEDDING_MODEL": ("text-embedding-nomic-embed-text-v1.5", "embedding model, only when SLIM_RAG=on"),
    "SLIM_VERIFY": ("off", "on = optional LLM step verifier as an extra check"),
    "SLIM_EXTEND": ("off", "on = ask Reactome for possible extra steps (drawn dashed)"),
    "SLIM_AGENT_CALLS": ("40", "most tool calls of the search loop per pathway; 0 = the loop makes none"),
    # PathBank MySQL login (lookup/pathbank_db.py). Empty host = PathBank db lookups write verdict unknown.
    "CORE_API_KEY": ("", "CORE (core.ac.uk) key: one more full-text source; without it CORE is skipped"),
    "UNPAYWALL_EMAIL": ("", "email Unpaywall asks for in each request; without it Unpaywall is skipped (one note per paper)"),
    "PATHBANK_DB_HOST": ("", "optional PathBank MySQL host"),
    "PATHBANK_DB_PORT": ("3306", "optional PathBank MySQL port"),
    "PATHBANK_DB_USER": ("", "optional PathBank MySQL user"),
    "PATHBANK_DB_PASSWORD": ("", "optional PathBank MySQL password"),
    "PATHBANK_DB_SCHEMA": ("pathbank", "optional PathBank MySQL schema"),
}
SECRETS = {"OPENROUTER_API_KEY", "NCBI_API_KEY", "CORE_API_KEY", "PATHBANK_DB_PASSWORD"}
# never printed or written: the secrets, plus who he is and where his database is
PRIVATE = SECRETS | {"NCBI_EMAIL", "UNPAYWALL_EMAIL", "PATHBANK_DB_HOST", "PATHBANK_DB_PORT", "PATHBANK_DB_USER", "PATHBANK_DB_SCHEMA"}
# (the console shows none of them; the run files hide the keys, password and email, and the host and user as words)
# the only settings written into a run's files (an allow-list, so a new setting stays out until it is added here)
PUBLIC = ("model", "temperature", "chunk_words", "search_papers", "rag", "rag_embedding_model", "verify", "extend", "agent_calls")


def read_dotenv(path: Path) -> dict[str, str]:
    """Minimal KEY=VALUE reader: skips blanks and # comments, strips matching quotes."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:]
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].rstrip()
        out[k] = v
    return out


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str
    model: str
    temperature: float
    chunk_words: int
    search_papers: int
    http_interval: float
    ncbi_email: str
    ncbi_api_key: str
    core_api_key: str
    unpaywall_email: str
    cache_dir: Path
    out_dir: Path
    rag: bool
    rag_embedding_base_url: str
    rag_embedding_model: str
    verify: bool
    extend: bool
    agent_calls: int
    pathbank_db_host: str
    pathbank_db_port: int
    pathbank_db_user: str
    pathbank_db_password: str
    pathbank_db_schema: str
    sources: dict  # setting name -> "default" | ".env" | "env"

    def public(self) -> dict:
        """Settings safe to write into pathway.json: the PUBLIC allow-list, and only whether the rest are set."""
        out = {k: str(getattr(self, k)) for k in PUBLIC}
        out["ncbi_email_set"] = str(bool(self.ncbi_email))
        out["ncbi_api_key_set"] = str(bool(self.ncbi_api_key))
        out["core_api_key_set"] = str(bool(self.core_api_key))
        out["unpaywall_email_set"] = str(bool(self.unpaywall_email))
        out["pathbank_db_set"] = str(bool(self.pathbank_db_host and self.pathbank_db_user))
        return out

    def private_values(self) -> list[str]:
        """Keys, password and email: never in a run file, longest first. Replaced wherever they appear."""
        out = set()
        for v in (self.openrouter_api_key, self.ncbi_api_key, self.core_api_key, self.pathbank_db_password, self.ncbi_email, self.unpaywall_email):
            v = (v or "").strip()
            if len(v) >= 4:  # shorter values would also hide ordinary words
                out |= {v, urllib.parse.quote(v, safe=""), urllib.parse.quote_plus(v)}
        return sorted(out, key=len, reverse=True)

    def scrub(self, text: str) -> str:
        """Hide keys, password and email wherever they appear. The database host and user are hidden only when a
        login is set, the host as a whole word (not localhost) and the user only in login forms such as 'root'@,
        user=root or "root", because a user such as "root" is also a plant tissue."""
        for v in self.private_values():
            text = text.replace(v, "(hidden)")
        host, user = self.pathbank_db_host.strip(), self.pathbank_db_user.strip()
        if not (host and user):
            return text
        if len(host) >= 3 and host not in {"localhost", "127.0.0.1", "::1"}:
            text = re.sub(rf"(?<![\w.-]){re.escape(host)}(?![\w-])", "(hidden)", text)
        u = re.escape(user)
        text = re.sub(rf"(['\"`]){u}(['\"`])", r"\1(hidden)\2", text)
        text = re.sub(rf"(?<![\w.-]){u}(?=@)", "(hidden)", text)
        return re.sub(rf"(?i)(\buser(?:name)?\s*[=:]\s*){u}(?![\w-])", r"\1(hidden)", text)


def _interval(v: str) -> float:
    try:
        x = float(v)
    except ValueError:
        x = -1.0
    if not 0 <= x < float("inf"):  # a negative, inf or nan value
        raise ValueError(f"SLIM_HTTP_INTERVAL must be a number of seconds, 0 or more (got {v!r})")
    return x


def _on(v: str) -> bool:
    return v.strip().lower() in {"on", "1", "true", "yes"}


def load(env_file: Path | None = None, environ: dict | None = None) -> Settings:
    dot = read_dotenv(env_file or SLIM_DIR / ".env")
    env = os.environ if environ is None else environ
    vals: dict[str, str] = {}
    src: dict[str, str] = {}
    for name, (default, _help) in SPEC.items():
        if env.get(name, "") != "":
            vals[name], src[name] = env[name], "env"
        elif dot.get(name, "") != "":
            vals[name], src[name] = dot[name], ".env"
        else:
            vals[name], src[name] = default, "default"
    return Settings(
        openrouter_api_key=vals["OPENROUTER_API_KEY"],
        model=vals["SLIM_MODEL"],
        temperature=float(vals["SLIM_TEMPERATURE"]),
        chunk_words=int(vals["SLIM_CHUNK_WORDS"]),
        search_papers=int(vals["SLIM_SEARCH_PAPERS"]),
        http_interval=_interval(vals["SLIM_HTTP_INTERVAL"]),
        ncbi_email=vals["NCBI_EMAIL"],
        ncbi_api_key=vals["NCBI_API_KEY"],
        core_api_key=vals["CORE_API_KEY"],
        unpaywall_email=vals["UNPAYWALL_EMAIL"],
        cache_dir=Path(vals["SLIM_CACHE_DIR"]),
        out_dir=Path(vals["SLIM_OUT_DIR"]),
        rag=_on(vals["SLIM_RAG"]),
        rag_embedding_base_url=vals["RAG_EMBEDDING_BASE_URL"],
        rag_embedding_model=vals["RAG_EMBEDDING_MODEL"],
        verify=_on(vals["SLIM_VERIFY"]),
        extend=_on(vals["SLIM_EXTEND"]),
        agent_calls=max(0, int(vals["SLIM_AGENT_CALLS"])),
        pathbank_db_host=vals["PATHBANK_DB_HOST"],
        pathbank_db_port=int(vals["PATHBANK_DB_PORT"] or 3306),
        pathbank_db_user=vals["PATHBANK_DB_USER"],
        pathbank_db_password=vals["PATHBANK_DB_PASSWORD"],
        pathbank_db_schema=vals["PATHBANK_DB_SCHEMA"],
        sources=src,
    )


def mask(name: str, value: str) -> str:
    if not value:
        return "(empty)"
    return "(set)" if name in PRIVATE else value


def describe(s: Settings) -> list[str]:
    raw = {"OPENROUTER_API_KEY": s.openrouter_api_key, "SLIM_MODEL": s.model,
           "SLIM_TEMPERATURE": str(s.temperature), "SLIM_CHUNK_WORDS": str(s.chunk_words),
           "SLIM_SEARCH_PAPERS": str(s.search_papers), "SLIM_HTTP_INTERVAL": str(s.http_interval), "NCBI_EMAIL": s.ncbi_email,
           "NCBI_API_KEY": s.ncbi_api_key, "CORE_API_KEY": s.core_api_key, "UNPAYWALL_EMAIL": s.unpaywall_email, "SLIM_CACHE_DIR": str(s.cache_dir), "SLIM_OUT_DIR": str(s.out_dir),
           "SLIM_RAG": "on" if s.rag else "off", "RAG_EMBEDDING_BASE_URL": s.rag_embedding_base_url,
           "RAG_EMBEDDING_MODEL": s.rag_embedding_model, "SLIM_VERIFY": "on" if s.verify else "off",
           "SLIM_EXTEND": "on" if s.extend else "off", "SLIM_AGENT_CALLS": str(s.agent_calls), "PATHBANK_DB_HOST": s.pathbank_db_host,
           "PATHBANK_DB_PORT": str(s.pathbank_db_port), "PATHBANK_DB_USER": s.pathbank_db_user,
           "PATHBANK_DB_PASSWORD": s.pathbank_db_password, "PATHBANK_DB_SCHEMA": s.pathbank_db_schema}
    w = max(map(len, SPEC))
    return [f"{k.ljust(w)}  {mask(k, raw[k]):<40}  [{s.sources.get(k, 'default')}]  {SPEC[k][1]}" for k in SPEC]
