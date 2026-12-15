"""Settings. The only file that reads the environment.

Order: slim/.env, then the real environment (wins), then defaults. No T2PW_ name is read, so the
old repo's .env can sit beside this one without effect. A setting changes a value, a limit, a path
or a model. It never switches a rule or a stage on or off, except the three optional extras:
SLIM_RAG, SLIM_VERIFY and SLIM_EXTEND.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

SLIM_DIR = Path(__file__).resolve().parent.parent  # the slim/ folder

# name -> (default, help). Order is the order `config` prints.
SPEC: dict[str, tuple[str, str]] = {
    "OPENROUTER_API_KEY": ("", "LLM key (required for runs)"),
    "SLIM_MODEL": ("google/gemma-4-31b-it", "model for extraction and the relevance check"),
    "SLIM_TEMPERATURE": ("0", "sampling temperature"),
    "SLIM_CHUNK_WORDS": ("12000", "paper size above which the text is split"),
    "SLIM_SEARCH_PAPERS": ("3", "papers a name-only run keeps"),
    "NCBI_EMAIL": ("", "sent to NCBI"),
    "NCBI_API_KEY": ("", "NCBI key, raises the rate from 3 to 10 per second"),
    "SLIM_CACHE_DIR": (str(SLIM_DIR / ".cache"), "HTTP and LLM reply cache"),
    "SLIM_OUT_DIR": (str(SLIM_DIR / "runs"), "where run folders go"),
    "SLIM_RAG": ("off", "on = pick chunks of long papers by embedding (needs LM Studio)"),
    "RAG_EMBEDDING_BASE_URL": ("http://127.0.0.1:1234/v1", "embedding server, only when SLIM_RAG=on"),
    "RAG_EMBEDDING_MODEL": ("text-embedding-nomic-embed-text-v1.5", "embedding model, only when SLIM_RAG=on"),
    "SLIM_VERIFY": ("off", "on = optional LLM step verifier as an extra check"),
    "SLIM_EXTEND": ("off", "on = ask Reactome, WikiPathways, PathBank for possible extra steps"),
    # PathBank MySQL login (lookup/pathbank_db.py). Empty host = PathBank db lookups write verdict unknown.
    "PATHBANK_DB_HOST": ("", "optional PathBank MySQL host"),
    "PATHBANK_DB_PORT": ("3306", "optional PathBank MySQL port"),
    "PATHBANK_DB_USER": ("", "optional PathBank MySQL user"),
    "PATHBANK_DB_PASSWORD": ("", "optional PathBank MySQL password"),
    "PATHBANK_DB_SCHEMA": ("pathbank", "optional PathBank MySQL schema"),
}
SECRETS = {"OPENROUTER_API_KEY", "NCBI_API_KEY", "PATHBANK_DB_PASSWORD"}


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
    ncbi_email: str
    ncbi_api_key: str
    cache_dir: Path
    out_dir: Path
    rag: bool
    rag_embedding_base_url: str
    rag_embedding_model: str
    verify: bool
    extend: bool
    pathbank_db_host: str
    pathbank_db_port: int
    pathbank_db_user: str
    pathbank_db_password: str
    pathbank_db_schema: str
    sources: dict  # setting name -> "default" | ".env" | "env"

    def public(self) -> dict:
        """Settings safe to write into pathway.json (no secrets)."""
        return {f.name: str(getattr(self, f.name)) for f in fields(self)
                if f.name not in {"openrouter_api_key", "ncbi_api_key", "pathbank_db_password", "sources"}}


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
        ncbi_email=vals["NCBI_EMAIL"],
        ncbi_api_key=vals["NCBI_API_KEY"],
        cache_dir=Path(vals["SLIM_CACHE_DIR"]),
        out_dir=Path(vals["SLIM_OUT_DIR"]),
        rag=_on(vals["SLIM_RAG"]),
        rag_embedding_base_url=vals["RAG_EMBEDDING_BASE_URL"],
        rag_embedding_model=vals["RAG_EMBEDDING_MODEL"],
        verify=_on(vals["SLIM_VERIFY"]),
        extend=_on(vals["SLIM_EXTEND"]),
        pathbank_db_host=vals["PATHBANK_DB_HOST"],
        pathbank_db_port=int(vals["PATHBANK_DB_PORT"] or 3306),
        pathbank_db_user=vals["PATHBANK_DB_USER"],
        pathbank_db_password=vals["PATHBANK_DB_PASSWORD"],
        pathbank_db_schema=vals["PATHBANK_DB_SCHEMA"],
        sources=src,
    )


def mask(name: str, value: str) -> str:
    if name not in SECRETS or not value:
        return value or "(empty)"
    prefix = "sk-or-" if value.startswith("sk-or-") else ""
    return f"{prefix}...{value[-4:]}" if len(value) > 8 else "(set)"


def describe(s: Settings) -> list[str]:
    raw = {"OPENROUTER_API_KEY": s.openrouter_api_key, "SLIM_MODEL": s.model,
           "SLIM_TEMPERATURE": str(s.temperature), "SLIM_CHUNK_WORDS": str(s.chunk_words),
           "SLIM_SEARCH_PAPERS": str(s.search_papers), "NCBI_EMAIL": s.ncbi_email,
           "NCBI_API_KEY": s.ncbi_api_key, "SLIM_CACHE_DIR": str(s.cache_dir), "SLIM_OUT_DIR": str(s.out_dir),
           "SLIM_RAG": "on" if s.rag else "off", "RAG_EMBEDDING_BASE_URL": s.rag_embedding_base_url,
           "RAG_EMBEDDING_MODEL": s.rag_embedding_model, "SLIM_VERIFY": "on" if s.verify else "off",
           "SLIM_EXTEND": "on" if s.extend else "off", "PATHBANK_DB_HOST": s.pathbank_db_host,
           "PATHBANK_DB_PORT": str(s.pathbank_db_port), "PATHBANK_DB_USER": s.pathbank_db_user,
           "PATHBANK_DB_PASSWORD": s.pathbank_db_password, "PATHBANK_DB_SCHEMA": s.pathbank_db_schema}
    w = max(map(len, SPEC))
    return [f"{k.ljust(w)}  {mask(k, raw[k]):<40}  [{s.sources.get(k, 'default')}]  {SPEC[k][1]}" for k in SPEC]
