"""Fill the local PathBank mirror with PWML exported from the PathBank database (task W10b).

pathbank.org and its S3 bucket refuse anonymous requests, but the PathBank database holds every
pathway, and PathWhiz's own exporter (``SuperPathwayVisualization#to_pwml``, the code behind
PathBank's PWML downloads) turns a record into PWML. This runs that exporter in the PathWhiz
Docker image against the PathBank database (read-only session, nothing saved) and writes

    <out>/pwml_markups/<PW>.pwml        the layout ``T2PW_PATHBANK_FILES`` expects

The T2PW page then renders each file once with ``t2pw.render.pathbank.render_pwml`` and offers the
PWML download. About 0.8 MB per pathway.

Heavy job: PathWhiz Docker stack, one at a time (queue it). Credentials come from the repo's own
config helper into this process's environment and are forwarded to docker as ``-e NAME`` (never
on a command line or in a file). Needs a THROWAWAY clone of the PathWhiz repo (branch
``t2pw/latest``); the script writes an ENV-driven ``config/database.yml`` into it.

    PYTHONPATH=src python scripts/webserver/export_pathbank_pwml.py \\
        --pathwhiz C:/t/pwpr/w10b --out C:/t/pathbank-mirror --pw PW000779 PW000146
    ... --index data/webserver/pathbank_index.sqlite --max-rank 3      # the 1,842 curated pathways
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

HERE = Path(__file__).resolve().parent
DATABASE_YML = """development:
  adapter: mysql2
  encoding: utf8
  database: <%= ENV['PB_SCHEMA'] %>
  username: <%= ENV['PB_USER'] %>
  password: <%= ENV['PB_PASSWORD'].to_s.inspect %>
  host: <%= ENV['PB_HOST'] %>
  port: <%= ENV['PB_PORT'] %>
  variables:
    tx_read_only: 1  # read-only from the first statement (MySQL 5.6.5-5.7; MySQL 8 renamed it transaction_read_only)
"""
AWS_STUB = "development:\n  access_key: disabled\n  secret: disabled\n  bucket: disabled\n"  # no S3 credentials in the container
STUB = "# stub: lib/tasks/copy_leaks.rake requires the copyleaks_api gem, which is not in the bundle\n"


def curated_ids(index: Path, max_rank: int, limit: Optional[int]) -> List[str]:
    """PW ids of the pathways PathBank ranks 1..max_rank that have a PWML, from the search index."""
    db = sqlite3.connect(f"file:{index.as_posix()}?mode=ro", uri=True)
    try:
        rows = db.execute("SELECT pw_id FROM pathways WHERE rank IS NOT NULL AND rank <= ? AND has_pwml = 1 "
                          "ORDER BY rank, pw_id", (max_rank,)).fetchall()
    finally:
        db.close()
    ids = [r[0] for r in rows]
    return ids[:limit] if limit else ids


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pathwhiz", type=Path, required=True, help="throwaway clone of PathWhiz (t2pw/latest)")
    ap.add_argument("--out", type=Path, required=True, help="mirror root; files go to <out>/pwml_markups/")
    ap.add_argument("--pw", nargs="*", default=[], help="PW accessions")
    ap.add_argument("--index", type=Path, default=None, help="search index (with --max-rank)")
    ap.add_argument("--max-rank", type=int, default=0, help="also export every pathway of rank <= N")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--script", type=Path, default=HERE / "pathbank_to_pwml.rb", help="Ruby script to run (default: export)")
    ap.add_argument("--force", action="store_true", help="re-export files that already exist")
    ap.add_argument("--env-file", type=Path, default=None)
    ap.add_argument("--image", default="smpdb-app:latest")
    ap.add_argument("--bundle-volume", default="t2pw-pwdraw_bundle", help="docker volume holding the Ruby gems")
    args = ap.parse_args(argv)

    ids = list(args.pw)
    if args.max_rank:
        if args.index is None:
            sys.exit("--max-rank needs --index")
        ids += curated_ids(args.index, args.max_rank, args.limit)
    ids = list(dict.fromkeys(ids))
    if not ids:
        sys.exit("nothing to export")

    if args.env_file is not None:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=args.env_file, override=False)
    from t2pw.config import resolution_db_config

    cfg = resolution_db_config()
    if not cfg.get("host") or not cfg.get("user"):
        print("export_pathbank_pwml: BLOCKED: PathBank DB is not configured", file=sys.stderr)
        return 2
    env = dict(os.environ, PB_HOST=cfg["host"], PB_PORT=cfg.get("port") or "3306", PB_USER=cfg["user"],
               PB_PASSWORD=cfg.get("password") or "", PB_SCHEMA=cfg.get("schema") or "pathbank")
    if args.force:
        env["FORCE"] = "1"

    cfg_dir = args.pathwhiz / "config"
    (cfg_dir / "database.yml").write_text(DATABASE_YML, encoding="utf-8")  # ENV references only
    if not (cfg_dir / "moldb.yml").exists() and (cfg_dir / "moldb.yml.sample").exists():
        shutil.copy(cfg_dir / "moldb.yml.sample", cfg_dir / "moldb.yml")
    out = (args.out / "pwml_markups").resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pb_pwml_") as work:
        w = Path(work)
        (w / "ids.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        shutil.copy(args.script, w / "job.rb")
        (w / "aws.yml").write_text(AWS_STUB, encoding="utf-8")
        (w / "stubs").mkdir()
        (w / "stubs" / "copyleaks_api.rb").write_text(STUB, encoding="utf-8")
        subprocess.run(["docker", "rm", "-f", "t2pw-pb-pwml"], capture_output=True)  # a killed earlier run
        cmd = ["docker", "run", "--rm", "--name", "t2pw-pb-pwml"]
        for k in ("PB_HOST", "PB_PORT", "PB_USER", "PB_PASSWORD", "PB_SCHEMA", "FORCE"):
            cmd += ["-e", k]
        cmd += ["-e", "RAILS_ENV=development", "-e", "RUBYLIB=/stubs",
                "-e", "JAVA_HOME=/usr/lib/jvm/java-7-openjdk-amd64",
                "-v", f"{args.pathwhiz.resolve().as_posix()}:/app",
                "-v", f"{args.bundle_volume}:/opt/ruby-2.2.0/lib/ruby/gems/2.2.0",
                "-v", f"{(w / 'aws.yml').resolve().as_posix()}:/app/config/aws.yml:ro",  # hide the clone's S3 keys
                "-v", f"{w.resolve().as_posix()}:/work:ro", "-v", f"{(w / 'stubs').resolve().as_posix()}:/stubs:ro",
                "-v", f"{out.as_posix()}:/out", "-w", "/app", args.image,
                "bash", "-c", "cd /app && bundle exec rails runner /work/job.rb 2>&1 | grep -v '^DEPRECATION' | tail -n 500"]
        rc = subprocess.run(cmd, env=env).returncode
    subprocess.run(["docker", "rm", "-f", "t2pw-pb-pwml"], capture_output=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
