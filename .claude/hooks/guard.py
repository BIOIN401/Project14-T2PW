"""Claude Code hook: turns the CLAUDE.md "never/always" rules into hard blocks.

PreToolUse  Bash|PowerShell  -> command rules below
PreToolUse  Edit|Write       -> biology-path boundary on ws/* branches
PostToolUse Edit|Write       -> fatal-only ruff check on the edited .py file

Exit 2 + stderr = blocked, and stderr is what Claude reads. Any other failure
fails OPEN (Claude Code's default), so test with `python guard.py --selftest`.
"""
import json
import os
import re
import subprocess
import sys

# Command position: start of the line or right after ; & | ( , then optional VAR=x prefixes.
_CMD = r"(?:^|[;&|(\n])\s*(?:\w+=\S*\s+)*"
PYTEST = re.compile(
    _CMD + r"(?:\S*[/\\])?py\.?test(?:\.exe)?(?=\s|$)"   # bare pytest
    r"|-m\s+pytest\b"                                     # python -m pytest
    r"|pinned_pytest\.py"                                 # the pinned runner
)
COMMAND_RULES = [
    (re.compile(r"\btaskkill\b[^;&|\n]*\s/{1,2}IM\b", re.I),
     "taskkill /IM kills every python.exe on the machine. Kill only PIDs your job created: taskkill //PID <pid> //T //F."),
    (re.compile(r"\b(?:pkill|killall)\b[^;&|\n]*python", re.I),
     "pkill/killall python is forbidden. Kill only PIDs your job created."),
    (re.compile(r"Stop-Process\b[^;&|\n]*-(?:Process)?Name\b|Get-Process\s+python[^;\n]*\|\s*Stop-Process", re.I),
     "Stopping python by name is forbidden. Stop only PIDs your job created (Stop-Process -Id <pid>)."),
    (re.compile(r"\bnohup\s"),
     "No detached processes (TEST_MATRIX section 0). Use the bounded wrapper, or run_in_background on the Bash tool."),
    (re.compile(r"\bpython[\w.]*(?:\.exe)?[\"']?\s+(?:-[uIBEOX]+\s+)*-(?=\s|$|<)"),
     "`python -` (script on stdin) hangs subagents. Write the script to the scratchpad and run the file."),
]
NEVER_COMMIT = ("data/enrichment_cache.json", "data/id_mapping_cache.json")
BIOLOGY = re.compile(r"/src/t2pw/(?:pipeline|pwml|mapping|rag|curation|llm/prompts)/")


def check_command(cmd, cwd):
    for pattern, reason in COMMAND_RULES:
        if pattern.search(cmd):
            return reason
    if PYTEST.search(cmd) and not re.search(r"--(?:version|help)\b", cmd):
        if "bounded_run.py" not in cmd:
            return ("Tests run only through the bounded wrapper "
                    "(docs/pwml_recovery_sprint/evidence/bounded_run.py). See CLAUDE.md 'Commands'.")
        if "--basetemp" not in cmd:
            return "Every pytest run needs --basetemp=<dir> (create its parent first) or 83 tests error falsely."
        if re.search(r"(?:^|\s)-n\s*auto\b", cmd):
            return "Never `pytest -n auto`: one heavy job at a time."
    if re.search(r"\bgit\b(?:\s+-C\s+\S+)?\s+commit\b", cmd):
        return check_commit(cmd, cwd)
    return None


def check_commit(cmd, cwd):
    m = (re.search(r"\bgit\s+-C\s+(\"[^\"]+\"|'[^']+'|\S+)", cmd)
         or re.search(r"\bcd\s+(\"[^\"]+\"|'[^']+'|[^\s;&]+)\s*(?:&&|;)", cmd))
    where = m.group(1).strip("\"'") if m else cwd
    where = re.sub(r"^/([a-zA-Z])/", r"\1:/", where)  # Git Bash /c/... -> C:/...

    def names(*args):
        r = subprocess.run(["git", "-C", where, *args, "--name-only"], capture_output=True, text=True)
        return r.stdout.split() if r.returncode == 0 else []

    staged = names("diff", "--cached")
    added = names("diff", "--cached", "--diff-filter=A")
    if re.search(r"\scommit\b[^;&|\n]*\s(?:-\w*a\w*|--all)\b", cmd):  # commit -a / -am / --all
        staged += names("diff")
    bad = [f for f in staged if f in NEVER_COMMIT]
    bad += [f for f in staged if re.search(r"(?:^|/)\.env(?:\.[^/]*)?$", f) and not f.endswith(".example")]
    bad += [f for f in added if f.endswith("quarantine_report.json")]
    if bad:
        return ("Refusing commit, it would include: " + ", ".join(sorted(set(bad))) +
                ". Caches and .env are never committed; a new *quarantine_report.json breaks SMOKE c106 "
                "(rename the copy). Unstage with `git restore --staged <file>`.")
    return None


def check_edit(path):
    path = path.replace("\\", "/")
    if not BIOLOGY.search(path):
        return None
    d = os.path.dirname(path)
    while d and not os.path.isdir(d):
        d = os.path.dirname(d)
    r = subprocess.run(["git", "-C", d, "branch", "--show-current"], capture_output=True, text=True)
    if r.stdout.strip().startswith("ws/"):
        return ("Merge gate 6: web-server (ws/*) tasks do not change biology code under "
                "pipeline/ pwml/ mapping/ rag/ curation/ llm/prompts/. Record an open question for the PO instead.")
    return None


def lint(path):
    if not path.endswith(".py") or not os.path.isfile(path):
        return None
    r = subprocess.run([sys.executable, "-m", "ruff", "check", "--select", "E9,F63,F7,F82",
                        "--no-cache", "--output-format", "concise", path], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 1 else None


def main():
    data = json.loads(sys.stdin.buffer.read().decode("utf-8") or "{}")
    tool, inp = data.get("tool_name", ""), data.get("tool_input", {}) or {}
    event = data.get("hook_event_name", "PreToolUse")
    if event == "PostToolUse":
        msg = lint(inp.get("file_path", ""))
        msg = msg and "ruff found a fatal error in the file you just edited:\n" + msg
    elif tool in ("Bash", "PowerShell"):
        msg = check_command(inp.get("command", ""), data.get("cwd") or os.getcwd())
    elif tool in ("Edit", "Write"):
        msg = check_edit(inp.get("file_path", ""))
    else:
        msg = None
    if msg:
        print("[guard.py] " + msg, file=sys.stderr)
        sys.exit(2)


def selftest():
    block = [
        "pytest -q tests/test_x.py",
        "PYTHONPATH=src .venv/Scripts/python.exe -m pytest tests/test_x.py",
        "cd x && .venv/Scripts/pytest.exe tests",
        "python bounded_run.py --label a -- python -m pytest -q tests/test_x.py",
        "python bounded_run.py -- python -m pytest -q --basetemp=C:/t/a -n auto tests",
        "taskkill /IM python.exe /F", "taskkill //IM python.exe //F", "pkill -f python",
        "Get-Process python | Stop-Process", "nohup python run.py &",
        "python - <<'EOF'\nprint(1)\nEOF", ".venv/Scripts/python.exe -u -",
    ]
    allow = [
        "grep -n pytest requirements.txt", "git log --grep pytest",
        "PYTHONPATH=src py docs/pwml_recovery_sprint/evidence/bounded_run.py --label l --timeout 60 --json r.json -- "
        "py -u docs/pwml_recovery_sprint/evidence/pinned_pytest.py --pin-verdict p.json -q --basetemp=C:/t/a tests/t.py",
        "python -m pytest --version", "python -c 'print(1)'", "taskkill //PID 1234 //T //F",
        "Stop-Process -Id 1234", "ls -la", "python -m ruff check src",
    ]
    for c in block:
        assert check_command(c, ".") is not None, "should block: " + c
    for c in allow:
        assert check_command(c, ".") is None, "should allow: " + c
    assert check_edit("C:/x/src/t2pw/web/app.py") is None
    print("guard selftest ok")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
