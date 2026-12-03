#!/bin/bash
# Usage: "C:/Program Files/Git/bin/bash.exe" C:/t/vis-runs/new1203/setup.sh <tree>
# Does NOT create the worktree. Copies .env (never printed), then seeds the full-text cache.
T=${1:?usage: setup.sh <tree>}
P=C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW
[ -d "$T/src" ] || { echo "$T is not a worktree"; exit 2; }
[ -f "$T/.env" ] || cp "$P/.env" "$T/.env"
[ -f "$T/.env" ] || { echo ".env copy failed"; exit 2; }
PYTHONPATH=$T/src PYTHONIOENCODING=utf-8 $P/.venv/Scripts/python.exe -I -u -X utf8 \
  C:/t/vis-runs/new1203/seed_fulltext.py "$T" C:/t/vis-runs/new1203
