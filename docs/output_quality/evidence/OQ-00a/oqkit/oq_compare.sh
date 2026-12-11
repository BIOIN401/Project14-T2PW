#!/bin/bash
# oq_compare.sh <labelA> <labelB>
#   Compares two oq.sh runs (C:/t/vis-runs/out/oq/<label>/) -> C:/t/vis-runs/out/oq-compare/<A>__<B>/compare.md (changed check states, moved counts,
#   byte-identity of checks.json) and pairs/<slug>_<style>.png (A | B side by side, captioned). Light work (PIL), runs directly, no queue.
exec C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe C:/t/vis-runs/oqkit/oq_compare.py "${1:?labelA}" "${2:?labelB}"
