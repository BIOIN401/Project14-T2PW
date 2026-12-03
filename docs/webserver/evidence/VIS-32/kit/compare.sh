#!/bin/bash
# compare.sh <labelA> <labelB>
#   Compares two redraw.sh outputs (C:/t/vis-runs/out/draw/<label>/) -> C:/t/vis-runs/out/compare/<A>__<B>/
#   table.md (totals, per pathway auto, per other style; A -> B (delta)) and pairs/<slug>_<style>.png (A | B, captioned).
#   Light work (PIL), runs directly, no queue.
# (the e2e3 venv has Playwright but NO PIL, so the repo venv, which has PIL, is used here)
exec C:/Users/Angad/Desktop/SummerBIOIN/Project14-T2PW/.venv/Scripts/python.exe C:/t/vis-runs/kit/compare.py "${1:?labelA}" "${2:?labelB}"
