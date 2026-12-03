# Redraw kit (VIS-32a)
Redraws the 9 test pathways x 4 styles (auto, bands, cell, spine) from existing `pwml_ir.json` inputs with any tree's code
(no pipeline replay), measures them, makes hi-res PNGs, and compares two runs.

    bash C:/t/vis-runs/kit/redraw.sh <tree> <label> [<inputs-label=d1203>]
    REPLAY=1 bash C:/t/vis-runs/kit/redraw.sh <tree> <label>     # first quick12.sh replay (new inputs show/<label>), then draw
    DRYRUN=1 ...                                                  # print the queued commands only
    bash C:/t/vis-runs/kit/compare.sh <labelA> <labelB>

Use Git bash by full path (`"C:/Program Files/Git/bin/bash.exe"`); a bare `bash` from a wrapper is WSL.
Heavy part goes through queue.sh (holder sm-m-kit, MINGB 2; replay MINGB 4). Logs: C:/t/vis-runs/logs/sm-m/redraw-<label>.log.

Output `C:/t/vis-runs/out/draw/<label>/`: `<slug>/{auto,bands,cell,spine}.svg`, `<slug>/metrics.json`, `metrics.json`
(totals_auto + per pathway per style), `summary.txt`, `png/<slug>_<style>.png` (native size, scale 2), `HEAD.txt` (tree stamp).
Compare output `C:/t/vis-runs/out/compare/<A>__<B>/`: `table.md`, `pairs/<slug>_<style>.png` (A left, B right).

Files: redraw.sh, redraw_inner.sh, drawkit.py (draw + metrics, tree on sys.path), shoot.py (Playwright, e2e3 venv),
compare.sh, compare.py. Metric code is copied from draw1203/scripts/draw.py and assess/scripts/{svgm,extra,extra_parse,ink}.py.

Metric notes: `currency_on_main_row` = compound nodes whose title name is `currency.is_currency` but with neither `small` nor `cur`
class; `currency_named_main` = same with the fixed extended name list. `jargon_hits` counts regex matches in `<text>` content.
Not computed: nothing missing; `selfcheck` needs the IR (present). A tree whose draw API differs from d84b1a2b will fail per style (status failed).
