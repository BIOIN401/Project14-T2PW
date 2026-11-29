import sys, runpy
sys.path.insert(0, "C:/t/ws-search2/src")
script = "C:/t/ws-search2/scripts/webserver/export_pathbank_pwml.py"
sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")
