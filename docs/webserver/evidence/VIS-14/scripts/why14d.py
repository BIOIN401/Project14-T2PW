import csv, json, sys
runs = [x for x in json.load(open("C:/t/ev-cm/runlist.json", encoding="utf-8")) if x["q"]]
print(len(runs), runs[0].keys() if runs else None)
