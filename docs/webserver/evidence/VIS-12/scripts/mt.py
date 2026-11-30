import json, sys
for f in sys.argv[1:]:
    d = json.load(open(f))
    for k, v in d.items(): print(f.split('/')[-1], k, v['w'], v['h'], v['edge_total'], v['edge_cross'], v['through_node'], v['int_total'])
