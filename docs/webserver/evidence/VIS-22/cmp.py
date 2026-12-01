import json
L=lambda p:json.load(open(p,encoding='utf-8'))
o=L('C:/t/rev-vis19-out/live_base.json');b=L('C:/t/vis22-work/out/live_base_c44.json');h=L('C:/t/vis22-work/out/live_head22.json')
for x,y,z in zip(o,b,h):
    f=lambda r:(r.get('pid'),r.get('decision'),r.get('error'))
    mark='CHANGED' if f(y)!=f(z) or y.get('cands')!=z.get('cands') else ''
    print(x['abbr'],'| orig',x.get('pid'),'| c44',f(y),'| vis22',f(z),mark)
    if mark: print('   c44 cands',y.get('cands'),'\n   v22 cands',z.get('cands'))
