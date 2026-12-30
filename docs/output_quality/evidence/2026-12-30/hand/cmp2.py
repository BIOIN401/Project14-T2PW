"""ideas/cmp.py with one change: both sides are matched to the title with the same ChEBI names, those the new run stored."""
import json, sys
src = open("C:/t/plant50/ideas/cmp.py", encoding="utf-8").read()
src = src.replace("    o = [one(p) for p in ps]", """    NAMES[:] = next((x for p in ps[2:] if (x := json.loads(p.read_text(encoding='utf-8'))['run'].get(KEY))), [])
    o = [one(p) for p in ps]""")
src = src.replace('X, D = sys.argv[1]', '''import t2pw_slim.llm.second_look as SL
KEY, NAMES, plain = sys.argv[3], [], title_matches
title_matches = lambda pw, extra=(): plain(pw, NAMES)
X, D = sys.argv[1]''')
exec(src)
