S="C:/t/vis-pw8-work/scripts/"
D="C:/t/vis17-work/scripts/"
JSON_SNIP='''
def _json_sbml(payload, base, tag):
    from t2pw.sbml.json_to_sbml import build_sbml
    jp = Path(str(base) + ".payload.json")
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(payload, f, sort_keys=True, default=str)
    try:
        build_sbml(jp, Path(str(base) + ".json.sbml"), Path(str(base) + ".jrep.json"), Path(str(base) + ".jrep.txt"),
                   default_compartment_name="cell")
    except Exception as e:  # noqa: BLE001
        Path(str(base) + ".json.sbml.error").write_text(repr(e), encoding="utf-8")
'''
# showcase
s=open(S+"show_replay.py",encoding="utf-8").read()
s=s.replace("class _NoNet:", JSON_SNIP+"\n\nclass _NoNet:",1)
old='    rec["ours_sbml"] = True\n'
assert old in s
s=s.replace(old, old+'    _json_sbml(payload, out / "showcase", "show")\n',1)
open(D+"show_replay17.py","w",encoding="utf-8").write(s)
# corpus
c=open(S+"replay97.py",encoding="utf-8").read()
c=c.replace("def key(run):", JSON_SNIP+"\n\ndef key(run):",1)
c=c.replace('from t2pw.clean_model.builder import read_run_meta  # noqa: E402','from t2pw.clean_model.builder import read_run_meta, build_from_payload  # noqa: E402\nfrom t2pw.clean_model.export.sbml import write_sbml  # noqa: E402',1)
old='    shutil.rmtree(root, ignore_errors=True)\n    return rec\n'
assert old in c
new='''    (OUT / "sbml").mkdir(exist_ok=True)
    try:
        meta17 = dict(rm)
        write_sbml(build_from_payload(payload, meta17, run_dir=str(d)), str(OUT / "sbml" / f"{idx}.ours.sbml"))
        _json_sbml(payload, OUT / "sbml" / str(idx), "corpus")
    except Exception as e:  # noqa: BLE001
        (OUT / "sbml" / f"{idx}.error").write_text(repr(e), encoding="utf-8")
'''+old
c=c.replace(old,new,1)
open(D+"replay97_17.py","w",encoding="utf-8").write(c)
