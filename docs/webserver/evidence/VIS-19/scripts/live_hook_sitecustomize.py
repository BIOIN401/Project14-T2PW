"""VIS-19 live A/B capture hook (harness only, like timing7.py): when VIS19_DUMP is set, every map_payload call of this
process dumps its input payload, its keyword arguments (db_config dropped) and the paper text before running unchanged.
Loaded as sitecustomize from PYTHONPATH by the live leg's processes only (batch parent and --single child)."""
import os

if os.environ.get("VIS19_DUMP"):
    try:
        import copy, itertools, json, time
        from t2pw.mapping import map_ids as _m

        _orig, _seq = _m.map_payload, itertools.count(1)

        def map_payload(payload, **kw):
            d = os.environ["VIS19_DUMP"]
            os.makedirs(d, exist_ok=True)
            rec = {"pid": os.getpid(), "seq": next(_seq), "time": time.time(),
                   "kwargs": {k: (str(v) if k == "cache_path" else v) for k, v in kw.items() if k not in ("db_config",)},
                   "payload": copy.deepcopy(payload)}
            with open(os.path.join(d, f"call_{os.getpid()}_{rec['seq']:02d}.json"), "w", encoding="utf-8") as f:
                json.dump(rec, f, default=str)
            return _orig(payload, **kw)

        _m.map_payload = map_payload
    except Exception as exc:  # noqa: BLE001 - the hook must never break a run
        print("VIS19_DUMP hook not installed:", exc)
