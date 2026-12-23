"""Final judgement on held-out episodes (plays the role of humans / operating metrics: success, takt, retention).
usage: python -m testbed.pih_sim.judge --store <ModelStore dir> --models base,v1 --scenarios r1,r5 --n 100 --out judge.json
Writes per-episode outcomes and takt; prints paired success deltas vs the first model."""
import argparse, json, pathlib, sys, time
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--store", required=True); ap.add_argument("--models", required=True)
    ap.add_argument("--scenarios", required=True); ap.add_argument("--n", type=int, default=100); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--pool", default="holdout"); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args(argv)
    from wsp_kit.core.store import ModelStore
    from wsp_kit.core.metrics import summarize, paired
    from .cell import rollout
    st = ModelStore(a.store); meta = st.meta
    out = json.loads(pathlib.Path(a.out).read_text()) if pathlib.Path(a.out).exists() else {}
    models = a.models.split(","); idxs = list(range(a.start, a.start + a.n))
    for sc in a.scenarios.split(","):
        for m in models:
            k = f"{m}|{sc}|{a.pool}|{a.start}:{a.start + a.n}"
            if k in out:
                continue
            t0 = time.time()
            res = rollout(meta["kind"], st.load(m), meta, sc, a.pool, idxs, a.workers)
            out[k] = dict(model=m, scenario=sc, pool=a.pool, per=[[r["i"], r["outcome"], round(float(r["t"][-1] - r["t"][0]), 3)] for r in res])
            pathlib.Path(a.out).write_text(json.dumps(out, indent=0))
            s = summarize([p[1] for p in out[k]["per"]], [p[2] for p in out[k]["per"]])
            print(f"{m:12s} {sc:12s} succ {s['success']:.3f} takt {s['takt_success_mean']} ({time.time() - t0:.0f}s)", flush=True)
        b = out.get(f"{models[0]}|{sc}|{a.pool}|{a.start}:{a.start + a.n}")
        for m in models[1:]:
            c = out[f"{m}|{sc}|{a.pool}|{a.start}:{a.start + a.n}"]
            print(f"  {m} vs {models[0]} on {sc}: {paired([p[1] for p in c['per']], [p[1] for p in b['per']])}")


if __name__ == "__main__":
    main()
