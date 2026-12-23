"""Record standard episode logs of one model in one cell (what the line would hand over after a shift).
usage: python -m testbed.pih_sim.record --store <store> --model base --scenario r1+z=-0.02 --pool dev --start 0 --n 20 --out <logdir>"""
import argparse


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--store", required=True); ap.add_argument("--model", default="base")
    ap.add_argument("--scenario", required=True); ap.add_argument("--pool", default="dev"); ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20); ap.add_argument("--out", required=True); ap.add_argument("--unlabelled", action="store_true")
    a = ap.parse_args(argv)
    from wsp_kit.core.store import ModelStore
    from wsp_kit.core.episode import EpisodeLog, Layout
    from .cell import rollout, to_episodes, LAYOUT
    st = ModelStore(a.store)
    res = rollout(st.meta["kind"], st.load(a.model), st.meta, a.scenario, a.pool, list(range(a.start, a.start + a.n)))
    L = EpisodeLog(a.out); L.set_layout(Layout.from_json(LAYOUT))
    for ep in to_episodes(res, a.model, "manual", prefix=f"{a.pool}{a.start}_"):
        if a.unlabelled:
            ep.meta["outcome"] = None; ep.meta["label_source"] = None
        L.append(ep)
    print(f"{len(res)} episodes -> {a.out}")


if __name__ == "__main__":
    main()
