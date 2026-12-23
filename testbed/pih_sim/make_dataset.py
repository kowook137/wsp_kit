"""Publish the base policy's training data the way a lab would have it: scripted-expert demonstrations as an
HDF5 (ACT/ALOHA-style) dataset. Same episodes the C base was trained on (train pool, r1 region, idx 0..19) plus the
100 r1 replay demos (idx 200000..). The base's on-policy DAgger samples were never stored (as often in practice).
usage: python -m testbed.pih_sim.make_dataset --out runs/testbed/train_dataset"""
import argparse, multiprocessing as mp
import numpy as np

from .env import PIHEnv
from .cspec import c_spec, c_obs, ENV_CFG
from .controllers import ReferencePolicy, KP, KD

_G = {}


def _init():
    _G.update(exp=ReferencePolicy(), env=PIHEnv(ENV_CFG))


def _demo(i):
    env, exp = _G["env"], _G["exp"]
    o = env.reset(c_spec("train", i, "r1")); done = False; T, O, A = [], [], []
    while not done:
        u = exp(o); T.append(env.t); O.append(c_obs(o)); A.append(o[:6] + (u + KD * o[6:12]) / KP)   # virtual joint target
        o, done = env.step(u)
    return i, env.outcome, np.array(T), np.array(O, np.float32), np.array(A, np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args(argv)
    from wsp_kit.core.episode import Episode, Layout
    from wsp_kit.formats.hdf5_aloha import save
    from .cell import LAYOUT
    idx = list(range(20)) + list(range(200000, 200100))
    with mp.get_context("fork").Pool(a.workers, initializer=_init) as p:
        res = p.map(_demo, idx, chunksize=1)
    eps = [Episode(dict(id=f"demo_{i}", outcome=oc, source="sim"), dict(t=t, obs=o, action=ac)) for i, oc, t, o, ac in res]
    save(a.out, eps, Layout.from_json(LAYOUT))
    print(f"{len(eps)} demos -> {a.out}; success {np.mean([e.outcome == 'success' for e in eps]):.2f}")


if __name__ == "__main__":
    main()
