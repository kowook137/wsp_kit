"""Simulated peg-in-hole work cell (MuJoCo FR5) used ONLY to test the kit. It plays the part of the real robot +
operator: it runs a policy version through the kit adapter's deployment runtime and writes standard episode logs
(policy observation, executed action, timestamps, operator-style outcome label). Nothing privileged (sim parameters,
true hole position, expert labels) is written into the logs.

Scenarios (cells) are named "<region>[+mod...]":
  region  r1 | r5 | r10 | full       hole xy offset ring around the reference (experiment C; r1 = training cell)
  mods    z=<m>                     hole height offset [m] (e.g. z=-0.03: fixture 3 cm lower)
          cl=<m>                    diametric clearance [m] (part with a different clearance; default 2e-3)
Episode pools: "dev" (what the operator runs on request), "holdout" (final human judgement), "train".
"""
from __future__ import annotations
import dataclasses, functools, multiprocessing as mp, os
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
from .env import PIHEnv
from .cspec import c_spec, c_obs, ENV_CFG, C_LAYOUT
from .controllers import KP, KD

LAYOUT = dict(obs_groups=[list(x) for x in C_LAYOUT], action_groups=[["q_target", 6]],
              roles={"q": "joint_position", "qd": "joint_velocity", "tip_pos": "ee_position", "tip_vel": "ee_velocity",
                     "wrench": "force", "hole_belief": "target_position", "rot_err": "ee_orientation_error"},
              limits={})
DT = 0.004


def spec_for(scenario, pool, i):
    region, *mods = scenario.split("+")
    s = c_spec(pool, i, region)
    for m in mods:
        k, v = m.split("="); v = float(v)
        if k == "z":
            s = dataclasses.replace(s, hole_pos=s.hole_pos + np.array([0.0, 0.0, v]))
        elif k == "cl":
            s = dataclasses.replace(s, sim=dataclasses.replace(s.sim, clearance=v))
        else:
            raise ValueError(f"unknown scenario modifier {k}")
    return s


def track(o44, a):
    """Robot-side joint tracker (not part of the policy): tau = KP (a - q) - KD qd."""
    return KP * (a - o44[:6]) - KD * o44[6:12]


_W = {}


def _init(kind, sd, meta, internals):
    import torch
    torch.set_num_threads(1)
    from wsp_kit.core.adapter import get_adapter
    ad = get_adapter(kind)
    _W.update(ad=ad, rt=ad.runtime(sd, meta), env=PIHEnv(ENV_CFG), sd=sd, meta=meta, internals=internals)


def _episode(args):
    scenario, pool, i = args
    env, rt = _W["env"], _W["rt"]
    o = env.reset(spec_for(scenario, pool, i)); rt.reset(); done = False
    T, O, A = [], [], []
    while not done:
        ob = c_obs(o)
        a = rt.step(ob)
        T.append(env.t); O.append(ob); A.append(a)
        o, done = env.step(track(o, a))
    return dict(i=i, outcome=env.outcome, t=np.array(T), obs=np.array(O, np.float32), action=np.array(A, np.float32))


def rollout(kind, sd, meta, scenario, pool, idxs, workers=20):
    with mp.get_context("fork").Pool(min(workers, len(idxs)), initializer=_init, initargs=(kind, sd, meta, False)) as p:
        return p.map(_episode, [(scenario, pool, i) for i in idxs], chunksize=1)


def to_episodes(res, model, request, prefix=""):
    from wsp_kit.core.episode import Episode
    out = []
    for r in res:
        out.append(Episode(dict(id=f"{prefix}{r['i']}", outcome=r["outcome"], label_source="operator", model=model, request=request,
                                source="robot", interventions=0, notes=""),
                           dict(t=r["t"], obs=r["obs"], action=r["action"])))
    return out
