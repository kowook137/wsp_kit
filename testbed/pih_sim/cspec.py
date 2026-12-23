"""Experiment C episodes and observation.

Hole position = HOLE_NOMINAL + d, d = (dx, dy, 0) sampled per region in the L-infinity norm (the BRIEF's "±" ranges):
  r1  : |d|_inf <= 1 cm           (training region; preservation)
  r5  : 1 cm < |d|_inf <= 5 cm    (ring)
  r10 : 5 cm < |d|_inf <= 10 cm   (ring)
  full: |d|_inf <= 10 cm          (upper-bound training data)
Start: FIXED tool pose 15 cm above the reference hole (HOLE_NOMINAL), straight down, plus small joint noise
(uniform ±0.01 rad) -- independent of the hole, so the policy itself must travel to the hole.
Clearance 2 mm, everything else nominal (belief noise 0.4 mm, sensor noise), no faults.
Policy observation (33): q, qd, tip position (world), tool orientation error vs the fixed downward orientation
(world axis-angle), tip linear+angular velocity (world), wrench (tool frame, tared + noise), believed hole position
(world). Excluded on purpose: tip_rel (hole-relative), q_ref and search (scripted planner outputs), mode (switch rule
depends on the hole-relative pre-insertion pose).
"""
from __future__ import annotations
import dataclasses
import numpy as np

from .env import EpisodeSpec, HOLE_NOMINAL, Q_PRE_SEED, OBS_SLICES as S, EnvConfig
from .episodes import rng_for, NOMINAL
from .model import SimParams

REGIONS = {"r1": (0.0, 0.01), "r5": (0.01, 0.05), "r10": (0.05, 0.10), "full": (0.0, 0.10)}
CLEARANCE = 2.0e-3
START_HEIGHT = 0.15
JOINT_NOISE = 0.01
ENV_CFG = EnvConfig(append_belief=True)
C_LAYOUT = [("q", 6), ("qd", 6), ("tip_pos", 3), ("rot_err", 3), ("tip_vel", 6), ("wrench", 6), ("hole_belief", 3)]
C_DIM = sum(k for _, k in C_LAYOUT)
C_SLICES = {}
_i = 0
for _n, _k in C_LAYOUT:
    C_SLICES[_n] = slice(_i, _i + _k); _i += _k
_Q_START = None


def q_start():
    global _Q_START
    if _Q_START is None:
        from .kin import Kin
        from .model import make_model
        from .env import PIHEnv
        kin = Kin(make_model(SimParams()), "tip"); env = PIHEnv(); env.kin = kin
        q, err = kin.ik(HOLE_NOMINAL + np.array([0, 0, START_HEIGHT]), env._R_nom(), q0=Q_PRE_SEED, iters=1000)
        assert err < 1e-4, err
        _Q_START = q
    return _Q_START


def sample_offset(r, region):
    lo, hi = REGIONS[region]
    while True:
        d = r.uniform(-hi, hi, 2)
        if np.abs(d).max() > lo or lo == 0.0:
            return np.array([d[0], d[1], 0.0])


def c_spec(pool: str, index: int, region: str) -> EpisodeSpec:
    r = rng_for(pool, index, f"C/{region}")
    hole = HOLE_NOMINAL + sample_offset(r, region)
    off = np.array([*r.normal(0, NOMINAL["belief_sigma"], 2), 0.0])
    q0 = q_start() + r.uniform(-JOINT_NOISE, JOINT_NOISE, 6)
    return EpisodeSpec(hole_pos=hole, belief_offset=off, q0=q0, sim=SimParams(clearance=CLEARANCE),
                       wrench_noise=NOMINAL["wrench_noise"], noise_seed=int(r.integers(2**31)),
                       tags=dict(pool=pool, index=index, condition=f"C/{region}", d=hole[:2] - HOLE_NOMINAL[:2]))


def c_obs(o44):
    """Env obs (41 + belief 3, ENV_CFG) -> the 33-dim policy observation. Works on [..., 44] arrays."""
    belief = o44[..., 41:44]
    tip = o44[..., S["tip_rel"]] + belief
    return np.concatenate([o44[..., S["q"]], o44[..., S["qd"]], tip, o44[..., S["rot_err"]], o44[..., S["tip_vel"]],
                           o44[..., S["wrench"]], belief], axis=-1)
