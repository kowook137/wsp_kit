"""Deterministic episode generation. Same (pool, index, condition) -> identical EpisodeSpec for every model.

Pools (disjoint RNG streams): train (base-policy imitation data), dev (selection), holdout (confirmation),
test (final, once). Conditions: 'nominal' or a failure type from wap.failures.
"""
from __future__ import annotations
import zlib
import numpy as np

from .env import EpisodeSpec, HOLE_NOMINAL, Q_PRE_SEED
from .model import SimParams

POOLS = {"train": 11, "dev": 23, "holdout": 37, "test": 53, "calib": 71}

NOMINAL = dict(hole_xy_range=0.02,        # true hole xy uniform +-2 cm around nominal
               belief_sigma=0.4e-3,        # nominal localisation noise (xy) [m]
               start_box=((-0.10, 0.10), (-0.10, 0.10), (0.10, 0.20)),  # tip start offset from hole top [m]
               start_tilt=0.15,            # random tool tilt/yaw at start [rad]
               wrench_noise=0.05)


def rng_for(pool: str, index: int, condition: str = "nominal") -> np.random.Generator:
    return np.random.default_rng([POOLS[pool], int(index), zlib.crc32(condition.encode())])


_KIN = None


def start_config(r: np.random.Generator, hole: np.ndarray) -> np.ndarray:
    """IK of a random tool pose 10-20 cm above the hole (tilted up to start_tilt). Always collision free."""
    global _KIN
    from .kin import Kin, R_DOWN
    from .model import make_model
    if _KIN is None:
        _KIN = Kin(make_model(SimParams()), "tip")
    off = np.array([r.uniform(*b) for b in NOMINAL["start_box"]])
    w = r.uniform(-1, 1, 3) * NOMINAL["start_tilt"]
    import mujoco
    qd = np.zeros(4); mujoco.mju_axisAngle2Quat(qd, w / (np.linalg.norm(w) + 1e-12), np.linalg.norm(w))
    Rw = np.zeros(9); mujoco.mju_quat2Mat(Rw, qd)
    from .env import PIHEnv
    env = PIHEnv(); env.kin = _KIN
    q, err = _KIN.ik(hole + off, Rw.reshape(3, 3) @ env._R_nom(), q0=Q_PRE_SEED, iters=1000)
    assert err < 1e-4, err
    return q


def nominal_spec(pool: str, index: int, sim: SimParams | None = None) -> EpisodeSpec:
    r = rng_for(pool, index)
    hole = HOLE_NOMINAL + np.array([*r.uniform(-1, 1, 2) * NOMINAL["hole_xy_range"], 0.0])
    off = np.array([*r.normal(0, NOMINAL["belief_sigma"], 2), 0.0])
    q0 = start_config(r, hole)
    return EpisodeSpec(hole_pos=hole, belief_offset=off, q0=q0, sim=sim or SimParams(),
                       wrench_noise=NOMINAL["wrench_noise"], noise_seed=int(r.integers(2**31)),
                       tags=dict(pool=pool, index=index, condition="nominal"))
