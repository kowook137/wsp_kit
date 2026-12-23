"""Experiment C: camera images of an episode for the repair agent (BRIEF §9 step 2). Free cameras set in code, so the
model XML / physics are untouched:
  scene : fixed, looking at the reference hole location from the front-side; the hole's displacement is visible.
  wrist : follows the tool tip (world-aligned), close-up of peg and hole surface.
Rendering is MuJoCo offscreen (MUJOCO_GL=egl). Images show the TRUE scene; the policy itself never sees them.

render_episode(policy, spec, times) -> dict(t=[...], scene=[H,W,3 uint8], wrist=[...], summary=env.summary())
"""
from __future__ import annotations
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco

from .env import PIHEnv, HOLE_NOMINAL
from .cspec import ENV_CFG

SIZE = (320, 240)


def _cams():
    sc = mujoco.MjvCamera(); sc.type = mujoco.mjtCamera.mjCAMERA_FREE
    sc.lookat[:] = HOLE_NOMINAL + np.array([0.0, 0.0, 0.06]); sc.distance = 0.55; sc.azimuth = 150.0; sc.elevation = -35.0
    wr = mujoco.MjvCamera(); wr.type = mujoco.mjtCamera.mjCAMERA_FREE
    wr.distance = 0.16; wr.azimuth = 120.0; wr.elevation = -40.0
    return sc, wr


def render_episode(policy, spec, times=(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0), size=SIZE, env=None):
    env = env or PIHEnv(ENV_CFG)
    o = env.reset(spec)
    if hasattr(policy, "reset"):
        policy.reset()
    rnd = mujoco.Renderer(env.m, height=size[1], width=size[0])
    sc, wr = _cams()
    want = sorted(times); out = dict(t=[], scene=[], wrist=[])

    def grab():
        tip = env.tip()[0]
        wr.lookat[:] = tip - np.array([0.0, 0.0, 0.02])
        for name, cam in (("scene", sc), ("wrist", wr)):
            rnd.update_scene(env.d, camera=cam); out[name].append(rnd.render().copy())
        out["t"].append(round(env.t, 3))

    done = False
    while not done:
        if want and env.t >= want[0] - 1e-9:
            grab(); want.pop(0)
        o, done = env.step(policy(o))
    grab()                                   # final frame
    rnd.close()
    out["summary"] = env.summary()
    return out


def save_strip(frames, path):
    """Save one camera's frames as a horizontal PNG strip (needs PIL or imageio; falls back to .npy)."""
    strip = np.concatenate(frames, axis=1)
    try:
        from PIL import Image
        Image.fromarray(strip).save(path)
    except ImportError:
        np.save(os.path.splitext(path)[0] + ".npy", strip)
    return path
