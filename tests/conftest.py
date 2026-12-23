import os, sys, pathlib
import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LAYOUT = dict(obs_groups=[["q", 6], ["qd", 6], ["tip_pos", 3], ["rot_err", 3], ["tip_vel", 6], ["wrench", 6], ["hole_belief", 3]],
              action_groups=[["q_target", 6]], roles={"q": "joint_position", "qd": "joint_velocity", "tip_pos": "ee_position",
                                                      "tip_vel": "ee_velocity", "wrench": "force", "hole_belief": "target_position"}, limits={})


@pytest.fixture(scope="session")
def ode_model():
    """A randomly initialised ODE policy (33-dim obs) as a kit model (sd, meta), normaliser fitted on random data."""
    from wsp_kit.plugins.ode.adapter import build_module
    from ode_policy.utils.normalizer import LinearNormalizer
    torch.manual_seed(0)
    meta = dict(kind="ode", cfg=dict(vel_scale=0.01), obs_dim=33, n_obs_steps=2, chunk=8, action_dim=7, pose_dim=6, zero_keys={}, layout=LAYOUT)
    pol = build_module(meta)
    r = np.random.default_rng(0); X = r.normal(size=(500, 33)).astype(np.float32); A = r.normal(size=(500, 7)).astype(np.float32)
    n = LinearNormalizer(); n.fit(data={"agent_pos": X, "action": A}, last_n_dims=1, mode="limits"); pol.set_normalizer(n)
    sd = {}
    for k, v in pol.state_dict().items():
        if v.numel() == 0:
            meta["zero_keys"][k] = list(v.shape)
        else:
            sd[k] = v.detach().clone()
    return sd, meta


@pytest.fixture
def episodes():
    from wsp_kit.core.episode import Episode
    r = np.random.default_rng(1); out = []
    for i in range(4):
        T = 40
        obs = r.normal(size=(T, 33)).astype(np.float32) * 0.3
        act = obs[:, :6] + 0.01 * r.normal(size=(T, 6)).astype(np.float32)
        out.append(Episode(dict(id=f"e{i}", outcome="success" if i % 2 else "abort_force"), dict(t=np.arange(T) * 0.004, obs=obs, action=act)))
    return out
