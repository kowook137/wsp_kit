"""Adapter forward consistency: kit plan == the repo module's predict_action == the agent's pure-torch forward."""
import importlib.util, sys
import numpy as np
import torch

from wsp_kit.core.adapter import get_adapter, obs_windows


def test_ode_plan_matches_module_and_agent_forward(ode_model, tmp_path):
    sd, meta = ode_model; ad = get_adapter("ode")
    r = np.random.default_rng(2); obs = r.normal(size=(30, 33)) * 0.3
    W = obs_windows(obs, 2, np.arange(2, 30, 8)); carry = obs[np.arange(2, 30, 8) - 1, :6]
    a = ad.plan(sd, meta, W, carry)
    pol = ad.module(sd, meta)
    with torch.no_grad():
        ref = pol.predict_action({"agent_pos": torch.tensor(W, dtype=torch.float32)}, a0=torch.tensor(carry, dtype=torch.float32))["action"][:, :, :6].double().numpy()
    assert np.abs(a - ref).max() == 0.0
    for name, src in ad.agent_files(sd, meta).items():
        (tmp_path / name).write_text(src)
    sys.path.insert(0, str(tmp_path))
    spec = importlib.util.spec_from_file_location("odepolicy_t", tmp_path / "odepolicy.py"); OP = importlib.util.module_from_spec(spec); spec.loader.exec_module(OP)
    sdd = {k: v.double() for k, v in sd.items()}
    b = OP.plan(sdd, torch.tensor(W), torch.tensor(carry)).numpy()
    assert np.abs(a - b).max() < 1e-4, np.abs(a - b).max()


def test_obs_windows_replicate_pad():
    obs = np.arange(10)[:, None].astype(float)
    W = obs_windows(obs, 3, [0, 1, 5])
    assert W[:, :, 0].tolist() == [[0, 0, 0], [0, 0, 1], [3, 4, 5]]


def test_runtime_carries_state(ode_model):
    sd, meta = ode_model; ad = get_adapter("ode"); rt = ad.runtime(sd, meta)
    obs = np.random.default_rng(3).normal(size=(17, 33)) * 0.3
    acts = [rt.step(o) for o in obs]
    assert len(acts) == 17 and rt.k == 1 and np.isfinite(np.array(acts)).all()
