"""Declarative extensions: identity at init, validation, cap, and module == agent forward with a non-trivial extension."""
import importlib.util, sys
import numpy as np
import pytest
import torch

from wsp_kit.core.adapter import get_adapter, obs_windows
from wsp_kit.plugins.ode import ext as E

ARCH = {"version": 1, "blocks": [
    {"name": "b1", "inputs": ["x_now", "hc"], "layers": [["layernorm"], ["linear", 32], ["tanh"], ["linear", 512]], "to": "c", "mode": "add"},
    {"name": "b2", "inputs": ["an", "c"], "layers": [["linear", 16], ["silu"], ["linear", 12]], "to": "out", "mode": "film"}],
    "lora": [{"target": "field.layers.1.lin", "rank": 4}]}


def _windows(seed=4):
    r = np.random.default_rng(seed); obs = r.normal(size=(30, 33)) * 0.3
    idx = np.arange(2, 30, 8); return obs_windows(obs, 2, idx), obs[idx - 1, :6]


def test_identity_at_init(ode_model):
    sd, meta = ode_model; ad = get_adapter("ode"); E.configure(obs=33)
    sd2 = dict(sd); sd2.update(E.init_params(ARCH, seed=0)); sd2 = E.set_arch(sd2, ARCH)
    assert ad.validate_patch(sd, sd2, meta, cap=10 ** 6)["added_params"] == E.n_added(ARCH)
    W, c = _windows()
    assert np.abs(ad.plan(sd2, meta, W, c) - ad.plan(sd, meta, W, c)).max() == 0.0


def test_nontrivial_extension_module_equals_agent_forward(ode_model, tmp_path):
    sd, meta = ode_model; ad = get_adapter("ode"); E.configure(obs=33)
    p = E.init_params(ARCH, seed=1, zero_last=False); sd2 = dict(sd); sd2.update({k: v * 0.1 for k, v in p.items()}); sd2 = E.set_arch(sd2, ARCH)
    W, c = _windows()
    a = ad.plan(sd2, meta, W, c); assert np.abs(a - ad.plan(sd, meta, W, c)).max() > 1e-6
    for name, src in ad.agent_files(sd2, meta).items():
        (tmp_path / name).write_text(src)
    sys.path.insert(0, str(tmp_path))
    for m in ("ext", "odepolicy"):
        sys.modules.pop(m, None)
    import odepolicy as OP
    b = OP.plan({k: (v.double() if v.is_floating_point() else v) for k, v in sd2.items()}, torch.tensor(W), torch.tensor(c)).numpy()
    assert np.abs(a - b).max() < 1e-4


def test_invalid_specs_rejected(ode_model):
    sd, meta = ode_model; ad = get_adapter("ode"); E.configure(obs=33)
    bad = {"version": 1, "blocks": [{"name": "b", "inputs": ["c"], "layers": [["linear", 512]], "to": "hc_pre", "mode": "add"}], "lora": []}
    with pytest.raises(ValueError):
        E.validate(bad)                                     # reads c, which is computed after hc_pre
    with pytest.raises(ValueError):
        E.validate({"version": 1, "blocks": [{"name": "b", "inputs": ["x"], "layers": [["conv", 3]], "to": "c"}], "lora": []})
    sd2 = dict(sd); sd2.update(E.init_params(ARCH)); sd2 = E.set_arch(sd2, ARCH)
    with pytest.raises(ValueError):
        ad.validate_patch(sd, sd2, meta, cap=100)          # over the cap
    sd3 = dict(sd); sd3["field.out.weight"] = torch.zeros(3, 3)
    with pytest.raises(ValueError):
        ad.validate_patch(sd, sd3, meta)                   # base tensor shape changed
