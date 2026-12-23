"""Residual correction block for policies with declarative extensions (ODE adapter, ext.py), fitted in closed form.

WHEN: the needed change is a nonlinear function of existing signals (observation frames, condition, hidden states)
that a single layer refit cannot express -- e.g. "add this correction to the condition only when the target is far",
"virtual observation" corrections, gated behaviours. The block is y = W2 act(W1 [inputs] + b1) + b2 added to (or
FiLM-modulating) a target node. W1 random, W2 by ridge: no gradients. Start from zero output (identity) and check
held-out error before patching. Count the parameters against the cap (capacity.py).
"""
import numpy as np
import torch

from .closed_form import fit_random_features


def rf_block(name, inputs, to, X, Y, width=512, act="tanh", lam=1e-3, scale=1.0, seed=0, mode="add"):
    """X [N, sum(input dims)] = concatenated block inputs; Y [N, dim(to)] = desired additive correction.
    Returns (block spec, {tensor key: tensor}, fit info)."""
    f = fit_random_features(X, Y, width, act, lam, scale, seed)
    spec = {"name": name, "inputs": list(inputs), "layers": [["linear", width], [act], ["linear", int(np.asarray(Y).shape[1])]],
            "to": to, "mode": mode}
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    params = {f"ext.{name}.0.weight": T(f["W1"].T), f"ext.{name}.0.bias": T(f["b1"]),
              f"ext.{name}.2.weight": T(f["W2"].T), f"ext.{name}.2.bias": T(f["b2"])}
    return spec, params, dict(val_rel_err=f["val_rel_err"], width=width, act=act, lam=lam)
