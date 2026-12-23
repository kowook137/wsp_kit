"""KB template (c10-ode-position-ood-virtual-target): a residual block on hc_pre that makes the base see a virtual
observation g(x) instead of x, fitted in closed form on recorded states. Fill virtual_obs() and the state file."""
import os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
import ext as E
from wspedit.residual_block import rf_block
from wspedit.virtual_obs import correction_targets

STATES = "analysis/states_x.npy"         # normalised observation windows x [N, 2*D] collected from logs -- CHANGE


def virtual_obs(x):
    """Map normalised x [N, 2D] -> virtual normalised x' (e.g. clamp the target input to the training range). CHANGE."""
    return x


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    X = np.load(STATES)
    Y = correction_targets(sd["cond_net.0.weight"], X, virtual_obs(X))
    spec, params, info = rf_block("vobs", ["x"], "hc_pre", X, Y, width=1024, act="tanh", lam=1e-3)
    arch = {"version": 1, "blocks": [spec], "lora": []}
    sd.update(params); sd = E.set_arch(sd, arch); E.validate(arch, sd)
    return sd
