"""Refit one Linear layer by ridge regression anchored to its current weights.

WHEN: you know what a layer should output on a set of recorded states (e.g. "on these surface-search states the
condition should equal the condition of the same state 3 mm higher", or "keep outputs unchanged on these
training-like states while changing them on these"), and the change is smooth in the layer input.
Use both the states to change AND states to preserve (retention), otherwise the refit drifts elsewhere.
The prior (old weights) keeps the edit minimal: larger lam = closer to the old layer.
"""
import numpy as np
import torch

from .closed_form import ridge


def refit_linear(W, b, X_in, Y_target, lam=1e-3, weights=None):
    """W [out,in], b [out] (torch). X_in [N,in], Y_target [N,out]. weights [N] optional sample weights.
    Returns (W_new, b_new) torch tensors of the same dtype."""
    X = np.asarray(X_in, np.float64); Y = np.asarray(Y_target, np.float64)
    if weights is not None:
        w = np.sqrt(np.asarray(weights, np.float64))[:, None]; X, Y = X * w, Y * w
    W0 = W.detach().double().numpy().T
    Wn, bn = ridge(X, Y - X @ W0 - b.detach().double().numpy(), lam)       # fit the CHANGE, prior = 0 change
    return (torch.as_tensor((W0 + Wn).T, dtype=W.dtype), torch.as_tensor(b.detach().double().numpy() + bn, dtype=b.dtype))
