"""Virtual observations: let the unchanged base skill act on a transformed view of the world.

WHEN: inputs are outside the training data in a way a known map can bring back (target too far -> show a nearer
'carrot' target; frame shifted -> show the shifted frame; sensor scaled -> rescale), and the behaviour the base
shows on the mapped inputs is the behaviour you want. Check offline first: plan with the mapped inputs
(diagnose.replay / wslib forward) and confirm the actions look like training actions.
Two ways:
  linear map  x' = A x + c on the NORMALISED input of the first Linear layer -> fold exactly into that layer:
              W' = W A, b' = b + W c (fold_linear). Exact, zero added parameters.
  nonlinear   x' = g(x): add a residual block on the first layer's pre-activation whose target is
              W (g(x) - x) on recorded / sampled states (correction_targets + residual_block.rf_block).
Caveat: if several input groups encode the same quantity (e.g. joint angles AND tip position AND target), map them
consistently, otherwise the policy sees an impossible state.
"""
import numpy as np
import torch


def fold_linear(W, b, A, c):
    """First layer y = W x + b, x normalised input [d]. Policy should see x' = A x + c. Returns (W', b')."""
    A = torch.as_tensor(np.asarray(A), dtype=W.dtype); c = torch.as_tensor(np.asarray(c), dtype=W.dtype)
    return W @ A, b + W @ c


def correction_targets(W, X_norm, X_virtual_norm):
    """Targets for a residual block on the first layer's pre-activation: W (x' - x). Returns [N, out] numpy."""
    Wn = W.detach().double().numpy()
    return (np.asarray(X_virtual_norm, np.float64) - np.asarray(X_norm, np.float64)) @ Wn.T
