"""Closed-form fitting utilities (no gradients).

WHEN: whenever an edit can be phrased as "these inputs should produce these outputs": ridge regression for a
linear map, random features + ridge for a smooth nonlinear map. Always hold out part of the data and report the
held-out error; choose lam by that error, not by the training error.
"""
import numpy as np


def ridge(X, Y, lam=1e-3, intercept=True, prior=None):
    """argmin_W ||[X 1] W - Y||^2 + lam ||W - prior||^2 (intercept not penalised). X [N,d], Y [N,k].
    Returns (W [d,k], b [k])."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    if intercept:
        mx, my = X.mean(0), Y.mean(0)
        Xc, Yc = X - mx, Y - my
    else:
        mx, my, Xc, Yc = np.zeros(X.shape[1]), np.zeros(Y.shape[1]), X, Y
    d = X.shape[1]; P = np.zeros((d, Y.shape[1])) if prior is None else np.asarray(prior, np.float64)
    A = Xc.T @ Xc + lam * len(X) * np.eye(d)
    W = np.linalg.solve(A, Xc.T @ Yc + lam * len(X) * P)
    return W, my - mx @ W


def random_features(X, width, act="tanh", scale=1.0, seed=0):
    """Random first layer for a feature map phi(X) = act(X W1 + b1). Returns (W1 [d,width], b1 [width])."""
    r = np.random.default_rng(seed); d = np.asarray(X).shape[1]
    W1 = r.normal(0, scale / np.sqrt(d), (d, width)); b1 = r.uniform(-np.pi, np.pi, width) * 0.5
    return W1, b1


ACTS = {"tanh": np.tanh, "relu": lambda z: np.maximum(z, 0), "silu": lambda z: z / (1 + np.exp(-z)),
        "sigmoid": lambda z: 1 / (1 + np.exp(-z)), "gelu": lambda z: 0.5 * z * (1 + np.tanh(0.79788456 * (z + 0.044715 * z ** 3)))}


def fit_random_features(X, Y, width=512, act="tanh", lam=1e-3, scale=1.0, seed=0, val_frac=0.2):
    """Fit Y ~ act(X W1 + b1) W2 + b2 with random (W1, b1) and ridge (W2, b2). Returns dict with weights and the
    held-out relative error."""
    X = np.asarray(X, np.float64); Y = np.asarray(Y, np.float64)
    W1, b1 = random_features(X, width, act, scale, seed)
    H = ACTS[act](X @ W1 + b1)
    r = np.random.default_rng(seed + 1); idx = r.permutation(len(X)); nv = int(val_frac * len(X))
    va, tr = idx[:nv], idx[nv:]
    W2, b2 = ridge(H[tr], Y[tr], lam)
    err = None
    if nv:
        P = H[va] @ W2 + b2; err = float(np.linalg.norm(P - Y[va]) / (np.linalg.norm(Y[va] - Y[va].mean(0)) + 1e-12))
    W2, b2 = ridge(H, Y, lam)
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, act=act, val_rel_err=err)
