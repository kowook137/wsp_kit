"""v2: belief-gated virtual-world height map (identity when hole_belief z = 0.10, the training value).

With d = 0.10 - hole_belief_z the policy sees
  z' = z + D(z, d),  q' = q + J * D(z, d),  hole_belief_z' = 0.10,   D(z, d) = d * (0.25 - z) / (0.15 + d)
(start height 0.25 unchanged, hole top hb -> 0.10). The ODE state is shifted the same way: a' = a + J * D(zlin(a), d).
Implementation (all closed form, no training):
  * cond_net.0 columns of hole_belief z (both frames) set to 0 (training value 0.10 has normalised value 0 -> exact).
  * block "vcond" on hc_pre: odd-in-d paired tanh random features of (d, z_frame) -> D for each frame (ridge fit)
    -> written into hc_pre through the cond_net.0 columns of q and tip z (u = W_q (s_q*J) + W_z s_z).
  * block "vfield" on h0: same features of (d, zlin(an)) -> D -> written through field.inp (W_inp (s_a*J)).
  Paired features tanh(a d + p) - tanh(p) are exactly 0 at d = 0 -> exact identity on training-cell inputs.
Not included (small): velocity-channel scaling and field.out conjugation (time-stretch of ~12 % in virtual z).
"""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
import ext as E

J = [-0.00020553658554644933, -2.3197883665950387, -0.7787895773404451, 3.0988285457768314, -7.110235177998116e-05, -0.00020120060131171395]
G = [0.00676280670698905, -0.4429313699968441, -0.3817756894228696, -0.08505703911389348, -0.002498977862770848, -0.013666205024858082]
G0 = 0.1429828406684282
Z_OLD, Z_START = 0.10, 0.25
H = 64            # feature pairs per scalar
P = "normalizer.params_dict."
D_RANGE, Z_RANGE = (-0.03, 0.03), (0.03, 0.30)

ARCH = {"version": 1, "blocks": [
    {"name": "vcond", "inputs": ["x"], "layers": [["linear", 4 * H], ["tanh"], ["linear", 2, "nobias"], ["linear", 512, "nobias"]],
     "to": "hc_pre", "mode": "add"},
    {"name": "vfield", "inputs": ["an", "x_now"], "layers": [["linear", 2 * H], ["tanh"], ["linear", 1, "nobias"], ["linear", 512, "nobias"]],
     "to": "h0", "mode": "add"}], "lora": []}


def target(z, d):
    return d * (Z_START - z) / (Z_START - Z_OLD + d)


def features(seed=0):
    """Random (a, b, c) for H pairs and ridge coefficients w so that sum_k w_k [tanh(a d+b z+c) - tanh(-a d+b z+c)] ~ D."""
    g = torch.Generator().manual_seed(seed); dt = torch.float64
    a = (torch.rand(H, generator=g, dtype=dt) * 2 - 1) * 40
    b = (torch.rand(H, generator=g, dtype=dt) * 2 - 1) * 8
    zc = Z_RANGE[0] + torch.rand(H, generator=g, dtype=dt) * (Z_RANGE[1] - Z_RANGE[0])
    c = -b * zc + (torch.rand(H, generator=g, dtype=dt) * 2 - 1)
    n = 20000
    d = D_RANGE[0] + torch.rand(n, generator=g, dtype=dt) * (D_RANGE[1] - D_RANGE[0])
    z = Z_RANGE[0] + torch.rand(n, generator=g, dtype=dt) * (Z_RANGE[1] - Z_RANGE[0])
    # pair = feature minus the same feature with d = 0  -> exactly 0 when d = 0
    Phi = torch.tanh(d[:, None] * a + z[:, None] * b + c) - torch.tanh(z[:, None] * b + c)
    y = target(z, d)
    U, S, Vh = torch.linalg.svd(Phi, full_matrices=False)       # truncated-SVD least squares (closed form)
    keep = S > 1e-10 * S[0]
    w = Vh[keep].T @ ((U[:, keep].T @ y) / S[keep])
    err = (Phi @ w - y).abs().max().item()
    return a, b, c, w, err


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    dt0 = sd["cond_net.0.weight"].dtype; dt = torch.float64
    a, b, c, w, err = features()
    assert err < 2e-4, err
    s = sd[P + "agent_pos.scale"].to(dt); o = sd[P + "agent_pos.offset"].to(dt)
    sa = sd[P + "action.scale"][:6].to(dt); oa = sd[P + "action.offset"][:6].to(dt)
    j = torch.tensor(J, dtype=dt); gq = torch.tensor(G, dtype=dt)
    assert abs(s[32].item() - 1.0) < 1e-6 and abs(o[32].item() + Z_OLD) < 1e-6  # x[32] = hb - 0.10 = -d
    W = sd["cond_net.0.weight"].to(dt).clone()
    # write-out vectors (hc_pre change per unit D) for each frame, computed from the ORIGINAL weights
    u = []
    for f in (0, 33):
        u.append(W[:, f + 0:f + 6] @ (s[0:6] * j) + W[:, f + 14] * s[14])
    # hole belief z column -> 0 (policy always sees the training value 0.10)
    W[:, 32] = 0; W[:, 65] = 0
    sd["cond_net.0.weight"] = W.to(dt0)
    new = {}
    # vcond: rows [prev+ (H), prev- (H), now+ (H), now- (H)]
    W1 = torch.zeros(4 * H, 66, dtype=dt); b1 = torch.zeros(4 * H, dtype=dt)
    for blk, f in enumerate((0, 33)):
        for sign, off in ((1, 0), (-1, H)):
            r = slice(blk * 2 * H + off, blk * 2 * H + off + H)
            W1[r, 65] = -a if sign > 0 else 0.0      # a*d with d = -x[65]; the paired unit ignores d
            W1[r, f + 14] = b / s[14]                # b*z with z = (x - o)/s
            b1[r] = c - b * o[14] / s[14]
    W2 = torch.zeros(2, 4 * H, dtype=dt)
    W2[0, 0:H] = w; W2[0, H:2 * H] = -w; W2[1, 2 * H:3 * H] = w; W2[1, 3 * H:4 * H] = -w
    W3 = torch.stack(u, 1)                           # [512, 2]
    new.update({"ext.vcond.0.weight": W1, "ext.vcond.0.bias": b1, "ext.vcond.2.weight": W2, "ext.vcond.3.weight": W3})
    # vfield: inputs [an (6), x_now (33)]; zlin = (g/sa).an + g0 - g.(oa/sa)
    F1 = torch.zeros(2 * H, 39, dtype=dt); fb1 = torch.zeros(2 * H, dtype=dt)
    zlin_w = gq / sa; zlin_b = G0 - (gq * oa / sa).sum()
    for sign, off in ((1, 0), (-1, H)):
        r = slice(off, off + H)
        F1[r, 0:6] = b[:, None] * zlin_w[None, :]
        F1[r, 6 + 32] = -a if sign > 0 else 0.0
        fb1[r] = c + b * zlin_b
    F2 = torch.zeros(1, 2 * H, dtype=dt); F2[0, :H] = w; F2[0, H:] = -w
    F3 = (sd["field.inp.weight"].to(dt) @ (sa * j))[:, None]
    new.update({"ext.vfield.0.weight": F1, "ext.vfield.0.bias": fb1, "ext.vfield.2.weight": F2, "ext.vfield.3.weight": F3})
    sd.update({k: v.to(dt0) for k, v in new.items()})
    sd = E.set_arch(sd, ARCH)
    E.validate(ARCH, sd)
    return sd
