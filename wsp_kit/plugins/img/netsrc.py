"""Image + state policy network: the exact deployed forward pass (used by the kit AND copied to repair workspaces as
wslib/imgpolicy.py). Pure torch on top of the ODE-POLICY source (wslib/ode_policy in a workspace).

Inputs at every planning step (once per chunk of TA = 8 control steps):
  states  [B, 2, 27] float   the last two state frames (previous, current), raw units, channel order of the log layout
  images  {"scene": [B, 120, 160, 3] uint8, "wrist": [B, 120, 160, 3] uint8}   the CURRENT camera frames (the network
          sees the current frame in both of its two observation slots)
  carry   [B, 6] or None     ODE only: the joint target where the previous chunk ended (None at the episode start)
Output: [B, 8, 6] joint targets [rad] for the next 8 control steps.

Model files: models/<name>.pt is either a full state_dict or a DELTA {"__wsp_delta__": {"parent": name},
"tensors": {changed tensors}}; load_sd() resolves the chain. Always load models with load_sd().
"""
from __future__ import annotations
import os
import numpy as np
import torch

CAMS = ("scene", "wrist")
H, W = 120, 160
CROP = (110, 148)
TO, TA = 2, 8
STATE_DIM = 27


def shape_meta():
    obs = {"agent_pos": {"shape": [STATE_DIM], "type": "low_dim"}}
    for c in CAMS:
        obs[c] = {"shape": [3, H, W], "type": "rgb"}
    return {"obs": obs, "action": {"shape": [7]}}


def build(kind, cfg):
    """Fresh network of the given kind ('ode' | 'act') with the training configuration."""
    from ode_policy.utils.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from ode_policy.utils.vision.model_getter import get_resnet
    sm = shape_meta()
    enc = MultiImageObsEncoder(shape_meta=sm, rgb_model=get_resnet("resnet18"), crop_shape=CROP, random_crop=True,
                               use_group_norm=True, share_rgb_model=False, imagenet_norm=False)
    if kind == "ode":
        from ode_policy.policies.ode.ode_image_policy import ODEImagePolicy
        kw = dict(hidden_dim=512, num_layers=4, cond_dim=512, solver="euler", substeps=1, vel_scale=0.05,
                  perturb_prob=0.5, perturb_pos=0.01, perturb_decay=0.7, gripper_loss_weight=0.1, field_arch="mlp",
                  field_use_s=False, cond_use_s=True, side_head=0, pose_dim=6, joint_space=True, n_grippers=1,
                  state_pose_index=list(range(6)), grip_ode=False)
        kw.update(cfg)
        return ODEImagePolicy(sm, enc, TO + TA, TA, TO, obs_as_global_cond=True, **kw)
    if kind == "act":
        from ode_policy.policies.act.act_shared_encoder_policy import ActSharedEncoderImagePolicy
        kw = dict(hidden_dim=256, dim_feedforward=1024, nheads=8, enc_layers=4, dec_layers=1, dropout=0.1,
                  pre_norm=False, kl_weight=10.0, disable_vae=False, use_task_emb=False)
        kw.update(cfg)
        return ActSharedEncoderImagePolicy(sm, enc, TO + TA, TA, TO, **kw)
    raise ValueError(kind)


def load_sd(path):
    """models/<name>.pt -> full state_dict (resolves delta files against their parent in the same directory)."""
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if "__wsp_delta__" in obj:
        sd = load_sd(os.path.join(os.path.dirname(path), obj["__wsp_delta__"]["parent"] + ".pt"))
        sd.update(obj["tensors"])
        return sd
    return obj


def is_ext_key(k):
    return k == "arch.json" or k.startswith(("ext.", "lora."))


def module(sd, kind, cfg, zero_keys=None, E=None):
    """state_dict -> network in eval mode (center crop, no dropout). A state_dict with "arch.json" (ODE only) gets its
    declared extension attached (E = the ext module, wslib/ext.py)."""
    from ode_policy.utils.normalizer import LinearNormalizer
    m = build(kind, cfg)
    n = LinearNormalizer()
    n.load_state_dict({k[len("normalizer."):]: v for k, v in sd.items() if k.startswith("normalizer.")})
    m.normalizer = n
    full = {k: torch.zeros(s) for k, s in (zero_keys or {}).items()}
    full.update({k: v for k, v in sd.items() if not is_ext_key(k)})
    m.load_state_dict(full, strict=True)
    if "arch.json" in sd:
        assert kind == "ode" and E is not None, "extensions exist for the ODE policy only (pass E = ext module)"
        attach_ext(m, E.get_arch(sd), {k: v for k, v in sd.items() if is_ext_key(k) and k != "arch.json"}, E)
    return m.eval()


def attach_ext(m, arch, params, E):
    """Extended ODE forward: the encoder features feat [B, 2102] (= x, two frames of [scene 512, wrist 512, state 27])
    feed E.cond_forward (blocks / LoRA on cond_net), and the field runs E.field_forward (blocks / LoRA on the field).
    With every added block's last layer and every LoRA B at zero the network is exactly the base."""
    from ode_policy.utils.pytorch_util import dict_apply
    E.validate(arch)
    P = {k: v.detach().float() for k, v in params.items()}
    getP = lambda k: P[k]
    lin = lambda name, x: m.get_submodule(name)(x)
    hold = {}

    def _condition(self, nobs):
        To = self.n_obs_steps
        B = next(iter(nobs.values())).shape[0]
        this = dict_apply(nobs, lambda x: x[:, :To, ...].reshape(-1, *x.shape[2:]))
        feat = self.obs_encoder(this).reshape(B, -1)
        c, nodes = E.cond_forward(arch, lin, getP, feat)
        hold["x"] = feat; hold["nodes"] = nodes
        return c, self._field_s(nobs["agent_pos"][:, To - 1])

    fc = type(m.field)

    class ExtField(fc):
        def precompute(self, c):
            return E.film_pre(arch, lin, getP, c)

        def forward(self, a, s, c, film=None, return_h=False):
            return E.field_forward(arch, lin, getP, a, c, hold["x"], film, return_h)

    m.__class__ = type("Ext" + type(m).__name__, (type(m),), {"_condition": _condition})
    m.field.__class__ = ExtField
    m.ext_arch, m.ext_P, m.ext_hold = arch, P, hold
    return m


def obs_dict(states, images):
    x = {"agent_pos": torch.as_tensor(np.asarray(states), dtype=torch.float32)}
    for c in CAMS:
        im = torch.as_tensor(np.asarray(images[c])).permute(0, 3, 1, 2).float().div_(255.0)      # B,3,H,W
        x[c] = im[:, None].expand(-1, TO, -1, -1, -1)
    return x


@torch.no_grad()
def plan(m, kind, states, images, carry=None):
    """-> numpy [B, 8, 6] joint targets (the deployed computation)."""
    x = obs_dict(states, images)
    if kind == "ode":
        a0 = None if carry is None else torch.as_tensor(np.asarray(carry), dtype=torch.float32)
        out = m.predict_action(x, a0=a0)
    else:
        out = m.predict_action(x)
    return out["action"][:, :, :6].double().numpy()


@torch.no_grad()
def trace(m, kind, states, images, names, carry=None):
    """Run plan() and return {name: output tensor} of the named submodules (forward hooks), e.g.
    'obs_encoder' (the [B*2, 1051] per-frame features: scene 512, wrist 512, state 27 in this order),
    'obs_encoder.key_model_map.scene' (ResNet features of the scene camera), 'cond_net' (ODE condition),
    'field.layers.0' ... Names are those of m.named_modules(). Outputs that are tuples are returned as tuples."""
    got, hs = {}, []
    mods = dict(m.named_modules())
    for n in names:
        hs.append(mods[n].register_forward_hook(lambda mod, inp, out, n=n: got.setdefault(n, out)))
    try:
        a = plan(m, kind, states, images, carry)
    finally:
        for h in hs:
            h.remove()
    got["_actions"] = a
    return got
