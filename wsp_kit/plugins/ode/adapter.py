"""ODE policy adapter (ODE-POLICY repo, low-dim `agent_pos` observation, joint-space neural-ODE action head).

Network (as deployed): x = normalise(obs window of To=2 frames) -> cond_net (Linear-SiLU-Linear) -> condition c;
vector field over the normalised action state an (FiLM-conditioned residual MLP); Euler integration, one step per
control step, Ta steps per chunk; the next chunk starts where the previous one ended (carry). Supports declarative
architecture extensions (ext.py) and reports internals (condition, hidden layers, field velocities).

meta: kind="ode", cfg (ODEImagePolicy kwargs overrides), obs_dim, n_obs_steps, chunk, layout, zero_keys
"""
from __future__ import annotations
import io, json, os, sys
import numpy as np
import torch

from ...core.adapter import PolicyAdapter, register, obs_windows
from . import ext as E

THIRD = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "third_party", "ODE-POLICY")
if THIRD not in sys.path:
    sys.path.insert(0, THIRD)

TO, TA = 2, 8


def _configure(meta):
    E.configure(obs=int(meta["obs_dim"]), hid=512, cdim=512, pose=int(meta.get("pose_dim", 6)), n_layers=int(meta["cfg"].get("num_layers", 4)))


def build_module(meta):
    from ode_policy.utils.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from ode_policy.policies.ode.ode_image_policy import ODEImagePolicy
    D = int(meta["obs_dim"]); To, Ta = int(meta.get("n_obs_steps", TO)), int(meta.get("chunk", TA))
    sm = {"obs": {"agent_pos": {"shape": [D], "type": "low_dim"}}, "action": {"shape": [int(meta.get("action_dim", 7))]}}
    enc = MultiImageObsEncoder(shape_meta=sm, rgb_model=torch.nn.Identity())
    kw = dict(hidden_dim=512, num_layers=4, cond_dim=512, solver="euler", substeps=1, vel_scale=0.05, perturb_prob=0.5,
              perturb_pos=0.01, perturb_decay=0.7, gripper_loss_weight=0.1, field_arch="mlp", field_use_s=False, cond_use_s=True,
              side_head=0, pose_dim=6, joint_space=True, n_grippers=1, state_pose_index=list(range(6)), grip_ode=False)
    kw.update(meta["cfg"])
    return ODEImagePolicy(sm, enc, To + Ta, Ta, To, obs_as_global_cond=True, **kw)


def _pkey(k):
    return k.replace(".", "__")


class _ExtField(torch.nn.Module):
    def precompute(self, c):
        pol = self._owner[0]
        return E.film_pre(pol.ext_arch, _base_lin(pol), _ext_P(pol), c)

    def forward(self, a, s, c, film=None, return_h=False):
        pol = self._owner[0]
        return E.field_forward(pol.ext_arch, _base_lin(pol), _ext_P(pol), a, c, pol._ext_x, film, return_h)


def _ext_P(pol):
    d = pol.ext_params
    return lambda k: d[_pkey(k)]


def _base_lin(pol):
    return lambda name, x: pol.get_submodule(name)(x)


def _ext_condition(self, nobs):
    To = self.n_obs_steps; B = next(iter(nobs.values())).shape[0]
    x = nobs["agent_pos"][:, :To].reshape(B, -1)
    c, nodes = E.cond_forward(self.ext_arch, _base_lin(self), _ext_P(self), x)
    self._ext_x = x; self._ext_hc = nodes["hc"]
    return c, self._field_s(nobs["agent_pos"][:, To - 1])


_CLS = {}


def attach_ext(pol, arch, params):
    """Swap in the extended forward (class swap: survives deepcopy/.to/state_dict)."""
    E.validate(arch)
    bc, fc = type(pol), type(pol.field)
    if bc not in _CLS:
        _CLS[bc] = type("Ext" + bc.__name__, (bc,), {"_condition": _ext_condition})
    if fc not in _CLS:
        _CLS[fc] = type("Ext" + fc.__name__, (_ExtField, fc), {})
    pol.__class__ = _CLS[bc]; pol.field.__class__ = _CLS[fc]; pol.field._owner = [pol]
    pol.ext_arch = arch
    dev = next(pol.parameters()).device
    pol.ext_params = torch.nn.ParameterDict({_pkey(k): torch.nn.Parameter(v.detach().float().clone().to(dev)) for k, v in params.items()})
    pol._ext_x = None
    return pol


@register("ode")
class ODEAdapter(PolicyAdapter):
    supports_ext = True
    _cache = {}

    # ------------------------------------------------------------- I/O
    def import_checkpoint(self, path, layout=None, strip_stats=False, **kw):
        """ODE-POLICY / wap_pih checkpoint dict(kind='ode', cfg, state_dict, obs_dim[, arch]) -> (sd, meta)."""
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["kind"] == "ode", ck["kind"]
        sd = {}
        zero = {}
        for k, v in ck["state_dict"].items():
            if v.numel() == 0:
                zero[k] = list(v.shape); continue
            if strip_stats and ".input_stats." in k:
                continue
            sd[k[len("ext_params."):].replace("__", ".") if k.startswith("ext_params.") else k] = v.clone()
        if ck.get("arch") is not None:
            sd = E.set_arch(sd, ck["arch"])
        meta = dict(kind="ode", cfg=ck["cfg"], obs_dim=int(ck.get("obs_dim", 41)), n_obs_steps=TO, chunk=TA, action_dim=7,
                    pose_dim=6, zero_keys=zero, layout=layout.to_json() if layout is not None else None)
        return sd, meta

    def to_checkpoint(self, sd, meta):
        sd = dict(sd); arch = E.get_arch(sd); sd.pop("arch.json", None)
        full = {k: torch.zeros(s) for k, s in meta.get("zero_keys", {}).items()}
        for k, v in sd.items():
            full["ext_params." + _pkey(k) if self.is_ext_key(k) else k] = v
        ck = dict(kind="ode", cfg=meta["cfg"], state_dict=full, obs_dim=meta["obs_dim"], force_scale=None, obs_kind="kit")
        if arch is not None:
            ck["arch"] = arch
        return ck

    def export_checkpoint(self, sd, meta, path):
        torch.save(self.to_checkpoint(sd, meta), path)

    # ------------------------------------------------------------- module
    def module(self, sd, meta, device="cpu"):
        """The repo's ODEImagePolicy with these weights (extension attached)."""
        from ode_policy.utils.normalizer import LinearNormalizer
        _configure(meta)
        pol = build_module(meta)
        n = LinearNormalizer(); n.load_state_dict({k[len("normalizer."):]: v for k, v in sd.items() if k.startswith("normalizer.")})
        pol.normalizer = n
        arch = E.get_arch(sd)
        if arch is not None:
            attach_ext(pol, arch, {k: v for k, v in sd.items() if self.is_ext_key(k) and k != "arch.json"})
        full = self.to_checkpoint(sd, meta)["state_dict"]
        pol.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in full.items()}, strict=True)
        return pol.to(device).eval()

    def _mod(self, sd, meta):
        key = id(sd)
        m = self._cache.get(key)
        if m is None or m[0] is not sd:
            self._cache.clear(); self._cache[key] = (sd, self.module(sd, meta))
        return self._cache[key][1]

    # ------------------------------------------------------------- execution
    @torch.no_grad()
    def plan(self, sd, meta, obs_window, carry=None, images=None):
        pol = self._mod(sd, meta)
        x = torch.as_tensor(np.asarray(obs_window), dtype=torch.float32)
        a0 = None if carry is None else torch.as_tensor(np.asarray(carry), dtype=torch.float32)
        out = pol.predict_action({"agent_pos": x}, a0=a0)
        return out["action"][:, :, :int(meta.get("pose_dim", 6))].double().numpy()

    def normalizer(self, sd, meta):
        P = "normalizer.params_dict."
        return {"obs": (sd[P + "agent_pos.scale"].double().numpy(), sd[P + "agent_pos.offset"].double().numpy()),
                "action": (sd[P + "action.scale"][:6].double().numpy(), sd[P + "action.offset"][:6].double().numpy())}

    @torch.no_grad()
    def activations(self, sd, meta, obs_window, carry=None):
        """Condition c, cond hidden hc, start state an0, integrated path and field velocities (normalised units)."""
        pol = self._mod(sd, meta)
        x = torch.as_tensor(np.asarray(obs_window), dtype=torch.float32)
        nobs = pol._normalize_obs({"agent_pos": x}); c, s_ = pol._condition(nobs)
        hc = pol._ext_hc if getattr(pol, "ext_arch", None) is not None else torch.nn.functional.silu(pol.cond_net[0](nobs["agent_pos"].reshape(x.shape[0], -1)))
        sc, of = pol._pose_norm()
        a = (torch.as_tensor(np.asarray(carry), dtype=torch.float32) if carry is not None else x[:, -1, :6]) * sc + of
        film = pol.field.precompute(c); a0n = a; vs, path = [], []
        for _ in range(int(meta.get("chunk", TA))):
            v = pol._f(a, s_, c, film); vs.append(v); a = a + v; path.append(a)
        return dict(c=c, hc=hc, a0n=a0n, path_n=torch.stack(path, 1), v_n=torch.stack(vs, 1))

    # ------------------------------------------------------------- inspection / editing
    def is_ext_key(self, k):
        return k == "arch.json" or k.startswith(("ext.", "lora."))

    def validate_ext(self, sd, meta, cap):
        _configure(meta)
        arch = E.get_arch(sd)
        if arch is None:
            if any(self.is_ext_key(k) for k in sd):
                raise ValueError("extension tensors without arch.json (use ext.set_arch)")
            return dict(added_params=0)
        E.validate(arch, sd, cap=cap)
        return dict(added_params=E.n_added(arch), arch=arch)

    def inspect(self, sd, meta):
        _configure(meta)
        arch = E.get_arch(sd); body = {k: v for k, v in sd.items() if k != "arch.json"}
        r = {k: dict(shape=list(v.shape), mean=round(float(v.float().mean()), 6), std=round(float(v.float().std()), 6) if v.numel() > 1 else 0.0,
                     absmax=round(float(v.float().abs().max()), 6)) for k, v in body.items()}
        out = dict(kind="ode", n_params=self.n_params(body), tensors=r)
        if arch is not None:
            out["extension"] = dict(arch=arch, added_params=E.n_added(arch))
        lay = meta.get("layout")
        if lay and "cond_net.0.weight" in sd:
            from ...core.episode import Layout
            L = Layout.from_json(lay); D = meta["obs_dim"]; W = sd["cond_net.0.weight"].double(); g = {}
            for fr in range(int(meta.get("n_obs_steps", TO))):
                for name, sl in L.obs_slices().items():
                    g[f"frame{fr}.{name}"] = round(float(W[:, fr * D + sl.start: fr * D + sl.stop].norm()), 4)
            out["cond_net0_input_group_col_norm"] = g
        return out

    def agent_files(self, sd, meta):
        from . import agent_src
        _configure(meta)
        ext_src = open(E.__file__).read() + f"\n\nconfigure(**{json.dumps(E.dims())})\n"
        return {"odepolicy.py": agent_src.forward_source(meta), "ext.py": ext_src,
                "example_patch.py": agent_src.EXAMPLE_PATCH, "example_ext_patch.py": agent_src.EXAMPLE_EXT}

    def agent_net_doc(self, sd, meta):
        from . import agent_src
        return agent_src.net_doc(meta, self.n_params({k: v for k, v in sd.items() if not self.is_ext_key(k)}))
