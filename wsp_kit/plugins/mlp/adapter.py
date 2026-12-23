"""MLP policy adapter (AlphaMLP of the P3 experiments): u = out_scale * MLP((obs - in_mean) / in_std), per-unit
activation mix h = (1 - alpha) z + alpha relu(z), optional fixed asinh force transform (force_scale).
Single-step policy (To = 1, chunk = 1); the action is whatever the MLP outputs (P3: joint torques).
Level: load / inspect / plan / patch validation (no declarative extensions)."""
from __future__ import annotations
import numpy as np
import torch

from ...core.adapter import PolicyAdapter, register


def forward(sd, obs, return_acts=False):
    sd = {k: v.double() for k, v in sd.items()}; obs = torch.as_tensor(np.asarray(obs), dtype=torch.float64)
    if "force_scale" in sd:
        raise NotImplementedError("asinh-encoded MLP: give meta['wrench_slice'] and use the force transform (not needed for inspect/patch)")
    h = (obs - sd["in_mean"]) / sd["in_std"]; acts = []
    n = len([k for k in sd if k.startswith("layers.") and k.endswith(".weight")])
    for l in range(n):
        z = h @ sd[f"layers.{l}.weight"].T + sd[f"layers.{l}.bias"]
        if l < n - 1:
            a = sd[f"alpha.{l}"]; h = (1 - a) * z + a * torch.relu(z); acts.append(h)
        else:
            h = z
    u = h * sd["out_scale"]
    return (u, acts) if return_acts else u


@register("mlp")
class MLPAdapter(PolicyAdapter):
    def import_checkpoint(self, path, layout=None, **kw):
        sd = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        sd = {k: v.clone() for k, v in sd.items()}
        meta = dict(kind="mlp", obs_dim=int(sd["in_mean"].numel()), n_obs_steps=1, chunk=1, action_dim=int(sd["out_scale"].numel()),
                    layout=layout.to_json() if layout is not None else None, cfg={})
        return sd, meta

    @torch.no_grad()
    def plan(self, sd, meta, obs_window, carry=None, images=None):
        x = np.asarray(obs_window)[:, -1]
        return forward(sd, x).numpy()[:, None, :]

    def normalizer(self, sd, meta):
        s = 1.0 / sd["in_std"].double().numpy()
        return {"obs": (s, -sd["in_mean"].double().numpy() * s), "action": None}

    @torch.no_grad()
    def activations(self, sd, meta, obs_window, carry=None):
        u, acts = forward(sd, np.asarray(obs_window)[:, -1], True)
        return {f"h{i}": a for i, a in enumerate(acts)} | {"u": u}

    def inspect(self, sd, meta):
        r = {k: dict(shape=list(v.shape), mean=round(float(v.float().mean()), 6), absmax=round(float(v.float().abs().max()), 6)) for k, v in sd.items()}
        out = dict(kind="mlp", n_params=self.n_params(sd), tensors=r)
        if meta.get("layout"):
            from ...core.episode import Layout
            L = Layout.from_json(meta["layout"]); W = sd["layers.0.weight"].double() / sd["in_std"].double()
            out["layer0_input_group_col_norm"] = {g: round(float(W[:, s].norm()), 4) for g, s in L.obs_slices().items()}
        return out

    def agent_files(self, sd, meta):
        import inspect as _i
        return {"mlppolicy.py": "import numpy as np\nimport torch\n\n\n" + _i.getsource(forward)}

    def agent_net_doc(self, sd, meta):
        n = len([k for k in sd if k.startswith("layers.") and k.endswith(".weight")])
        return (f"## The policy (`models/base.pt`): MLP with {n} Linear layers, input normalisation (in_mean, in_std), per-unit "
                f"activation mix alpha.l (0 = identity, 1 = ReLU) and output scale out_scale; forward in `wslib/mlppolicy.py`. "
                f"{self.n_params(sd) / 1e3:.0f} k parameters; all tensors editable, shapes fixed.")
