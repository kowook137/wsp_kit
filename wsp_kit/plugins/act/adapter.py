"""ACT policy adapter (ODE-POLICY repo's ActSharedEncoderImagePolicy: transformer encoder-decoder, CVAE prior at
inference, action chunk of Ta steps, optional temporal ensembling). Level: load / inspect / plan / patch validation.
Image observations: the repo's MultiImageObsEncoder takes {camera: [B, To, 3, H, W]} keys alongside agent_pos;
`plan(..., images=...)` passes them through (the kit's low-dim testbed policies have none)."""
from __future__ import annotations
import numpy as np
import torch

from ...core.adapter import PolicyAdapter, register
from ..ode.adapter import THIRD   # noqa: F401  (puts ODE-POLICY on sys.path)

TO, TA = 2, 8


def build_module(meta):
    from ode_policy.utils.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from ode_policy.policies.act.act_shared_encoder_policy import ActSharedEncoderImagePolicy
    D = int(meta["obs_dim"]); To, Ta = int(meta.get("n_obs_steps", TO)), int(meta.get("chunk", TA))
    sm = {"obs": {"agent_pos": {"shape": [D], "type": "low_dim"}}, "action": {"shape": [int(meta.get("action_dim", 7))]}}
    enc = MultiImageObsEncoder(shape_meta=sm, rgb_model=torch.nn.Identity())
    kw = dict(hidden_dim=256, dim_feedforward=1024, nheads=8, enc_layers=4, dec_layers=1, dropout=0.1, pre_norm=False, kl_weight=10.0,
              disable_vae=False, use_task_emb=False)
    kw.update(meta["cfg"])
    return ActSharedEncoderImagePolicy(sm, enc, To + Ta, Ta, To, **kw)


@register("act")
class ACTAdapter(PolicyAdapter):
    supports_images = True
    _cache = {}

    def import_checkpoint(self, path, layout=None, **kw):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert ck["kind"] == "act", ck["kind"]
        zero = {k: list(v.shape) for k, v in ck["state_dict"].items() if v.numel() == 0}
        sd = {k: v.clone() for k, v in ck["state_dict"].items() if v.numel() > 0}
        meta = dict(kind="act", cfg=ck["cfg"], obs_dim=int(ck.get("obs_dim", 41)), n_obs_steps=TO, chunk=TA, action_dim=7, zero_keys=zero,
                    exec_te=ck.get("exec_te"), layout=layout.to_json() if layout is not None else None)
        return sd, meta

    def module(self, sd, meta):
        from ode_policy.utils.normalizer import LinearNormalizer
        pol = build_module(meta)
        n = LinearNormalizer(); n.load_state_dict({k[len("normalizer."):]: v for k, v in sd.items() if k.startswith("normalizer.")}); pol.normalizer = n
        full = {k: torch.zeros(s) for k, s in meta.get("zero_keys", {}).items()}; full.update(sd)
        pol.load_state_dict(full, strict=True)
        return pol.eval()

    @torch.no_grad()
    def plan(self, sd, meta, obs_window, carry=None, images=None):
        m = self._cache.get(id(sd))
        if m is None or m[0] is not sd:
            self._cache.clear(); m = self._cache[id(sd)] = (sd, self.module(sd, meta))
        obs = {"agent_pos": torch.as_tensor(np.asarray(obs_window), dtype=torch.float32)}
        if images:
            obs.update({k: torch.as_tensor(v) for k, v in images.items()})
        return m[1].predict_action(obs)["action"][:, :, :6].double().numpy()

    def normalizer(self, sd, meta):
        P = "normalizer.params_dict."
        return {"obs": (sd[P + "agent_pos.scale"].double().numpy(), sd[P + "agent_pos.offset"].double().numpy()),
                "action": (sd[P + "action.scale"][:6].double().numpy(), sd[P + "action.offset"][:6].double().numpy())}

    def inspect(self, sd, meta):
        r = {k: dict(shape=list(v.shape), mean=round(float(v.float().mean()), 6), absmax=round(float(v.float().abs().max()), 6)) for k, v in sd.items()}
        return dict(kind="act", n_params=self.n_params(sd), tensors=r, exec_te=meta.get("exec_te"))

    def agent_net_doc(self, sd, meta):
        return (f"## The policy (`models/base.pt`): ACT (transformer encoder-decoder over the observation window, action chunks of "
                f"{meta.get('chunk', TA)} steps), {self.n_params(sd) / 1e6:.1f} M parameters. All tensors editable, shapes fixed.")
