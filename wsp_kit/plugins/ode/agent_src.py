"""What a repair agent gets for an ODE policy: a pure-torch forward (incl. extensions), the network description and
example patches. Generated from the model metadata (dimensions, layout, vel_scale)."""
import json

FORWARD = '''"""ODE policy forward pass (pure torch), identical to the deployed policy, INCLUDING architecture extensions
(wslib/ext.py: ARCH spec + extra tensors stored in the same state_dict). See TASK.md.

All functions take the plain state_dict `sd` of models/<name>.pt (float tensors). Shapes: B = batch, D = %(D)d.
  normalize_obs(sd, obs[B,D])             -> x[B,D]        x = obs * s_obs + o_obs   ("limits" normaliser)
  condition(sd, obs2[B,%(To)d,D])            -> c[B,512], hc[B,512]   (c = condition, hc = SiLU hidden of cond_net)
  condition_full(sd, obs2)                -> c, nodes dict (x, x_prev, x_now, hc_pre, hc, c)
  field(sd, an[B,6], c, x=None, return_h=False) -> v[B,6] (normalised action units per step) [, hs: h0..h4]
                                             x = nodes["x"]; needed only if a field-stage block reads x*
  integrate(sd, a0n[B,6], c, n=%(Ta)d, x=None) -> path[B,n,6] in normalised units (Euler, 1 step per action step)
  plan(sd, obs2[B,%(To)d,D], a0_raw[B,6])     -> actions[B,%(Ta)d,6] in raw units (the chunk the robot executes)
  a0_raw = the last executed action (carried over from the previous chunk); at the episode start the measured joint
  positions (obs channels 0..5).
Without "arch.json" in sd this is exactly the base network.
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext as E
OBS_LAYOUT = %(layout)s
OBS_NAMES = [f"{n}[{j}]" for n, k in OBS_LAYOUT for j in range(k)]
OBS_SLICES = {}
_i = 0
for _n, _k in OBS_LAYOUT:
    OBS_SLICES[_n] = slice(_i, _i + _k); _i += _k
VEL_SCALE = %(vel)r
CHUNK = %(Ta)d
P = "normalizer.params_dict."


def _fns(sd):
    lin = lambda name, x: x @ sd[name + ".weight"].T + sd[name + ".bias"]
    return E.get_arch(sd), lin, (lambda k: sd[k])


def normalize_obs(sd, obs):
    return obs * sd[P + "agent_pos.scale"] + sd[P + "agent_pos.offset"]


def a_norm(sd):
    """(scale, offset) of the action state: an = a_raw * scale + offset (first 6 entries)."""
    return sd[P + "action.scale"][:6], sd[P + "action.offset"][:6]


def condition_full(sd, obs2):
    x = normalize_obs(sd, obs2).reshape(obs2.shape[0], -1)
    arch, lin, Pf = _fns(sd)
    return E.cond_forward(arch, lin, Pf, x)


def condition(sd, obs2):
    c, n = condition_full(sd, obs2)
    return c, n["hc"]


def field(sd, an, c, x=None, return_h=False):
    arch, lin, Pf = _fns(sd)
    r = E.field_forward(arch, lin, Pf, an, c, x, return_h=return_h)
    return (VEL_SCALE * r[0], r[1]) if return_h else VEL_SCALE * r


def integrate(sd, a0n, c, n=CHUNK, x=None):
    arch, lin, Pf = _fns(sd)
    film = E.film_pre(arch, lin, Pf, c)
    a = a0n; out = []
    for _ in range(n):
        a = a + VEL_SCALE * E.field_forward(arch, lin, Pf, a, c, x, film); out.append(a)
    return torch.stack(out, 1)


def plan(sd, obs2, a0_raw):
    sc, of = a_norm(sd)
    c, nodes = condition_full(sd, obs2)
    return (integrate(sd, a0_raw * sc + of, c, x=nodes["x"]) - of) / sc
'''

NET = """## The policy (`models/base.pt`, a plain torch state_dict; exact forward in `wslib/odepolicy.py`)
An **ODE policy** (neural-ODE action head). Every %(Ta)d steps it plans from the last %(To)d observations; the robot
executes the planned actions (joint targets) one per step:
  x = obs * s_obs + o_obs                    (s_obs, o_obs = normalizer.params_dict.agent_pos.scale/offset)
  hc = SiLU(cond_net.0([x_prev, x_now]))     (%(D2)d -> 512; columns 0..%(D1)d = previous frame, the rest = current frame)
  c = cond_net.2(hc)                         (512 -> 512, the condition, fixed over the chunk)
  vector field over the normalised action state an (6 numbers):
     h0 = field.inp(an);  h_{i+1} = h_i + SiLU(field.layers.i.lin(h_i) * (1 + g_i) + b_i),  (g_i, b_i) = field.layers.i.film(c)
     (i = 0..3, width 512; film output = [g (512), b (512)]);  v(an, c) = %(vel)r * field.out(h_4)
  Euler integration, one step per action step: an_{k+1} = an_k + v(an_k, c), k = 0..%(Tam)d. an_0 = where the previous
  chunk ended (carried over); at the first chunk of the episode the measured joint positions.
  a = (an - o_a) / s_a  (s_a, o_a = normalizer.params_dict.action.scale/offset, first 6 entries): the executed actions.
grip_head.* and the 7th action entry are unused. Every other tensor is editable; base tensor shapes are fixed
(architecture extensions: see below). %(np).1f M parameters."""

EXAMPLE_PATCH = '''"""Example patch: a no-op. A patch defines apply(sd) -> sd; base tensors keep their shapes and dtypes."""
import torch


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    sd["field.out.bias"][0] = sd["field.out.bias"][0] * 1.0
    return sd
'''

EXAMPLE_EXT = '''"""Example extension patch: one residual MLP branch (64 hidden units) from the current observation frame to the
condition, initialised so that the extended model equals the base (last layer zero). Replace the zeros with your own
closed-form solution (see wslib/wspedit/) to make it do something."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
import ext as E

ARCH = {"version": 1,
        "blocks": [{"name": "demo", "inputs": ["x_now"], "layers": [["linear", 64], ["silu"], ["linear", 512]], "to": "c", "mode": "add"}],
        "lora": []}


def apply(sd):
    sd = {k: v.clone() for k, v in sd.items()}
    sd.update(E.init_params(ARCH, seed=0))
    sd = E.set_arch(sd, ARCH)
    E.validate(ARCH, sd)
    return sd
'''


def _layout(meta):
    lay = meta.get("layout")
    if lay:
        return [tuple(x) for x in lay["obs_groups"]]
    return [("obs", int(meta["obs_dim"]))]


def forward_source(meta):
    return FORWARD % dict(D=int(meta["obs_dim"]), To=int(meta.get("n_obs_steps", 2)), Ta=int(meta.get("chunk", 8)),
                          layout=repr(_layout(meta)), vel=float(meta["cfg"].get("vel_scale", 0.05)))


def net_doc(meta, n_params):
    D = int(meta["obs_dim"]); Ta = int(meta.get("chunk", 8))
    return NET % dict(Ta=Ta, Tam=Ta - 1, To=int(meta.get("n_obs_steps", 2)), D2=2 * D, D1=D - 1,
                      vel=float(meta["cfg"].get("vel_scale", 0.05)), np=n_params / 1e6)
