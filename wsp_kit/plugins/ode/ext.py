"""Declarative architecture extensions of the ODE policy (pure torch; this file is also given to the repair agent).

An extended model = the base ODE policy + an ARCH spec (JSON-serialisable dict) + the new tensors. The spec can only
describe whitelisted modules, so the result is always a plain neural network over the existing inputs (the two
33-dim observation frames and the ODE state). No state-dependent branching is expressible.

ARCH = {
  "version": 1,
  "blocks": [                                    # extra MLP branches, evaluated in the order given
    {"name": "b1",                               # lowercase/digits, single '_' separators, <= 24 chars, unique
     "inputs": ["x_now", "hc"],                  # concatenated in this order (see NODES)
     "layers": [["linear", 64], ["silu"], ["linear", 512]],   # whitelist: linear <out> [, "nobias"], silu, relu,
                                                              # tanh, gelu, sigmoid, layernorm
     "to": "c",                                  # target node (see TARGETS)
     "mode": "add"}                              # "add": target += y   |  "film": y = [g, b] (2*dim), target = target*(1+g)+b
  ],
  "lora": [{"target": "field.layers.0.lin", "rank": 8}]       # W x  ->  W x + B (A x)   on a base Linear
}
Nodes (dims): condition stage, once per chunk:
    x_prev 33, x_now 33, x 66 (= [x_prev, x_now], normalised obs) -> hc_pre 512 (= cond_net.0(x)) -> hc 512 (= SiLU(hc_pre))
    -> c 512 (= cond_net.2(hc))
  field stage, at every Euler step (x_prev, x_now, x and c are also available here):
    an 6 (normalised ODE state) -> h0 512 (= field.inp(an)) -> h1 .. h4 512 (after FiLM layer i) -> out 6 (= field.out(h4);
    the velocity is v = vel_scale * out)
A block that writes to node T may only read nodes that are complete before T: for the condition stage the order is
x* < hc_pre < hc < c; for the field stage x*, c, an < h0 < h1 < h2 < h3 < h4 < out. Widening an existing layer by k
units is the same as a block with a k-unit hidden layer (e.g. widen cond_net by k: inputs [x], [[linear,k],[silu],
[linear,512]] to c).
LoRA targets: cond_net.0, cond_net.2, field.inp, field.out, field.layers.<i>.lin, field.layers.<i>.film.

Tensors (in the plain state_dict): block b, layer j: "ext.<b>.<j>.weight" [out, in], "ext.<b>.<j>.bias" [out]
(layernorm: weight/bias [dim]); LoRA: "lora.<target>.A" [rank, in], "lora.<target>.B" [out, rank]; the spec itself as
"arch.json" (uint8 tensor of the JSON text; use get_arch / set_arch).
"""
from __future__ import annotations
import json, re
import torch
import torch.nn.functional as F

VERSION = 1
ACTS = {"silu": F.silu, "relu": F.relu, "tanh": torch.tanh, "gelu": F.gelu, "sigmoid": torch.sigmoid}
COND_ORDER = ["x", "hc_pre", "hc", "c"]                    # x_prev/x_now rank with x
COND_TARGETS = ["hc_pre", "c"]


def configure(obs=33, hid=512, cdim=512, pose=6, n_layers=4):
    """Set the base network's dimensions (the policy adapter calls this from the model metadata; the copy given to an
    agent has them fixed)."""
    global OBS, HID, CDIM, POSE, N_LAYERS, COND_NODES, FIELD_NODES, FIELD_ORDER, FIELD_TARGETS, LORA_SHAPES
    OBS, HID, CDIM, POSE, N_LAYERS = obs, hid, cdim, pose, n_layers
    COND_NODES = {"x_prev": OBS, "x_now": OBS, "x": 2 * OBS, "hc_pre": HID, "hc": HID, "c": CDIM}
    FIELD_NODES = {"an": POSE, **{f"h{i}": HID for i in range(N_LAYERS + 1)}, "out": POSE}
    FIELD_ORDER = ["an"] + [f"h{i}" for i in range(N_LAYERS + 1)] + ["out"]
    FIELD_TARGETS = [f"h{i}" for i in range(N_LAYERS + 1)] + ["out"]
    LORA_SHAPES = {"cond_net.0": (2 * OBS, HID), "cond_net.2": (HID, CDIM), "field.inp": (POSE, HID), "field.out": (HID, POSE),
                   **{f"field.layers.{i}.lin": (HID, HID) for i in range(N_LAYERS)},
                   **{f"field.layers.{i}.film": (CDIM, 2 * HID) for i in range(N_LAYERS)}}


def dims():
    return dict(obs=OBS, hid=HID, cdim=CDIM, pose=POSE, n_layers=N_LAYERS)


configure()
MAX_BLOCKS, MAX_LAYERS, MAX_WIDTH, MAX_RANK = 32, 12, 4096, 256


def _rank(node, stage):
    base = node if node not in ("x_prev", "x_now") else "x"
    if stage == "cond":
        return COND_ORDER.index(base)
    return -1 if base in ("x", "c") else FIELD_ORDER.index(base)


def stage_of(target):
    return "cond" if target in COND_TARGETS else "field"


def node_dim(n):
    return COND_NODES.get(n, FIELD_NODES.get(n))


# ---------------------------------------------------------------- spec <-> tensors
def get_arch(sd):
    t = sd.get("arch.json")
    return None if t is None else json.loads(bytes(t.to(torch.uint8).tolist()).decode())


def set_arch(sd, arch):
    sd = dict(sd); sd["arch.json"] = torch.tensor(list(json.dumps(arch, sort_keys=True).encode()), dtype=torch.uint8)
    return sd


def param_shapes(arch):
    """{key: shape} of every tensor the spec needs."""
    out = {}
    for b in arch.get("blocks", []):
        d = sum(node_dim(n) for n in b["inputs"])
        for j, L in enumerate(b["layers"]):
            if L[0] == "linear":
                out[f"ext.{b['name']}.{j}.weight"] = (int(L[1]), d)
                if "nobias" not in L[2:]:
                    out[f"ext.{b['name']}.{j}.bias"] = (int(L[1]),)
                d = int(L[1])
            elif L[0] == "layernorm":
                out[f"ext.{b['name']}.{j}.weight"] = (d,); out[f"ext.{b['name']}.{j}.bias"] = (d,)
    for l in arch.get("lora", []):
        i, o = LORA_SHAPES[l["target"]]; r = int(l["rank"])
        out[f"lora.{l['target']}.A"] = (r, i); out[f"lora.{l['target']}.B"] = (o, r)
    return out


def n_added(arch):
    n = 0
    for s in param_shapes(arch).values():
        k = 1
        for x in s:
            k *= x
        n += k
    return n


def validate(arch, sd=None, cap=None):
    """Raise ValueError if the spec is not allowed (or, with sd, if the tensors do not match it)."""
    if not isinstance(arch, dict) or arch.get("version") != VERSION or set(arch) - {"version", "blocks", "lora"}:
        raise ValueError("ARCH must be {'version': 1, 'blocks': [...], 'lora': [...]}")
    blocks, loras = arch.get("blocks", []), arch.get("lora", [])
    if not isinstance(blocks, list) or not isinstance(loras, list) or len(blocks) > MAX_BLOCKS:
        raise ValueError(f"blocks/lora must be lists (<= {MAX_BLOCKS} blocks)")
    names = set()
    for b in blocks:
        if not isinstance(b, dict) or set(b) - {"name", "inputs", "layers", "to", "mode"}:
            raise ValueError(f"block keys: name, inputs, layers, to, mode ({b})")
        if not isinstance(b.get("name"), str) or not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", b["name"]) or len(b["name"]) > 24 or b["name"] in names:
            raise ValueError(f"block name: lowercase letters/digits with single '_' separators, <= 24 chars, unique ({b.get('name')})")
        names.add(b["name"])
        T = b.get("to"); mode = b.get("mode", "add")
        if T not in COND_TARGETS + FIELD_TARGETS or mode not in ("add", "film"):
            raise ValueError(f"block {b['name']}: to must be one of {COND_TARGETS + FIELD_TARGETS}, mode add|film")
        st = stage_of(T)
        allowed = set(COND_NODES) if st == "cond" else set(FIELD_NODES) | {"x_prev", "x_now", "x", "c"}
        ins = b.get("inputs")
        if not isinstance(ins, list) or not ins or any(n not in allowed for n in ins):
            raise ValueError(f"block {b['name']}: inputs must be a non-empty list of {sorted(allowed)}")
        if any(_rank(n, st) >= _rank(T, st) for n in ins):
            raise ValueError(f"block {b['name']}: inputs must be computed before its target {T}")
        Ls = b.get("layers")
        if not isinstance(Ls, list) or not 1 <= len(Ls) <= MAX_LAYERS:
            raise ValueError(f"block {b['name']}: 1..{MAX_LAYERS} layers")
        d = sum(node_dim(n) for n in ins); last = None
        for L in Ls:
            if not isinstance(L, list) or not L or L[0] not in ("linear", "layernorm", *ACTS):
                raise ValueError(f"block {b['name']}: layer {L} not in whitelist (linear, layernorm, {', '.join(ACTS)})")
            if L[0] == "linear":
                if len(L) not in (2, 3) or not isinstance(L[1], int) or not 1 <= L[1] <= MAX_WIDTH or (len(L) == 3 and L[2] != "nobias"):
                    raise ValueError(f"block {b['name']}: ['linear', out(1..{MAX_WIDTH})] or ['linear', out, 'nobias']")
                d = L[1]
            elif len(L) != 1:
                raise ValueError(f"block {b['name']}: {L[0]} takes no arguments")
            last = L[0]
        want = node_dim(T) * (2 if mode == "film" else 1)
        if d != want:
            raise ValueError(f"block {b['name']}: output width {d}, target {T} needs {want}")
    seen = set()
    for l in loras:
        if not isinstance(l, dict) or set(l) != {"target", "rank"} or l["target"] not in LORA_SHAPES or l["target"] in seen \
                or not isinstance(l["rank"], int) or not 1 <= l["rank"] <= MAX_RANK:
            raise ValueError(f"lora entries: {{'target': one of {sorted(LORA_SHAPES)}, 'rank': 1..{MAX_RANK}}} (unique targets)")
        seen.add(l["target"])
    if cap is not None and n_added(arch) > cap:
        raise ValueError(f"added parameters {n_added(arch)} exceed the cap {cap}")
    if sd is not None:
        need = param_shapes(arch)
        have = {k for k in sd if k.startswith(("ext.", "lora."))}
        if have != set(need):
            miss, extra = sorted(set(need) - have)[:5], sorted(have - set(need))[:5]
            raise ValueError(f"tensors do not match ARCH: missing {miss}, unexpected {extra}")
        for k, s in need.items():
            if tuple(sd[k].shape) != s or not sd[k].is_floating_point():
                raise ValueError(f"{k}: shape {tuple(sd[k].shape)}, ARCH needs {s} (float)")
            if not torch.isfinite(sd[k]).all():
                raise ValueError(f"non-finite values in {k}")


def init_params(arch, seed=0, zero_last=True):
    """Default tensors for a spec (PyTorch-style uniform init; the last linear of every block and every LoRA B are zero,
    so the extended model starts exactly equal to its base)."""
    g = torch.Generator().manual_seed(seed); out = {}
    for b in arch.get("blocks", []):
        lin = [j for j, L in enumerate(b["layers"]) if L[0] == "linear"]
        for k, s in param_shapes(dict(blocks=[b])).items():
            j = int(k.split(".")[2])
            if b["layers"][j][0] == "layernorm":
                out[k] = torch.ones(s) if k.endswith("weight") else torch.zeros(s)
            elif zero_last and j == lin[-1]:
                out[k] = torch.zeros(s)
            else:
                fan = param_shapes(dict(blocks=[b]))[f"ext.{b['name']}.{j}.weight"][1]
                out[k] = (torch.rand(s, generator=g) * 2 - 1) / fan ** 0.5
    for l in arch.get("lora", []):
        i, o = LORA_SHAPES[l["target"]]; r = l["rank"]
        out[f"lora.{l['target']}.A"] = (torch.rand(r, i, generator=g) * 2 - 1) / i ** 0.5
        out[f"lora.{l['target']}.B"] = torch.zeros(o, r)
    return out


# ---------------------------------------------------------------- forward (shared by the deployed policy and wslib)
def _block(b, P, nodes):
    y = torch.cat([nodes[n] for n in b["inputs"]], dim=-1)
    for j, L in enumerate(b["layers"]):
        k = f"ext.{b['name']}.{j}"
        if L[0] == "linear":
            y = y @ P(k + ".weight").T
            if "nobias" not in L[2:]:
                y = y + P(k + ".bias")
        elif L[0] == "layernorm":
            y = F.layer_norm(y, y.shape[-1:], P(k + ".weight"), P(k + ".bias"))
        else:
            y = ACTS[L[0]](y)
    return y


def _apply_blocks(arch, P, nodes, target):
    t = nodes[target]
    for b in arch.get("blocks", []):
        if b["to"] != target:
            continue
        y = _block(b, P, nodes)
        if b.get("mode", "add") == "film":
            g, bb = y.chunk(2, dim=-1); t = t * (1 + g) + bb
        else:
            t = t + y
        nodes[target] = t
    return t


def make_linear(arch, lin, P):
    """lin(name, x): the base Linear -> the same plus its LoRA term, if any."""
    lo = {l["target"] for l in (arch or {}).get("lora", [])}

    def f(name, x):
        y = lin(name, x)
        if name in lo:
            y = y + (x @ P(f"lora.{name}.A").T) @ P(f"lora.{name}.B").T
        return y
    return f


def cond_forward(arch, lin, P, x):
    """x [B,66] normalised obs (both frames) -> (c [B,512], nodes). lin(name, x) applies a base Linear."""
    arch = arch or {}; L = make_linear(arch, lin, P)
    n = dict(x=x, x_prev=x[..., :OBS], x_now=x[..., OBS:])
    n["hc_pre"] = L("cond_net.0", x); _apply_blocks(arch, P, n, "hc_pre")
    n["hc"] = F.silu(n["hc_pre"])
    n["c"] = L("cond_net.2", n["hc"]); _apply_blocks(arch, P, n, "c")
    return n["c"], n


def film_pre(arch, lin, P, c):
    L = make_linear(arch or {}, lin, P)
    return [L(f"field.layers.{i}.film", c).chunk(2, dim=-1) for i in range(N_LAYERS)]


def field_forward(arch, lin, P, an, c, x, film=None, return_h=False):
    """an [B,6], c [B,512], x [B,66] -> out [B,6] (velocity = vel_scale * out) [, hs: h0..h4]."""
    arch = arch or {}; L = make_linear(arch, lin, P)
    film = film if film is not None else film_pre(arch, lin, P, c)
    n = dict(an=an, c=c)
    if x is not None:
        n.update(x=x, x_prev=x[..., :OBS], x_now=x[..., OBS:])
    n["h0"] = L("field.inp", an); h = _apply_blocks(arch, P, n, "h0")
    for i in range(N_LAYERS):
        g, b = film[i]
        h = h + F.silu(L(f"field.layers.{i}.lin", h) * (1 + g) + b)
        n[f"h{i + 1}"] = h; h = _apply_blocks(arch, P, n, f"h{i + 1}")
    n["out"] = L("field.out", h); out = _apply_blocks(arch, P, n, "out")
    return (out, [n[f"h{i}"] for i in range(N_LAYERS + 1)]) if return_h else out
