"""Declarative architecture extensions of the AssembleNIST SimBa actor (pure torch; this file is also given to the repair
agent as wslib/ext.py and used by the cell-side loader, so all three run the same forward).

An extended model = the base actor + an ARCH spec (JSON-serialisable dict) + the new tensors. The spec can only describe
whitelisted modules, so the result is always a plain feed-forward network over the existing inputs (point cloud and
normalised proprio history). No new inputs, no state-dependent branching.

ARCH = {
  "version": 1,
  "blocks": [                                    # extra MLP branches, evaluated in the order given
    {"name": "b1",                               # lowercase/digits, single '_' separators, <= 24 chars, unique
     "inputs": ["prop", "z0"],                   # concatenated in this order (see NODES)
     "layers": [["linear", 64], ["silu"], ["linear", 256]],   # whitelist: linear <out> [, "nobias"], silu, relu, elu,
                                                              # tanh, gelu, sigmoid, layernorm
     "to": "z1",                                 # target node (see TARGETS)
     "mode": "add"}                              # "add": target += y | "film": y = [g, b] (2*dim), target = target*(1+g)+b
  ],
  "lora": [{"target": "actor.blocks.0.fc1", "rank": 8}]       # W x -> W x + B (A x)   on a base Linear
}
Nodes (dims; P = 5 x frame = 150 for the released observation, 195 for wsp-obsx -- see configure()), in forward
order (see netsrc.actor_forward):
  pts 960 (scaled point cloud in the TCP frame), prop P (normalised proprio history)
  -> e1 256 (= ELU(enc.0(pts))) -> e 128 (= ELU(enc.2(e1))) -> x 128 + P (= [e, prop]) -> z0 256 (= inp(x))
  -> b0_h 1024 (= SiLU(blocks.0.fc1(LN(z0)))) -> z1 256 (= z0 + blocks.0.fc2(b0_h))
  -> b1_h 1024 -> z2 256 -> zl 256 (= LN(z2)) -> mean 8 (= head(zl), the action)
Targets: e, z0, z1, z2, zl, mean. A block that writes to node T may read nodes computed before T (the order above) and
T itself (its value before this block, i.e. after the blocks listed earlier for T); a block writing to T is applied
right after T is computed, before anything downstream reads it. Widening a
layer by k units = a block with a k-unit hidden layer (e.g. widen residual block 0 by k: inputs [z0],
[[layernorm], [linear, k], [silu], [linear, 256]] to z1). An extra residual block = such a block from [z2] to z2.
LoRA targets: actor.enc.0, actor.enc.2, actor.inp, actor.blocks.<i>.fc1, actor.blocks.<i>.fc2 (i = 0, 1), actor.head.

Tensors (in the plain state_dict): block b, layer j: "ext.<b>.<j>.weight" [out, in], "ext.<b>.<j>.bias" [out]
(layernorm: weight/bias [dim]); LoRA: "lora.<target>.A" [rank, in], "lora.<target>.B" [out, rank]; the spec itself as
"arch.json" (uint8 tensor of the JSON text; use get_arch / set_arch). init_params() gives tensors whose last block
layer and LoRA B are zero, so the extended model starts exactly equal to its parent.
"""
from __future__ import annotations
import json, re
import torch
import torch.nn.functional as F

VERSION = 1
ACTS = {"silu": F.silu, "relu": F.relu, "elu": F.elu, "tanh": torch.tanh, "gelu": F.gelu, "sigmoid": torch.sigmoid}
ORDER = ["pts", "e1", "e", "x", "z0", "b0_h", "z1", "b1_h", "z2", "zl", "mean"]      # prop ranks with pts
TARGETS = ["e", "z0", "z1", "z2", "zl", "mean"]


def configure(frame=30):
    """Set the proprio frame width F (30: released observation, 150 proprio inputs; 39: wsp-obsx, 195). The kit and the
    cell loader call this from the model; the copy given to an agent has it fixed at the end of the file."""
    global FRAME, NODES, LORA_SHAPES
    FRAME = int(frame); P = 5 * FRAME
    NODES = {"pts": 960, "prop": P, "e1": 256, "e": 128, "x": 128 + P, "z0": 256, "b0_h": 1024, "z1": 256, "b1_h": 1024,
             "z2": 256, "zl": 256, "mean": 8}
    LORA_SHAPES = {"actor.enc.0": (960, 256), "actor.enc.2": (256, 128), "actor.inp": (128 + P, 256), "actor.head": (256, 8),
                   **{f"actor.blocks.{i}.fc1": (256, 1024) for i in range(2)}, **{f"actor.blocks.{i}.fc2": (1024, 256) for i in range(2)}}


configure(30)
MAX_BLOCKS, MAX_LAYERS, MAX_WIDTH, MAX_RANK = 32, 12, 4096, 256


def _rank(node):
    return 0 if node == "prop" else ORDER.index(node)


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
        d = sum(NODES[n] for n in b["inputs"])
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
        if T not in TARGETS or mode not in ("add", "film"):
            raise ValueError(f"block {b['name']}: to must be one of {TARGETS}, mode add|film")
        ins = b.get("inputs")
        if not isinstance(ins, list) or not ins or any(n not in NODES for n in ins):
            raise ValueError(f"block {b['name']}: inputs must be a non-empty list of {sorted(NODES)}")
        if any(_rank(n) > _rank(T) or (_rank(n) == _rank(T) and n != T) for n in ins):
            raise ValueError(f"block {b['name']}: inputs must be computed before its target {T}, or be {T} itself (order {ORDER})")
        Ls = b.get("layers")
        if not isinstance(Ls, list) or not 1 <= len(Ls) <= MAX_LAYERS:
            raise ValueError(f"block {b['name']}: 1..{MAX_LAYERS} layers")
        d = sum(NODES[n] for n in ins)
        for L in Ls:
            if not isinstance(L, list) or not L or L[0] not in ("linear", "layernorm", *ACTS):
                raise ValueError(f"block {b['name']}: layer {L} not in whitelist (linear, layernorm, {', '.join(ACTS)})")
            if L[0] == "linear":
                if len(L) not in (2, 3) or not isinstance(L[1], int) or not 1 <= L[1] <= MAX_WIDTH or (len(L) == 3 and L[2] != "nobias"):
                    raise ValueError(f"block {b['name']}: ['linear', out(1..{MAX_WIDTH})] or ['linear', out, 'nobias']")
                d = L[1]
            elif len(L) != 1:
                raise ValueError(f"block {b['name']}: {L[0]} takes no arguments")
        want = NODES[T] * (2 if mode == "film" else 1)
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
        shapes = param_shapes(dict(blocks=[b]))
        for k, s in shapes.items():
            j = int(k.split(".")[2])
            if b["layers"][j][0] == "layernorm":
                out[k] = torch.ones(s) if k.endswith("weight") else torch.zeros(s)
            elif zero_last and j == lin[-1]:
                out[k] = torch.zeros(s)
            else:
                fan = shapes[f"ext.{b['name']}.{j}.weight"][1]
                out[k] = (torch.rand(s, generator=g) * 2 - 1) / fan ** 0.5
    for l in arch.get("lora", []):
        i, o = LORA_SHAPES[l["target"]]; r = l["rank"]
        out[f"lora.{l['target']}.A"] = (torch.rand(r, i, generator=g) * 2 - 1) / i ** 0.5
        out[f"lora.{l['target']}.B"] = torch.zeros(o, r)
    return out


# ---------------------------------------------------------------- forward pieces (used by netsrc.actor_forward)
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


def apply_blocks(arch, P, nodes, target):
    """Apply every block that writes to `target` (in spec order) and return the new target value."""
    t = nodes[target]
    for b in (arch or {}).get("blocks", []):
        if b["to"] != target:
            continue
        y = _block(b, P, nodes)
        if b.get("mode", "add") == "film":
            g, bb = y.chunk(2, dim=-1); t = t * (1 + g) + bb
        else:
            t = t + y
        nodes[target] = t
    return t


def make_linear(arch, P):
    """lin(name, x): the base Linear F.linear(x, W, b) -> the same plus its LoRA term, if any."""
    lo = {l["target"] for l in (arch or {}).get("lora", [])}

    def f(name, x):
        y = F.linear(x, P(name + ".weight"), P(name + ".bias"))
        if name in lo:
            y = y + (x @ P(f"lora.{name}.A").T) @ P(f"lora.{name}.B").T
        return y
    return f
