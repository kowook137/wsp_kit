"""Declarative architecture extensions of the set-input actor (pure torch; the same file is the agent's wslib/ext.py in
jobs whose edit scope allows added blocks, and the cell-side loader's code).

Rule: a block reads one or more NODES and adds its output to exactly one node. The nodes are the input and the output of
every Linear module of the actor, named "<linear>:in" / "<linear>:out" (linear = the module's parameter path, e.g. the
tensors "<linear>.weight" / "<linear>.bias"), plus "prop" (the normalised proprio vector). LINEARS (set by
configure_linears, generated from the network) lists every Linear in forward order with its input / output width and
whether it acts per slot; node_list() gives the complete node list.
Per-slot nodes hold one value per slot ([B, slots, d]); global nodes one value ([B, d]).
  * a block that reads any per-slot node is per-slot: its weights are shared by the slots, it is applied slot by slot
    (global inputs are given to every slot), and it may write only to a per-slot node (same slot);
  * a block that reads only global nodes is global; it may write to a global node or to a per-slot node (the same value
    is added to every slot).
A block writing to node T is applied when T is produced (for "<linear>:in" right before that Linear is applied, for
"<linear>:out" right after); it may read nodes produced before T, and T itself (its value before this block). Blocks
writing to the same node are applied in the order listed. Every block's last layer starts at zero, so an extended model
starts equal to its parent.

ARCH = {"version": 2,
        "blocks": [{"name": "<lowercase, digits, single '_'>", "inputs": ["<node>", ...], "to": "<node>",
                    "layers": [["linear", <out>] | ["linear", <out>, "nobias"] | ["silu"] | ["relu"] | ["elu"] | ["tanh"] |
                               ["gelu"] | ["sigmoid"] | ["layernorm"], ...]}]}
The last layer's output width must equal the width of the "to" node.
Tensors: block b, layer j: "ext.<b>.<j>.weight" [out, in], "ext.<b>.<j>.bias" [out] (layernorm: weight / bias [dim]);
the spec itself as "arch.json" (get_arch / set_arch).
"""
from __future__ import annotations
import json, re
import torch
import torch.nn.functional as F

VERSION = 2
ACTS = {"silu": F.silu, "relu": F.relu, "elu": F.elu, "tanh": torch.tanh, "gelu": F.gelu, "sigmoid": torch.sigmoid}
MAX_BLOCKS, MAX_LAYERS, MAX_WIDTH = 32, 12, 4096
LINEARS = []          # [(name, in_dim, out_dim, per_slot)] in forward order
PROP_DIM = 195


def configure_linears(table, prop_dim=195):
    global LINEARS, PROP_DIM
    LINEARS = [tuple(x) for x in table]; PROP_DIM = int(prop_dim)


def nodes():
    """{node: (rank, width, per_slot)} in forward order (prop first)."""
    out = {"prop": (0, PROP_DIM, False)}
    for i, (n, di, do, ps) in enumerate(LINEARS):
        out[f"{n}:in"] = (2 * i + 1, int(di), bool(ps)); out[f"{n}:out"] = (2 * i + 2, int(do), bool(ps))
    return out


def node_list():
    return [f"{k} ({'per-slot' if ps else 'global'}, {w})" for k, (_, w, ps) in sorted(nodes().items(), key=lambda kv: kv[1][0])]


# ---------------------------------------------------------------- spec <-> tensors
def get_arch(sd):
    t = sd.get("arch.json")
    return None if t is None else json.loads(bytes(t.to(torch.uint8).tolist()).decode())


def set_arch(sd, arch):
    sd = dict(sd); sd["arch.json"] = torch.tensor(list(json.dumps(arch, sort_keys=True).encode()), dtype=torch.uint8)
    return sd


def param_shapes(arch):
    N = nodes(); out = {}
    for b in arch.get("blocks", []):
        d = sum(N[n][1] for n in b["inputs"])
        for j, L in enumerate(b["layers"]):
            if L[0] == "linear":
                out[f"ext.{b['name']}.{j}.weight"] = (int(L[1]), d)
                if "nobias" not in L[2:]:
                    out[f"ext.{b['name']}.{j}.bias"] = (int(L[1]),)
                d = int(L[1])
            elif L[0] == "layernorm":
                out[f"ext.{b['name']}.{j}.weight"] = (d,); out[f"ext.{b['name']}.{j}.bias"] = (d,)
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
    if not LINEARS:
        raise ValueError("configure_linears() has not been called")
    if not isinstance(arch, dict) or arch.get("version") != VERSION or set(arch) - {"version", "blocks"}:
        raise ValueError("ARCH must be {'version': 2, 'blocks': [...]}")
    blocks = arch.get("blocks", [])
    if not isinstance(blocks, list) or len(blocks) > MAX_BLOCKS:
        raise ValueError(f"blocks must be a list (<= {MAX_BLOCKS})")
    N = nodes(); names = set()
    for b in blocks:
        if not isinstance(b, dict) or set(b) != {"name", "inputs", "to", "layers"}:
            raise ValueError(f"block keys: name, inputs, to, layers ({b})")
        if not isinstance(b["name"], str) or not re.fullmatch(r"[a-z0-9]+(_[a-z0-9]+)*", b["name"]) or len(b["name"]) > 24 or b["name"] in names:
            raise ValueError(f"block name: lowercase letters/digits with single '_' separators, <= 24 chars, unique ({b.get('name')})")
        names.add(b["name"])
        T, ins = b["to"], b["inputs"]
        if T not in N or T == "prop":
            raise ValueError(f"block {b['name']}: 'to' must be a Linear input/output node (node_list())")
        if not isinstance(ins, list) or not ins or any(n not in N for n in ins) or len(set(ins)) != len(ins):
            raise ValueError(f"block {b['name']}: inputs must be a non-empty list of distinct nodes (node_list())")
        if any(N[n][0] > N[T][0] for n in ins):
            raise ValueError(f"block {b['name']}: inputs must be produced before {T} (or be {T} itself)")
        slot = any(N[n][2] for n in ins)
        if slot and not N[T][2]:
            raise ValueError(f"block {b['name']}: a block reading per-slot nodes may write only to a per-slot node")
        Ls = b["layers"]
        if not isinstance(Ls, list) or not 1 <= len(Ls) <= MAX_LAYERS:
            raise ValueError(f"block {b['name']}: 1..{MAX_LAYERS} layers")
        d = sum(N[n][1] for n in ins); lin = 0
        for L in Ls:
            if not isinstance(L, list) or not L or L[0] not in ("linear", "layernorm", *ACTS):
                raise ValueError(f"block {b['name']}: layer {L} not in the whitelist")
            if L[0] == "linear":
                if len(L) not in (2, 3) or not isinstance(L[1], int) or not 1 <= L[1] <= MAX_WIDTH or (len(L) == 3 and L[2] != "nobias"):
                    raise ValueError(f"block {b['name']}: ['linear', out(1..{MAX_WIDTH})] or ['linear', out, 'nobias']")
                d = L[1]; lin += 1
            elif len(L) != 1:
                raise ValueError(f"block {b['name']}: {L[0]} takes no arguments")
        if not lin or Ls[-1][0] != "linear":
            raise ValueError(f"block {b['name']}: the last layer must be linear (it starts at zero)")
        if d != N[T][1]:
            raise ValueError(f"block {b['name']}: output width {d}, node {T} has width {N[T][1]}")
    if cap is not None and n_added(arch) > cap:
        raise ValueError(f"added parameters {n_added(arch)} exceed the cap {cap}")
    if sd is not None:
        need = param_shapes(arch); have = {k for k in sd if k.startswith("ext.")}
        if have != set(need) or any(k.startswith("lora.") for k in sd):
            raise ValueError(f"tensors do not match ARCH: missing {sorted(set(need) - have)[:5]}, unexpected {sorted(have - set(need))[:5]}")
        for k, s in need.items():
            if tuple(sd[k].shape) != s or not sd[k].is_floating_point():
                raise ValueError(f"{k}: shape {tuple(sd[k].shape)}, ARCH needs {s} (float)")
            if not torch.isfinite(sd[k]).all():
                raise ValueError(f"non-finite values in {k}")


def init_params(arch, seed=0):
    """Default tensors: PyTorch-style uniform init, the last linear of every block zero (output starts at zero)."""
    g = torch.Generator().manual_seed(seed); out = {}
    for b in arch.get("blocks", []):
        shapes = param_shapes(dict(blocks=[b])); last = max(j for j, L in enumerate(b["layers"]) if L[0] == "linear")
        for k, s in shapes.items():
            j = int(k.split(".")[2])
            if b["layers"][j][0] == "layernorm":
                out[k] = torch.ones(s) if k.endswith("weight") else torch.zeros(s)
            elif j == last:
                out[k] = torch.zeros(s)
            else:
                fan = shapes[f"ext.{b['name']}.{j}.weight"][1]
                out[k] = (torch.rand(s, generator=g) * 2 - 1) / fan ** 0.5
    return out


# ---------------------------------------------------------------- forward
def _body(b, P, x):
    for j, L in enumerate(b["layers"]):
        k = f"ext.{b['name']}.{j}"
        if L[0] == "linear":
            x = x @ P(k + ".weight").T
            if "nobias" not in L[2:]:
                x = x + P(k + ".bias")
        elif L[0] == "layernorm":
            x = F.layer_norm(x, x.shape[-1:], P(k + ".weight"), P(k + ".bias"))
        else:
            x = ACTS[L[0]](x)
    return x


class Runtime:
    """Per forward pass: holds the node values and applies the blocks. lin(name, x) replaces F.linear for every Linear."""

    def __init__(self, arch, P, prop):
        self.P = P; self.vals = {"prop": prop}
        self.by_target = {}
        for b in (arch or {}).get("blocks", []):
            self.by_target.setdefault(b["to"], []).append(b)

    def _apply(self, node, x):
        self.vals[node] = x
        for b in self.by_target.get(node, []):
            ins = [self.vals[n] for n in b["inputs"]]
            if any(v.dim() == 3 for v in ins):                              # per-slot block: global inputs to every slot
                K = next(v.shape[1] for v in ins if v.dim() == 3)
                ins = [v if v.dim() == 3 else v[:, None, :].expand(-1, K, -1) for v in ins]
            y = _body(b, self.P, torch.cat(ins, -1))
            x = x + (y[:, None, :] if (x.dim() == 3 and y.dim() == 2) else y)
            self.vals[node] = x
        return x

    def lin(self, name, x):
        x = self._apply(f"{name}:in", x)
        y = F.linear(x, self.P(name + ".weight"), self.P(name + ".bias"))
        return self._apply(f"{name}:out", y)
