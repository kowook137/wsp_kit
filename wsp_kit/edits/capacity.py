"""Capacity extensions: LoRA / adapters / extra blocks as declarative specs (ODE adapter: ext.py version 1).

WHEN: the base cannot represent the needed behaviour with its existing units (a refit of existing layers fails on
held-out states or destroys retention), or you want the change isolated in new parameters so that removing them
restores the base exactly (zero-initialised last layers). Keep added parameters well under the cap; report them.
"""


def lora_spec(targets, rank=8):
    return [{"target": t, "rank": int(rank)} for t in targets]


def arch(blocks=(), lora=()):
    return {"version": 1, "blocks": list(blocks), "lora": list(lora)}


def added_params(spec, E):
    """E = the ext module (wslib/ext.py in a workspace, wsp_kit.plugins.ode.ext in the kit)."""
    return E.n_added(spec)


def check_cap(spec, E, cap):
    n = E.n_added(spec)
    if n > cap:
        raise ValueError(f"added parameters {n} > cap {cap}")
    return n
