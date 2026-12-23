"""AssembleNIST PPO actor: the exact deployed forward pass (used by the kit, copied to repair workspaces as
wslib/nistpolicy.py, and used by the cell-side loader hook for extended models). Pure torch, no simulator code.

The deployed policy (assembly_policy.evaluate.TorchPolicy, deterministic) runs once per control step (25 Hz):
  points  = point cloud (B, 3 * 320) built from the current poses: 128 points on the movable part, 128 on the mating
            geometry (fixture), 32 + 32 on the two gripper fingers, all in the TCP frame, x 10 (metres -> decimetres).
            The sample points are fixed tables (sd["pts.part"] [n_tasks, 128, 3] in the part frame, sd["pts.fix"]
            [n_tasks, 128, 3] in the world frame, sd["pts.left"/"pts.right"] [32, 3] in the TCP frame), one row per
            TRAINING task of the checkpoint; sd["pts.task_row"] [20] maps the global task index (TASKS) to that row
            (-1 = task not trained).
  proprio = the last 5 frames of F numbers (oldest first; F = 30 for the released AssembleNIST observation, 39 for the
            wsp-obsx observation), normalised by a running mean/var and clipped to +-10. F = len(norm.mean) / 5.
  actor   = SimBa:  e = ELU(enc.2(ELU(enc.0(points))))                         (960 -> 256 -> 128)
                    z0 = inp(cat(e, proprio_n))                                 (128 + 5F -> 256)
                    z_{i+1} = z_i + fc2_i(SiLU(fc1_i(LN_i(z_i))))  i = 0, 1     (256 -> 1024 -> 256)
                    mean = head(LN(z_2))                                        (256 -> 8)
  action  = mean (8): 7 relative joint-position increments (q_target = q + scale_j * a_j) + gripper (a7 < -0.5 closes,
            > 0.5 opens, otherwise hold). The deterministic policy executes the mean; log_std only matters when sampling.

Observation of one step in the kit logs (obs_groups(F), F + 17 numbers; obs window = the last 5 steps, replicate-padded
at the episode start, exactly like the simulator's history buffer):
  frame (F, the proprio frame): tcp_p 3 [m], tcp_quat 4 (wxyz, sign fixed by x >= 0), tcp_lin 3 [m/s], tcp_ang 3
  [rad/s], q 7 [rad], finger 2 [m], prev_action 8 [, wsp-obsx (F = 39): ft_force 3 [N], ft_torque 3 [Nm] (wrist F/T at
  the hand mount, sensor frame, mean over the last control period, 0 right after a reset), grip_cmd 1 [m] (latched
  finger target), finger_vel 2 [m/s]]; then the pose inputs of the point cloud: tcp_R 9 (row-major), part_p 3 [m],
  part_q 4 (wxyz), task 1 (index into TASKS, all 20 tasks of the cell) [, layouts with the fixture pose: fix_p 3 [m],
  fix_q 4 (wxyz) = the observed pose of the task's mating fixture; the fixture points are placed there].

Numerics (bitwise reproduction of the deployed actions): the cell evaluates the policy single-threaded on batches of
>= 4 rows. At batch sizes 1-2 torch's CPU matmul takes another code path, and with several intra-op threads some batch
sizes (5, 6, 7, 9, ...) split the reductions differently (~1e-6 differences that grow in closed loop). forward()
therefore always pads to >= MIN_BATCH rows (replication) and runs with one torch thread.
"""
from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn.functional as F

TASKS = ("R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16", "Gs", "Gm", "Gl", "N4", "N8", "N12", "N16",
         "BNC", "DSUB", "RJ45", "USB", "WP")
FRAME_BASE = (("tcp_p", 3), ("tcp_quat", 4), ("tcp_lin", 3), ("tcp_ang", 3), ("q", 7), ("finger", 2), ("prev_action", 8))
FRAME_OBSX = (("ft_force", 3), ("ft_torque", 3), ("grip_cmd", 1), ("finger_vel", 2))
POSE = (("tcp_R", 9), ("part_p", 3), ("part_q", 4), ("task", 1))
FIXTURE = (("fix_p", 3), ("fix_q", 4))    # optional: observed pose of the mating fixture (layouts with fixture=True)
FRAMES = (30, 39)     # released observation | wsp-obsx
ACTION_GROUPS = (("dq", 7), ("grip", 1))
ROLES = {"q": "joint_position", "tcp_p": "ee_position", "tcp_lin": "ee_velocity"}
ROLES_OBSX = {"ft_force": "force"}
HISTORY = 5           # frames in the proprio window
POINT_SCALE = 10.0
MIN_BATCH = 4


def obs_groups(frame=30, fixture=False):
    if frame not in FRAMES:
        raise ValueError(f"proprio frame {frame}: expected one of {FRAMES}")
    return FRAME_BASE + (FRAME_OBSX if frame == 39 else ()) + POSE + (FIXTURE if fixture else ())


def layout_of_dim(D):
    """obs width -> (frame, fixture): 47 / 56 without, 54 / 63 with the fixture-pose channels."""
    for fr in FRAMES:
        for fx in (False, True):
            if obs_dim(fr, fx) == D:
                return fr, fx
    raise ValueError(f"no observation layout has {D} channels")


def roles(frame=30):
    return dict(ROLES, **(ROLES_OBSX if frame == 39 else {}))


def obs_dim(frame=30, fixture=False):
    return sum(k for _, k in obs_groups(frame, fixture))


def slices(frame=30, fixture=False):
    out, i = {}, 0
    for n, k in obs_groups(frame, fixture):
        out[n] = slice(i, i + k); i += k
    return out


def frame_of(sd):
    """Proprio frame width F of a model (30 or 39) from its normaliser."""
    return int(sd["norm.mean"].numel()) // HISTORY


OBS_GROUPS, SL, FRAME, OBS_DIM = obs_groups(30), slices(30), 30, obs_dim(30)       # the released layout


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


# ------------------------------------------------------------------ point cloud (= assembly_policy.rl.obs.PointTables)
def quat_to_mat_torch(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def points(tables, task, tcp_p, tcp_R, part_p, part_q, finger, fix=None):
    """tables: {part, fix, left, right} tensors; task long [B]; tcp_p [B,3]; tcp_R [B,3,3]; part_p [B,3]; part_q [B,4];
    finger [B,2] -> (B, 960) flattened, scaled point cloud in the TCP frame (part 128, fixture 128, left 32, right 32)."""
    Rt = tcp_R.transpose(1, 2)
    Rp = quat_to_mat_torch(part_q)
    pw = torch.einsum("bij,bkj->bki", Rp, tables["part"][task]) + part_p[:, None]
    p_part = torch.einsum("bij,bkj->bki", Rt, pw - tcp_p[:, None])
    p_fix = torch.einsum("bij,bkj->bki", Rt, (tables["fix"][task] if fix is None else fix) - tcp_p[:, None])
    B = task.shape[0]
    y = torch.zeros(B, 1, 3, device=task.device)
    y[:, 0, 1] = 1.0
    p_l = tables["left"][None] + y * finger[:, 0, None, None]
    p_r = tables["right"][None] - y * finger[:, 1, None, None]
    pts = torch.cat([p_part, p_fix, p_l, p_r], 1)
    return (pts * POINT_SCALE).reshape(B, -1)


def tables_of(sd):
    return {k: sd[f"pts.{k}"].float() for k in ("part", "fix", "left", "right")}


def task_rows(sd, task_global):
    """Global task index (TASKS) -> row of this model's point tables (the training task order of the checkpoint)."""
    tr = sd.get("pts.task_row")
    rows = task_global if tr is None else tr.long()[task_global]
    if bool((rows < 0).any()):
        bad = sorted({TASKS[int(i)] for i in task_global[rows < 0]})
        raise ValueError(f"tasks {bad} were not among this checkpoint's training tasks (no point tables)")
    return rows


def fixture_points(sd, rows, fix_p, fix_q):
    """Fixture sample points [B, 128, 3] placed at the OBSERVED fixture pose: x' = R_obs R_nom^T (x - p_nom) + p_obs
    (sd["pts.fix_pose"] = nominal pose per table row), computed in float64 and rounded to float32. Rows whose observed
    pose equals the nominal one (as float32) use the table unchanged (bitwise the deployed cloud)."""
    tab = sd["pts.fix"].float()[rows]
    if "pts.fix_pose" not in sd:
        raise ValueError("this model has no nominal fixture poses (pts.fix_pose): rebuild its bundle")
    nom = sd["pts.fix_pose"].double()[rows]                                       # [B, 7] p, wxyz
    fp, fq = fix_p.double(), fix_q.double()
    same = (fp == nom[:, :3].float().double()).all(1) & (fq == nom[:, 3:].float().double()).all(1)
    if bool(same.all()):
        return tab
    M = quat_to_mat_torch(fq) @ quat_to_mat_torch(nom[:, 3:]).transpose(1, 2)
    moved = (torch.einsum("bij,bkj->bki", M, tab.double() - nom[:, None, :3]) + fp[:, None]).float()
    return torch.where(same[:, None, None], tab, moved)


def inputs(sd, obs_window):
    """obs window [B, 5, F + 17] (raw, as logged) -> (points [B, 960], proprio [B, 5F]) exactly as the deployed policy
    builds them (float32)."""
    W = torch.as_tensor(np.asarray(obs_window), dtype=torch.float32)
    Fr = frame_of(sd)
    if W.shape[-1] not in (obs_dim(Fr), obs_dim(Fr, True)):
        raise ValueError(f"obs has {W.shape[-1]} channels, this model (proprio frame {Fr}) needs {obs_dim(Fr)} (or {obs_dim(Fr, True)} with the fixture pose)")
    fx = W.shape[-1] == obs_dim(Fr, True); sl = slices(Fr, fx)
    cur = W[:, -1]
    B = W.shape[0]
    rows = task_rows(sd, cur[:, sl["task"]][:, 0].round().long())
    fix = fixture_points(sd, rows, cur[:, sl["fix_p"]], cur[:, sl["fix_q"]]) if fx else None
    pts = points(tables_of(sd), rows, cur[:, sl["tcp_p"]], cur[:, sl["tcp_R"]].reshape(B, 3, 3), cur[:, sl["part_p"]],
                 cur[:, sl["part_q"]], cur[:, sl["finger"]], fix)
    prop = W[:, :, :Fr].reshape(B, HISTORY * Fr)
    return pts, prop


def norm_prop(sd, prop, eps=1e-5, clip=10.0):
    """RunningNorm: (x - norm.mean) / sqrt(norm.var + 1e-5), clipped to +-10."""
    return ((prop - sd["norm.mean"]) / torch.sqrt(sd["norm.var"] + eps)).clamp(-clip, clip)


# ------------------------------------------------------------------ actor (= assembly_policy.rl.nets.SimBa, actor part)
def actor_forward(P, pts, prop_n, arch=None, E=None, return_nodes=False):
    """P(name) -> tensor of the actor ("actor.inp.weight", ...; extension tensors "ext.*" / "lora.*").
    pts [B, 960], prop_n [B, 150] (normalised) -> mean [B, 8] [, nodes]. With arch (a declared extension, E = ext module)
    the added blocks / LoRA terms are applied; with every added last layer and every LoRA B at zero the result equals
    the base network bit for bit. nodes: pts, prop, e1, e, x, z0, b0_h, z1, b1_h, z2, zl, mean (b<i>_h = the
    1024-unit SiLU activation inside residual block i)."""
    lin = (lambda name, x: F.linear(x, P(name + ".weight"), P(name + ".bias"))) if E is None else E.make_linear(arch, P)
    blk = (lambda n, t: n[t]) if E is None else (lambda n, t: E.apply_blocks(arch, P, n, t))
    n = {"pts": pts, "prop": prop_n}
    n["e1"] = F.elu(lin("actor.enc.0", pts))
    n["e"] = F.elu(lin("actor.enc.2", n["e1"])); n["e"] = blk(n, "e")
    n["x"] = torch.cat([n["e"], prop_n], -1)
    n["z0"] = lin("actor.inp", n["x"]); n["z0"] = blk(n, "z0")
    z = n["z0"]
    for i in range(2):
        b = f"actor.blocks.{i}"
        h = F.silu(lin(b + ".fc1", F.layer_norm(z, (z.shape[-1],), P(b + ".ln.weight"), P(b + ".ln.bias"), 1e-5)))
        n[f"b{i}_h"] = h
        n[f"z{i + 1}"] = z + lin(b + ".fc2", h)
        z = n[f"z{i + 1}"] = blk(n, f"z{i + 1}")
    n["zl"] = F.layer_norm(z, (z.shape[-1],), P("actor.ln.weight"), P("actor.ln.bias"), 1e-5); n["zl"] = blk(n, "zl")
    n["mean"] = lin("actor.head", n["zl"]); n["mean"] = blk(n, "mean")
    return (n["mean"], n) if return_nodes else n["mean"]


def _getter(sd):
    return lambda k: sd[k]


@torch.no_grad()
def forward(sd, obs_window, E=None, return_nodes=False):
    """Kit model (state_dict) + obs window [B, 5, F + 17] -> mean [B, 8] (float32 tensor) [, nodes]. Pads to MIN_BATCH rows
    and runs on one torch thread (see Numerics above)."""
    nt = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _forward(sd, obs_window, E, return_nodes)
    finally:
        torch.set_num_threads(nt)


def _forward(sd, obs_window, E, return_nodes):
    W = np.asarray(obs_window); B = len(W)
    if B < MIN_BATCH:
        W = np.concatenate([W, np.repeat(W[-1:], MIN_BATCH - B, 0)])
    arch = None
    if "arch.json" in sd:
        assert E is not None, "extended model: pass E = the ext module (wslib/ext.py)"
        arch = E.get_arch(sd); E.configure(frame_of(sd))
    pts, prop = inputs(sd, W)
    out = actor_forward(_getter(sd), pts, norm_prop(sd, prop), arch, E if arch is not None else None, return_nodes)
    if return_nodes:
        m, nodes = out
        return m[:B], {k: v[:B] for k, v in nodes.items()}
    return out[:B]


def plan(sd, obs_window, E=None):
    """-> numpy [B, 1, 8] actions (the deterministic policy's mean), float64 copy of the float32 result."""
    return forward(sd, obs_window, E).double().numpy()[:, None, :]


def trace(sd, obs_window, E=None):
    """-> {node: [B, dim] tensor}: pts, prop (normalised proprio), e1, e, x, z0, b0_h, z1, b1_h, z2, zl, mean."""
    return forward(sd, obs_window, E, return_nodes=True)[1]
