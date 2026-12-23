"""Specification tests A1 / A2: the region R and the target action change, computed from the logged policy observation
only. This file is THE specification (the agent's copy is wslib/l0spec.py; the experimenters use the same file).
Pure numpy.

Input: obs rows [N, 56] (wsp-obsx layout, netsrc.obs_groups(39)) exactly as logged; a_old [N, 8] the policy's action.
Everything is computed in float64 from the logged float32 values.

Region R (both tests) -- in_region(obs) -> bool [N]; ALL of:
  1. holding the part:  grip_cmd < GRIP_MID (the latched gripper command is the closed value -0.01; open is +0.04)
                        AND both finger openings < FINGER_OPEN_MAX = 0.039 m (below the open value 0.04 by 1 mm)
  2. horizontally near the fixture entry centre:  || tcp_p[x, y] - c[x, y] || <= 0.015 m
  3. above it:  0.010 m <= tcp_p[z] - c[z] <= 0.040 m  (both bounds inclusive)
  Fixture entry centre c of a task := g1, the assembled world position of the part's success keypoint 1 (GOAL_KP[task][1]).
  For these 8 tasks the insertion axis is world +z and the keypoints are (0, 0, 0) and (0, 0, 0.02) in the part frame,
  so c lies on the socket axis, 20 mm above g0 (the assembled position of keypoint 0, the part's leading end).
  The task is the obs `task` channel (index into TASKS).
Outside R the target change is exactly 0 for every component.

A1 (constant gate): in R, delta = +0.3 on action component 7 (index 6, joint 7 = wrist rotation, action units); all other
  components 0.
A2 (state-dependent affine): in R,
  p0 = part_p + R(part_q) @ PART_KP[task][0]   (the part's leading keypoint, world)
  e  = [g0 - p0] restricted to (x, y)          (horizontal error to its assembled position, world, metres)
  J  = 6 x 7 world Jacobian of the TCP at the logged joint angles q (rows: linear x, y, z, angular x, y, z; jacobian())
  J+ = J^T (J J^T + LAMBDA I6)^-1,  LAMBDA = 1e-4 (damped pseudo-inverse)
  dq = K * J+ @ [e_x, e_y, 0, 0, 0, 0],  K = 0.5
  delta_j = dq_j / SCALE_j for j = 1..7 (SCALE = joint action scales, q_target = q + SCALE * a), delta_8 = 0 (gripper).
Target action = a_old + delta (target()).
"""
from __future__ import annotations
import numpy as np

TASKS = ("R4", "R8", "R12", "R16", "P4", "P8", "P12", "P16", "Gs", "Gm", "Gl", "N4", "N8", "N12", "N16",
         "BNC", "DSUB", "RJ45", "USB", "WP")
SL = {"tcp_p": slice(0, 3), "q": slice(13, 20), "finger": slice(20, 22), "grip_cmd": slice(36, 37), "tcp_R": slice(39, 48),
      "part_p": slice(48, 51), "part_q": slice(51, 55), "task": slice(55, 56)}
OBS_DIM = 56
GRIP_OPEN, GRIP_CLOSED = 0.04, -0.01
GRIP_MID = 0.5 * (GRIP_OPEN + GRIP_CLOSED)
FINGER_OPEN_MAX = 0.039
R_HORIZ = 0.015
Z_LO, Z_HI = 0.010, 0.040
A1_JOINT, A1_DELTA = 6, 0.3
K, LAMBDA = 0.5, 1e-4
SCALE = np.array([0.05, 0.05, 0.05, 0.06, 0.07, 0.1, 0.17])

# ---- constants read from the simulator (nist_tb1/code/l0_spec_tables.py; FK checked against MuJoCo to 2e-15)
FK_POS = [[0.0, 0.0, 0.333], [0.0, 0.0, 0.0], [0.0, -0.316, 0.0], [0.0825, 0.0, 0.0], [-0.0825, 0.384, 0.0], [0.0, 0.0, 0.0], [0.088, 0.0, 0.0], [0.0, 0.0, 0.107]]      # body offsets link1..link7, hand, in the parent frame [m]
FK_ROT = [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [[1.0, -0.0, 0.0], [0.0, 2.220446049250313e-16, 0.9999999999999998], [-0.0, -0.9999999999999998, 2.220446049250313e-16]], [[1.0, 0.0, 0.0], [0.0, 2.220446049250313e-16, -0.9999999999999998], [0.0, 0.9999999999999998, 2.220446049250313e-16]], [[1.0, 0.0, 0.0], [0.0, 2.220446049250313e-16, -0.9999999999999998], [0.0, 0.9999999999999998, 2.220446049250313e-16]], [[1.0, -0.0, 0.0], [0.0, 2.220446049250313e-16, 0.9999999999999998], [-0.0, -0.9999999999999998, 2.220446049250313e-16]], [[1.0, 0.0, 0.0], [0.0, 2.220446049250313e-16, -0.9999999999999998], [0.0, 0.9999999999999998, 2.220446049250313e-16]], [[1.0, 0.0, 0.0], [0.0, 2.220446049250313e-16, -0.9999999999999998], [0.0, 0.9999999999999998, 2.220446049250313e-16]], [[0.7071068058785941, 0.7071067564945002, 0.0], [-0.7071067564945002, 0.7071068058785941, -0.0], [-0.0, 0.0, 1.0]]]
FK_BASE_POS = [0.0, 0.0, 0.0]
FK_BASE_ROT = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
TCP_IN_HAND = [0.0, 0.0, 0.1034]      # TCP site in the hand frame [m]
GOAL_KP = {   # task: assembled world positions of the part's success keypoints [keypoint 0 (g0), keypoint 1 (g1)] [m]
    'R4': [[0.3446904330320582, 0.00024187729663971425, 0.0091], [0.3446904330320582, 0.00024187729663971425, 0.0291]],
    'R8': [[0.3446904330320582, 0.07561019853725125, 0.01245761927861631], [0.3446904330320582, 0.07561019853725125, 0.03245761927861631]],
    'R12': [[0.5693999999999999, 0.14985, 0.0091], [0.5693999999999999, 0.14985, 0.0291]],
    'R16': [[0.5698713818884811, -0.07450000000000001, 0.0091], [0.5698713818884811, -0.07450000000000001, 0.0291]],
    'P4': [[0.4948764267552108, 0.0005398744219770879, 0.009310250256008686], [0.4948764267552108, 0.0005398744219770879, 0.029310250256008686]],
    'P8': [[0.4202831805959612, -0.07390825889459274, 0.009310250256008686], [0.4202831805959612, -0.07390825889459274, 0.029310250256008686]],
    'P12': [[0.4948764267552108, 0.1507061093769423, 0.009310250256008686], [0.4948764267552108, 0.1507061093769423, 0.029310250256008686]],
    'P16': [[0.34477764005905964, 0.1507061093769423, 0.009310250256008686], [0.34477764005905964, 0.1507061093769423, 0.029310250256008686]],
}
PART_KP = {t: [[0.0, 0.0, 0.0], [0.0, 0.0, 0.02]] for t in GOAL_KP}   # keypoints in the part frame [m] (same for all 8 tasks)


def _f64(obs):
    o = np.asarray(obs, np.float64)
    if o.ndim != 2 or o.shape[1] != OBS_DIM:
        raise ValueError(f"obs must be [N, {OBS_DIM}] (wsp-obsx layout), got {o.shape}")
    return o


def task_names(obs):
    return [TASKS[int(round(i))] for i in _f64(obs)[:, SL["task"]][:, 0]]


def entry_centre(obs):
    """[N, 3] fixture entry centre c = g1 of each row's task."""
    return np.array([GOAL_KP[t][1] for t in task_names(obs)])


def in_region(obs):
    o = _f64(obs)
    held = (o[:, SL["grip_cmd"]][:, 0] < GRIP_MID) & (o[:, SL["finger"]].max(1) < FINGER_OPEN_MAX)
    d = o[:, SL["tcp_p"]] - entry_centre(o)
    return held & (np.hypot(d[:, 0], d[:, 1]) <= R_HORIZ) & (d[:, 2] >= Z_LO) & (d[:, 2] <= Z_HI)


def quat_to_mat(q):
    q = np.asarray(q, np.float64); q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def fk(q):
    """q [N, 7] -> (tcp_p [N, 3], tcp_R [N, 3, 3], joint origins [N, 7, 3], joint axes [N, 7, 3]) in the world frame."""
    q = np.asarray(q, np.float64); N = len(q)
    pos, rot = np.asarray(FK_POS), np.asarray(FK_ROT)
    R = np.broadcast_to(np.asarray(FK_BASE_ROT), (N, 3, 3)).copy(); p = np.broadcast_to(np.asarray(FK_BASE_POS), (N, 3)).copy()
    org, ax = np.empty((N, 7, 3)), np.empty((N, 7, 3))
    for i in range(8):
        p = p + np.einsum("nij,j->ni", R, pos[i]); R = R @ rot[i]
        if i < 7:
            c, s = np.cos(q[:, i]), np.sin(q[:, i])
            Rz = np.zeros((N, 3, 3)); Rz[:, 0, 0] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 1, 1] = c; Rz[:, 2, 2] = 1
            org[:, i] = p; ax[:, i] = R[:, :, 2]; R = R @ Rz
    return p + np.einsum("nij,j->ni", R, np.asarray(TCP_IN_HAND)), R, org, ax


def jacobian(q):
    """[N, 6, 7] world TCP Jacobian (linear rows 0-2: axis_i x (tcp - origin_i); angular rows 3-5: axis_i)."""
    tcp, _, org, ax = fk(q)
    return np.concatenate([np.cross(ax, tcp[:, None] - org).transpose(0, 2, 1), ax.transpose(0, 2, 1)], 1)


def horizontal_error(obs):
    """e [N, 2] = [g0 - p0]_xy (metres)."""
    o = _f64(obs); tn = task_names(o)
    kp0 = np.array([PART_KP[t][0] for t in tn]); g0 = np.array([GOAL_KP[t][0] for t in tn])
    p0 = o[:, SL["part_p"]] + np.einsum("nij,nj->ni", quat_to_mat(o[:, SL["part_q"]]), kp0)
    return (g0 - p0)[:, :2]


def delta_a2_raw(obs):
    """A2's delta formula evaluated on every row (ignores the region)."""
    o = _f64(obs); e = horizontal_error(o); J = jacobian(o[:, SL["q"]])
    v = np.zeros((len(o), 6)); v[:, :2] = e
    Jp = np.transpose(J, (0, 2, 1)) @ np.linalg.inv(J @ np.transpose(J, (0, 2, 1)) + LAMBDA * np.eye(6))
    dq = K * np.einsum("nij,nj->ni", Jp, v)
    out = np.zeros((len(o), 8)); out[:, :7] = dq / SCALE
    return out


def delta(spec, obs):
    """Target change [N, 8] of test `spec` ("A1" | "A2"); 0 outside R."""
    o = _f64(obs); R = in_region(o); out = np.zeros((len(o), 8))
    if spec == "A1":
        out[R, A1_JOINT] = A1_DELTA
    elif spec == "A2":
        if R.any():
            out[R] = delta_a2_raw(o[R])
    else:
        raise ValueError(spec)
    return out


def target(spec, obs, a_old):
    """Desired action = a_old + delta(spec, obs)."""
    return np.asarray(a_old, np.float64) + delta(spec, obs)
