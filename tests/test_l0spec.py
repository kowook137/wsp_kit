"""L0 specification module (testbed/assemble_nist/l0spec.py): region predicate, A1 / A2 deltas, kinematics."""
import numpy as np

from testbed.assemble_nist import l0spec as S


def _row(task="P8", dz=0.02, dxy=(0.005, 0.0), grip=-0.01, finger=(0.01, 0.01), part_off=(0.003, -0.002)):
    o = np.zeros((1, S.OBS_DIM)); c = np.array(S.GOAL_KP[task][1])
    q = np.array([0.0, 0.2, 0.0, -2.0, 0.0, 2.2, 0.785])
    o[0, S.SL["q"]] = q
    o[0, S.SL["tcp_p"]] = c + np.array([dxy[0], dxy[1], dz])
    o[0, S.SL["finger"]] = finger; o[0, S.SL["grip_cmd"]] = grip
    o[0, S.SL["part_p"]] = np.array(S.GOAL_KP[task][0]) + np.array([part_off[0], part_off[1], 0.03])
    o[0, S.SL["part_q"]] = [1, 0, 0, 0]; o[0, S.SL["task"]] = S.TASKS.index(task)
    return o


def test_region_predicate():
    assert S.in_region(_row())[0]
    assert not S.in_region(_row(grip=0.04))[0]                  # gripper open
    assert not S.in_region(_row(finger=(0.0395, 0.01)))[0]      # a finger at the open width
    assert not S.in_region(_row(dxy=(0.012, 0.012)))[0]         # 17 mm horizontally
    assert S.in_region(_row(dz=0.01001))[0] and S.in_region(_row(dz=0.03999))[0]
    assert not S.in_region(_row(dz=0.009))[0] and not S.in_region(_row(dz=0.041))[0]


def test_deltas():
    o = np.concatenate([_row(), _row(grip=0.04)])
    d1 = S.delta("A1", o)
    assert d1[0].tolist() == [0, 0, 0, 0, 0, 0, 0.3, 0] and not d1[1].any()
    d2 = S.delta("A2", o)
    assert not d2[1].any() and d2[0, 7] == 0
    # A2: the joint change moves the TCP by about k * e horizontally (damping is tiny)
    q = o[0, S.SL["q"]]; dq = d2[0, :7] * S.SCALE
    e = S.horizontal_error(o[:1])[0]; assert np.allclose(e, [-0.003, 0.002])
    dp = S.fk((q + 1e-3 * dq)[None])[0][0] - S.fk(q[None])[0][0]
    assert np.allclose(dp[:2] / 1e-3, S.K * e, rtol=0.02, atol=1e-6) and abs(dp[2] / 1e-3) < 1e-4


def test_jacobian_matches_finite_differences():
    q = np.array([[0.1, -0.3, 0.2, -2.1, 0.1, 1.9, 0.5]]); J = S.jacobian(q)[0]; h = 1e-6
    for i in range(7):
        dq = np.zeros(7); dq[i] = h
        p1, R1, _, _ = S.fk(q + dq); p0, R0, _, _ = S.fk(q - dq)
        assert np.allclose((p1 - p0)[0] / (2 * h), J[:3, i], atol=1e-6)
