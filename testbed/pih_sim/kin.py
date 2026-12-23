"""Kinematics helpers on a scratch MjData (never touches the simulation state)."""
from __future__ import annotations
import numpy as np
import mujoco

R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])   # tool z -> world -z, tool x -> world x


def rot_err(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Axis-angle vector (world frame) rotating R into R_des."""
    Re = R_des @ R.T
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Re.flatten())
    v = np.zeros(3); mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class Kin:
    def __init__(self, model: mujoco.MjModel, site: str = "tip"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        self.jacp = np.zeros((3, model.nv)); self.jacr = np.zeros((3, model.nv))

    def fk(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.sid].copy(), self.d.site_xmat[self.sid].reshape(3, 3).copy()

    def jac(self, q):
        self.d.qpos[:] = q
        mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.sid)
        return np.vstack([self.jacp, self.jacr]).copy()

    def ik(self, pos, R=R_DOWN, q0=None, iters=300, tol=1e-9, damp=1e-4):
        q = np.array(q0, float)
        lo, hi = self.m.jnt_range[:, 0], self.m.jnt_range[:, 1]
        for _ in range(iters):
            p, Rc = self.fk(q)
            e = np.concatenate([pos - p, rot_err(R, Rc)])
            if e @ e < tol:
                break
            J = self.jac(q)
            dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)
        return q, float(np.sqrt(e @ e))
