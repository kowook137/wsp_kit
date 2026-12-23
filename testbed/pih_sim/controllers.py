"""Reference controllers. Every controller is a pure function of the observation vector (plus fixed
model constants), so an MLP can in principle represent it exactly (affine part) or approximately (contact part).
"""
from __future__ import annotations
import dataclasses
import numpy as np

from .env import OBS_SLICES as S, PIHEnv
from .model import SimParams, make_model
from .kin import Kin

# joint-space PD gains (affine reference, design doc §2: u = Kp (q_ref - q) - Kd qd)
KP = np.array([400.0, 400.0, 300.0, 60.0, 60.0, 40.0])
KD = np.array([40.0, 40.0, 30.0, 4.0, 4.0, 2.5])


def affine_pd(obs: np.ndarray, kp=KP, kd=KD) -> np.ndarray:
    return kp * (obs[S["q_ref"]] - obs[S["q"]]) - kd * obs[S["qd"]]


def affine_pd_matrix(kp=KP, kd=KD, obs_dim=None):
    """The same law as an explicit affine map u = A obs + c (A: 6 x OBS_DIM)."""
    from .env import OBS_DIM
    A = np.zeros((6, OBS_DIM if obs_dim is None else obs_dim)); c = np.zeros(6)
    for j in range(6):
        A[j, S["q_ref"].start + j] = kp[j]
        A[j, S["q"].start + j] = -kp[j]
        A[j, S["qd"].start + j] = -kd[j]
    return A, c


@dataclasses.dataclass
class ContactGains:
    K_xy: float = 2500.0       # lateral stiffness to (belief + spiral) while searching [N/m]
    K_xy_in: float = 300.0     # lateral stiffness once inside the hole
    D_xy: float = 60.0         # [Ns/m]
    D_z: float = 800.0         # approach damping; contact force ~ D_z * v_app when blocked
    v_app: float = 0.006       # [m/s] slow approach speed near the surface -> ~5 N search force
    v_fast: float = 0.05       # [m/s] approach speed while > z_slow above the believed hole top
    z_slow: float = 0.004      # [m]
    F_ins: float = 12.0        # [N] push once inside
    k_f: float = 1.0           # force-limiting feedback gain on measured Fz above F_ref
    F_jam: float = 25.0        # [N] measured Fz above this -> lift
    F_lift: float = 8.0        # [N] lift force
    k_lat: float = 0.002       # lateral admittance on measured lateral force inside hole [m/N] (x K_xy_in)
    K_r: float = 30.0          # rotational stiffness [Nm/rad]
    D_r: float = 1.5
    k_m: float = 0.5           # rotational compliance on measured moments (inside hole)
    d_in: float = 0.002        # depth at which the peg counts as inside [m]
    D_null: float = 1.0        # joint damping [Nm s/rad]


class ScriptedContact:
    """Cartesian impedance + spiral search + force limiting + jam lift, mapped to torques by J(q)^T.

    Uses only obs channels: q, qd, tip_rel, rot_err, tip_vel, wrench, search. The tool frame (wrench) is
    rotated to world with the *nominal* tool orientation R_nom (constant), not the measured one.
    """

    def __init__(self, gains: ContactGains | None = None, sim: SimParams | None = None):
        self.g = gains or ContactGains()
        self.kin = Kin(make_model(sim or SimParams()), "tip")
        env = PIHEnv(); env._model(sim or SimParams()); env.kin = self.kin
        self.R_nom = env._R_nom()

    def wrench_world(self, obs):
        w = obs[S["wrench"]]
        return self.R_nom @ w[:3], self.R_nom @ w[3:]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        g = self.g
        q, qd = obs[S["q"]], obs[S["qd"]]
        e = obs[S["tip_rel"]]; re = obs[S["rot_err"]]; v = obs[S["tip_vel"]]
        sx, sy, tc = obs[S["search"]]
        Fw, Mw = self.wrench_world(obs)        # contact force on peg, world
        depth = -e[2]                          # believed depth below hole top
        inside = depth > g.d_in
        F_up = Fw[2]                           # environment pushing peg up (>0 in contact)
        F = np.zeros(3); M = np.zeros(3)
        if not inside:
            F[:2] = -g.K_xy * (e[:2] - np.array([sx, sy])) - g.D_xy * v[:2]
            vdes = g.v_fast if e[2] > g.z_slow else g.v_app
            F[2] = -g.D_z * (v[2] + vdes) + g.k_f * max(F_up - g.D_z * g.v_app, 0.0)
        else:
            F[:2] = -g.K_xy_in * (e[:2] - g.k_lat * Fw[:2]) - g.D_xy * v[:2]
            F[2] = -g.F_ins - g.D_z * v[2] + g.k_f * max(F_up - g.F_ins, 0.0)
            M = g.k_m * Mw
        if F_up > g.F_jam:
            F[2] = g.F_lift
        M = M + g.K_r * re - g.D_r * v[3:]
        J = self.kin.jac(q)
        return J.T @ np.concatenate([F, M]) - g.D_null * qd


class ReferencePolicy:
    """Mode-switched reference: affine PD in FREE, scripted contact in CONTACT."""

    def __init__(self, contact=None):
        self.contact = contact or ScriptedContact()

    def __call__(self, obs):
        return affine_pd(obs) if obs[S["mode"]][0] > 0.5 else self.contact(obs)
