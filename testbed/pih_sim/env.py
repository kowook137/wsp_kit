"""FR5 peg-in-hole environment (MuJoCo, torque control, deterministic per EpisodeSpec).

Policy interface
  obs  : flat float vector, channel layout OBS_NAMES (named, documented, see OBS_SLICES)
  act  : 6 joint torques [Nm]  -> passed through SafetyFilter (outside the policy)
Mode / termination are provided by the environment (design doc §2, first PoC):
  mode FREE    : track the joint-space reference q_ref(t) (min-jerk from q0 to q_pre)
  mode CONTACT : entered once |q - q_pre| small and slow (or T_free_max); insertion policy runs
Gravity is compensated by MuJoCo gravcomp (passive force, outside the policy).
"""
from __future__ import annotations
import copy, dataclasses
import numpy as np
import mujoco

from .model import SimParams, make_model, EFFORT
from .kin import Kin, rot_err

HOLE_NOMINAL = np.array([-0.45, -0.10, 0.10])
Q_PRE_SEED = np.array([-0.005, -1.445, 2.176, -2.302, -1.571, 0.0])
PRE_HEIGHT = 0.03            # tip height above hole top at pre-insertion pose [m]

OBS_LAYOUT = [  # (name, dim)
    ("q", 6), ("qd", 6), ("q_ref", 6),
    ("tip_rel", 3),      # tip pos - believed hole top (world axes) [m]
    ("rot_err", 3),      # axis-angle tool->nominal tool orientation (world) [rad]
    ("tip_vel", 6),      # tip linear [m/s] + angular [rad/s] velocity (world)
    ("wrench", 6),       # contact wrench on peg, tool frame (F [N], M [Nm] about flange); tared, +bias+noise
    ("mode", 2),         # one-hot FREE, CONTACT
    ("search", 3),       # spiral search offset xy [m] (world) + contact-mode clock [s]
]
OBS_SLICES = {}
_i = 0
for _n, _k in OBS_LAYOUT:
    OBS_SLICES[_n] = slice(_i, _i + _k); _i += _k
OBS_DIM = _i
OBS_NAMES = [f"{n}[{j}]" for n, k in OBS_LAYOUT for j in range(k)]


@dataclasses.dataclass
class EpisodeSpec:
    hole_pos: np.ndarray                    # true hole-top position (world)
    belief_offset: np.ndarray               # believed - true hole position [m]
    q0: np.ndarray                          # initial joint config
    sim: SimParams = SimParams()
    wrench_bias: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(6))
    wrench_noise: float = 0.05              # std of F channels [N]; M channels get 0.1x [Nm]
    noise_seed: int = 0
    tags: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class EnvConfig:
    control_dt: float = 0.004       # policy period [s] (250 Hz)
    T_free: float = 1.5             # min-jerk duration q0 -> q_pre
    T_free_max: float = 2.5         # force switch to CONTACT
    T_max: float = 10.0             # episode timeout
    switch_tol_q: float = 0.01      # [rad] |q - q_pre|_inf
    switch_tol_qd: float = 0.05     # [rad/s]
    success_depth_frac: float = 0.8 # insertion depth >= frac*hole_depth
    success_hold: float = 0.1       # [s] must hold success condition
    F_safety: float = 60.0          # |F| abort threshold [N] (safety filter)
    F_success_max: float = 30.0     # |F| must be below this while holding success
    workspace_r: float = 0.08       # tip must stay within this distance of the hole (CONTACT mode)
    spiral_pitch: float = 0.4e-3    # [m/turn]
    spiral_speed: float = 4e-3      # [m/s] tangential
    spiral_rmax: float = 2.5e-3     # restart radius
    spiral_delay: float = 1.0       # [s] after CONTACT start (~ nominal approach time to the surface)
    append_belief: bool = False     # experiment C: obs gets the believed hole position (world, 3) appended after the 41 channels


def spiral(t: float, cfg: EnvConfig) -> np.ndarray:
    """Archimedean spiral with ~constant linear speed; restarts at rmax. Deterministic in t."""
    t = max(0.0, t - cfg.spiral_delay)
    a = cfg.spiral_pitch / (2 * np.pi)
    # arc length s ~ a/2 * th^2 -> th = sqrt(2 s / a)
    s_max = 0.5 * a * (cfg.spiral_rmax / a) ** 2
    s = (cfg.spiral_speed * t) % s_max
    th = np.sqrt(2 * s / a)
    return np.array([a * th * np.cos(th), a * th * np.sin(th)])


class SafetyFilter:
    """Independent of the policy: torque saturation, joint-limit guard, force/workspace/timeout aborts."""

    def __init__(self, model, cfg: EnvConfig):
        self.lim = np.array(EFFORT)
        self.lo = model.jnt_range[:, 0] + 0.05
        self.hi = model.jnt_range[:, 1] - 0.05
        self.cfg = cfg

    def torque(self, tau, q, qd):
        tau = np.clip(np.nan_to_num(tau, nan=0.0, posinf=0.0, neginf=0.0), -self.lim, self.lim)
        # joint-limit guard: replace torque by a stiff restoring law beyond soft limits
        over = q > self.hi; under = q < self.lo
        tau = np.where(over, -200 * (q - self.hi) - 20 * qd, tau)
        tau = np.where(under, -200 * (q - self.lo) - 20 * qd, tau)
        return np.clip(tau, -self.lim, self.lim), bool(over.any() or under.any())


class PIHEnv:
    def __init__(self, cfg: EnvConfig | None = None):
        self.cfg = cfg or EnvConfig()
        self._models: dict = {}
        self.spec = None

    # ------------------------------------------------------------------ setup
    def _model(self, sim: SimParams):
        k = sim.key()
        if k not in self._models:
            m = copy.copy(make_model(sim))
            self._models[k] = (m, mujoco.MjData(m), Kin(m, "tip"))
        return self._models[k]

    def reset(self, spec: EpisodeSpec):
        self.spec = spec
        self.m, self.d, self.kin = self._model(spec.sim)
        m, d = self.m, self.d
        self.n_sub = max(1, int(round(self.cfg.control_dt / m.opt.timestep)))
        hid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hole")
        m.body_pos[hid] = spec.hole_pos
        self.peg_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "peg")
        self.peg_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "peg")
        self.sid_tip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip")
        self.sid_ft = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ft")
        mujoco.mj_resetData(m, d)
        d.qpos[:] = spec.q0
        mujoco.mj_forward(m, d)
        self.safety = SafetyFilter(m, self.cfg)
        self.belief = spec.hole_pos + spec.belief_offset
        # nominal tool orientation: tool z down, j6 ~ 0 (fixed for all episodes)
        self.R_nom = self._R_nom()
        self.q_pre, ik_err = self.kin.ik(self.belief + np.array([0, 0, PRE_HEIGHT]), self.R_nom, q0=Q_PRE_SEED)
        if ik_err >= 1e-5:      # far holes (experiment C): refine with a tighter stop (ik tol 1e-9 on e.e allows |e| up to 3e-5 > this 1e-5 assert); first attempt unchanged
            self.q_pre, ik_err = self.kin.ik(self.belief + np.array([0, 0, PRE_HEIGHT]), self.R_nom, q0=self.q_pre, iters=1000, tol=1e-14)
        assert ik_err < 1e-5, ik_err
        self.q0 = spec.q0.copy()
        self.rng = np.random.default_rng(spec.noise_seed)
        self.t = 0.0; self.mode = 0; self.t_contact0 = None
        self.hold = 0.0; self.done = False; self.outcome = None
        self.tau_prev = np.zeros(6)
        self.log = {k: [] for k in ["t", "q", "qd", "tau", "tau_cmd", "tip", "wrench_true", "wrench_obs",
                                     "mode", "depth", "n_con", "Fmax_step", "Fmean_step", "lat_err", "tip_rel", "obs"]}
        self.events = []
        return self.obs()

    _R_NOM = None

    def _R_nom(self):
        if PIHEnv._R_NOM is None:
            k = self.kin
            q, _ = k.ik(HOLE_NOMINAL + np.array([0, 0, PRE_HEIGHT]), np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]]),
                        q0=Q_PRE_SEED)
            q[5] = 0.0
            PIHEnv._R_NOM = k.fk(q)[1]
        return PIHEnv._R_NOM

    # ------------------------------------------------------------- reference
    def q_ref(self, t=None):
        t = self.t if t is None else t
        s = np.clip(t / self.cfg.T_free, 0.0, 1.0)
        h = 10 * s**3 - 15 * s**4 + 6 * s**5
        return self.q0 + h * (self.q_pre - self.q0)

    # ---------------------------------------------------------------- sensing
    def wrench_true(self):
        """Contact wrench on the peg in tool (ft-site) frame, from the F/T sensor minus the peg's static load."""
        m, d = self.m, self.d
        raw = d.sensordata[:6].copy()                       # force/torque exerted by wrist on peg
        R = d.site_xmat[self.sid_ft].reshape(3, 3)
        g = R.T @ np.array([0, 0, -9.81 * m.body_mass[self.peg_bid]])
        com = np.array([0, 0, self.spec.sim.peg_len / 2])
        return np.concatenate([-raw[:3] - g, -raw[3:] - np.cross(com, g)])

    def contact_force_world(self):
        """Ground truth: total contact force on the peg (world) and contact count."""
        m, d = self.m, self.d
        F = np.zeros(3); n = 0; f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.peg_gid or c.geom2 == self.peg_gid:
                mujoco.mj_contactForce(m, d, i, f6)
                fw = c.frame.reshape(3, 3).T @ f6[:3]          # force on geom2 from geom1, world
                F += fw if c.geom2 == self.peg_gid else -fw
                n += 1
        return F, n

    def tip(self):
        return self.d.site_xpos[self.sid_tip].copy(), self.d.site_xmat[self.sid_tip].reshape(3, 3).copy()

    def depth(self):
        return float(self.spec.hole_pos[2] - self.tip()[0][2])

    def obs(self):
        d = self.d
        p, R = self.tip()
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_SITE, self.sid_tip, vel, 0)   # [ang, lin] world
        w = self.wrench_true() + self.spec.wrench_bias
        nz = self.rng.standard_normal(6) * self.spec.wrench_noise * np.array([1, 1, 1, .1, .1, .1])
        self._w_obs = w + nz
        tc = 0.0 if self.t_contact0 is None else self.t - self.t_contact0
        sp = spiral(tc, self.cfg) if self.mode == 1 else np.zeros(2)
        parts = dict(q=d.qpos.copy(), qd=d.qvel.copy(), q_ref=self.q_ref(), tip_rel=p - self.belief,
                     rot_err=rot_err(self.R_nom, R), tip_vel=np.concatenate([vel[3:], vel[:3]]),
                     wrench=self._w_obs, mode=np.eye(2)[self.mode], search=np.array([sp[0], sp[1], tc]))
        o = np.concatenate([parts[n] for n, _ in OBS_LAYOUT])
        return np.concatenate([o, self.belief]) if self.cfg.append_belief else o

    # ------------------------------------------------------------------- step
    def step(self, tau_cmd):
        cfg, m, d = self.cfg, self.m, self.d
        tau, guard = self.safety.torque(np.asarray(tau_cmd, float), d.qpos, d.qvel)
        if guard:
            self.events.append((self.t, "joint_limit_guard"))
        Fmax = 0.0; Fsum = 0.0
        for _ in range(self.n_sub):
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            F, n = self.contact_force_world()
            fn = float(np.linalg.norm(F)); Fmax = max(Fmax, fn); Fsum += fn
        Fmean = Fsum / self.n_sub
        self.t += self.n_sub * m.opt.timestep
        self.tau_prev = tau
        # ---- mode switching (external rule)
        if self.mode == 0:
            near = np.abs(d.qpos - self.q_pre).max() < cfg.switch_tol_q and np.abs(d.qvel).max() < cfg.switch_tol_qd
            if (self.t >= cfg.T_free and near) or self.t >= cfg.T_free_max:
                self.mode = 1; self.t_contact0 = self.t
                self.events.append((self.t, "switch_contact" if near else "switch_contact_forced"))
        # ---- logging
        p, _ = self.tip()
        F, n = self.contact_force_world()
        dep = self.depth()
        lat = float(np.linalg.norm((p - self.spec.hole_pos)[:2]))
        L = self.log
        L["t"].append(self.t); L["q"].append(d.qpos.copy()); L["qd"].append(d.qvel.copy())
        L["tau"].append(tau.copy()); L["tau_cmd"].append(np.asarray(tau_cmd, float).copy()); L["tip"].append(p)
        L["wrench_true"].append(self.wrench_true()); L["mode"].append(self.mode); L["depth"].append(dep)
        L["tip_rel"].append(p - self.belief); L["n_con"].append(n); L["Fmax_step"].append(Fmax); L["Fmean_step"].append(Fmean); L["lat_err"].append(lat)
        # ---- termination (safety + success)
        hd = self.spec.sim.hole_depth
        if Fmean > cfg.F_safety:     # control-period average (single-substep impact spikes are logged, not aborted)
            return self._end("abort_force")
        if self.mode == 1 and np.linalg.norm(p - self.spec.hole_pos) > cfg.workspace_r:
            return self._end("abort_workspace")
        ok = self.mode == 1 and dep >= cfg.success_depth_frac * hd and lat < 2e-3 and Fmean < cfg.F_success_max
        self.hold = self.hold + self.n_sub * m.opt.timestep if ok else 0.0
        if self.hold >= cfg.success_hold - 1e-9:
            return self._end("success")
        if self.t >= cfg.T_max - 1e-9:
            return self._end("timeout")
        o = self.obs()
        L["wrench_obs"].append(self._w_obs.copy()); L["obs"].append(o)
        return o, False

    def _end(self, outcome):
        self.done = True; self.outcome = outcome
        self.events.append((self.t, outcome))
        o = self.obs(); self.log["wrench_obs"].append(self._w_obs.copy()); self.log["obs"].append(o)
        return o, True

    def summary(self):
        L = self.log
        dep = np.array(L["depth"]); md = np.array(L["mode"]); Fm = np.array(L["Fmax_step"])
        hd = self.spec.sim.hole_depth
        c = md == 1
        return dict(outcome=self.outcome, success=self.outcome == "success", T=self.t,
                    depth_final=float(dep[-1]), depth_max=float(dep.max()), depth_frac=float(min(dep.max(), hd) / hd),
                    F_max=float(Fm.max()) if len(Fm) else 0.0,
                    F_max_contact=float(Fm[c].max()) if c.any() else 0.0,
                    lat_err_final=float(L["lat_err"][-1]),
                    t_switch=next((t for t, e in self.events if e.startswith("switch")), None),
                    track_err_free=float(np.abs(np.array(L["q"])[~c] - np.array([self.q_ref(t) for t in np.array(L["t"])[~c]])).max()) if (~c).any() else 0.0,
                    events=[e for _, e in self.events], **self._contact_quality(c, dep, Fm))

    SPIKE_N = 20.0      # A1 contact-quality: a spike = rising edge of the per-step max contact force above this [N]

    def _contact_quality(self, c, dep, Fm):
        """A1 contact-quality metrics (log-derived, no effect on dynamics)."""
        if not c.any():
            return dict(n_spikes=0, F_lat_search=0.0, F_mean_contact=0.0, T_insert=None)
        Fc = Fm[c]; above = Fc > self.SPIKE_N
        n_sp = int(above[0]) + int((above[1:] & ~above[:-1]).sum())
        W = np.array(self.log["wrench_true"])[c]; touch = np.array(self.log["Fmean_step"])[c] > 0.2
        surf = touch & (dep[c] < 1e-3)                     # touching, not yet inside the hole (search phase)
        t_sw = next((t for t, e in self.events if e.startswith("switch")), None)
        return dict(n_spikes=n_sp, F_lat_search=float(np.linalg.norm(W[surf, :2], axis=1).mean()) if surf.any() else 0.0,
                    F_mean_contact=float(np.array(self.log["Fmean_step"])[c][touch].mean()) if touch.any() else 0.0,
                    T_insert=float(self.t - t_sw) if (self.outcome == "success" and t_sw is not None) else None)
