"""MJCF builder: FR5 arm (converted from LG_peg_in_hole URDF) + rigid peg on flange + wrist F/T + ring hole.

All physics knobs that the failure harness touches (clearance, friction, contact stiffness, timestep)
are fields of SimParams and change the generated XML. Hole *pose* is set at reset via mocap-free
body pos edits (model.body_pos) so it does not need a rebuild.
"""
from __future__ import annotations
import dataclasses, math, pathlib, re
import mujoco

ASSET = pathlib.Path(__file__).resolve().parent / "assets" / "fr5"
JOINTS = ["j1", "j2", "j3", "j4", "j5", "j6"]
EFFORT = [150.0, 150.0, 150.0, 28.0, 28.0, 28.0]


@dataclasses.dataclass(frozen=True)
class SimParams:
    timestep: float = 1e-3          # physics step [s]
    peg_radius: float = 0.008       # [m]
    peg_len: float = 0.06
    peg_mass: float = 0.1
    clearance: float = 0.6e-3       # diametric hole clearance [m]
    hole_depth: float = 0.025
    chamfer: float = 0.0            # (unused placeholder, 0 = sharp edge)
    friction: float = 0.3           # sliding friction peg/hole
    solref_tc: float = 0.010        # contact time constant [s] (smaller = stiffer)
    solref_dr: float = 1.0          # damping ratio
    n_seg: int = 32                 # ring segments
    armature: tuple = (0.1, 0.1, 0.1, 0.05, 0.05, 0.05)
    joint_damping: float = 0.5
    flange_d6: float = 0.100        # FR5 d6 (wrist3 origin -> flange)

    def key(self):
        return dataclasses.astuple(self)


def _arm_body_xml(p: SimParams) -> tuple[str, str]:
    raw = (ASSET / "fr5_raw.xml").read_text()
    assets = re.search(r"<asset>(.*?)</asset>", raw, re.S).group(1)
    body = re.search(r"<worldbody>(.*)</worldbody>", raw, re.S).group(1)
    # arm geoms: visual only (arm-environment collisions are out of scope; peg/hole only)
    body = body.replace('type="mesh" rgba', 'type="mesh" contype="0" conaffinity="0" group="1" density="0" rgba')
    body = re.sub(r'<geom ([^>]*?)contype="0" conaffinity="0" group="1" density="0" ([^>]*?)contype="0" conaffinity="0" group="1" density="0"',
                  r'<geom \1contype="0" conaffinity="0" group="1" density="0" \2', body)
    body = re.sub(r'<body name="(\w+)"', r'<body name="\1" gravcomp="1"', body)
    for i, j in enumerate(JOINTS):
        body = body.replace(f'<joint name="{j}"', f'<joint name="{j}" armature="{p.armature[i]}" damping="{p.joint_damping}"')
    # tool: F/T site at flange, peg body below it (peg axis = flange +z)
    tool = f"""
                  <body name="peg" pos="0 0 {p.flange_d6}" gravcomp="1">
                    <site name="ft" pos="0 0 0" size="0.005" rgba="1 0 0 1"/>
                    <inertial pos="0 0 {p.peg_len/2}" mass="{p.peg_mass}" diaginertia="1e-4 1e-4 1e-5"/>
                    <geom name="peg" type="cylinder" size="{p.peg_radius} {p.peg_len/2}" pos="0 0 {p.peg_len/2}" rgba="0.8 0.5 0.1 1"
                          contype="1" conaffinity="1" condim="4" friction="{p.friction} 0.005 0.0001" priority="1"
                          solref="{p.solref_tc} {p.solref_dr}"/>
                    <site name="tip" pos="0 0 {p.peg_len}" size="0.003" rgba="0 1 0 1"/>
                  </body>"""
    # insert tool just before the closing tag of wrist3_link (the innermost body)
    idx = body.find('mesh="wrist3_link"/>', body.find('mesh="wrist3_link"/>') + 1)
    idx = body.find("\n", idx)
    body = body[:idx] + tool + body[idx:]
    return assets, body


def _hole_xml(p: SimParams) -> str:
    r_h = p.peg_radius + p.clearance / 2
    w = 0.04                                   # ring wall radial width
    n = p.n_seg
    half_t = (r_h + w) * math.tan(math.pi / n) * 1.02   # tangential half-length (slight overlap at outer edge)
    # inner face of each box at distance r_h from axis -> box center at r_h + w/2
    geoms = []
    for k in range(n):
        a = 2 * math.pi * k / n
        c = r_h + w / 2
        geoms.append(f'<geom name="ring{k}" type="box" size="{w/2} {half_t} {p.hole_depth/2}" '
                     f'pos="{c*math.cos(a):.6f} {c*math.sin(a):.6f} {-p.hole_depth/2}" euler="0 0 {a:.6f}" class="hole"/>')
    # bottom plate (hole floor)
    geoms.append(f'<geom name="hole_floor" type="box" size="0.06 0.06 0.005" pos="0 0 {-p.hole_depth-0.005}" class="hole"/>')
    return "\n".join(geoms)


def build_xml(p: SimParams) -> str:
    assets, arm = _arm_body_xml(p)
    acts = "\n".join(f'<motor name="m_{j}" joint="{j}" ctrlrange="{-e} {e}" ctrllimited="true"/>' for j, e in zip(JOINTS, EFFORT))
    return f"""<mujoco model="fr5_pih">
  <compiler angle="radian" meshdir="{ASSET/'meshes'}"/>
  <option timestep="{p.timestep}" integrator="implicitfast" cone="elliptic" impratio="1"/>
  <default>
    <default class="hole">
      <geom contype="1" conaffinity="1" condim="4" friction="{p.friction} 0.005 0.0001" rgba="0.3 0.4 0.7 1"
            solref="{p.solref_tc} {p.solref_dr}"/>
    </default>
  </default>
  <asset>{assets}</asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" contype="0" conaffinity="0" rgba="0.8 0.8 0.8 1"/>
    {arm}
    <body name="hole" pos="0.45 0 0.10">
      <site name="hole_top" pos="0 0 0" size="0.002" rgba="0 0 1 1"/>
      {_hole_xml(p)}
    </body>
  </worldbody>
  <actuator>{acts}</actuator>
  <sensor>
    <force name="ft_force" site="ft"/>
    <torque name="ft_torque" site="ft"/>
  </sensor>
</mujoco>"""


_CACHE: dict = {}


def make_model(p: SimParams) -> mujoco.MjModel:
    k = p.key()
    if k not in _CACHE:
        _CACHE[k] = mujoco.MjModel.from_xml_string(build_xml(p))
    return _CACHE[k]
