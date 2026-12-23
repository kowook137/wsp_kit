"""One-time conversion: FR5 URDF (arm chain only, mobile base dropped) -> raw MJCF body tree.
Output assets/fr5/fr5_raw.xml is then wrapped by wap/model.py (actuators, peg, sensors, hole)."""
import re, pathlib, mujoco
here = pathlib.Path(__file__).parent / "fr5"
u = (here / "FR5MB_LG.urdf").read_text()
u = u.replace("package://lg_peg_in_hole_description/meshes/fairino5_v6/", "")
# drop world + mobile base: make base_link the root
u = re.sub(r'<link\s+name="world"\s*/>', "", u)
u = re.sub(r'<joint\s+name="world_joint".*?</joint>', "", u, flags=re.S)
u = re.sub(r'<link\s+name="mobile_base_link">.*?</link>', "", u, flags=re.S)
u = re.sub(r'<joint\s+name="base_mount_joint".*?</joint>', "", u, flags=re.S)
u = u.replace("<robot\n  name=\"FR5MB_LG\">", '<robot name="fr5">\n<mujoco><compiler meshdir="meshes" balanceinertia="true" discardvisual="false" fusestatic="false"/></mujoco>')
tmp = here / "_tmp.urdf"; tmp.write_text(u)
m = mujoco.MjModel.from_xml_path(str(tmp))
mujoco.mj_saveLastXML(str(here / "fr5_raw.xml"), m)
tmp.unlink()
print("nq", m.nq, "nbody", m.nbody, [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)])
