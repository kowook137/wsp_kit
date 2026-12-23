## The robot and the task
- 6-DOF arm (FR5), joint-torque control at 250 Hz, gravity compensated outside the policy. A cylindrical peg
  (radius 8 mm, length 60 mm) is rigidly mounted on the flange; a wrist force/torque sensor sits between flange and peg.
- Every episode starts from the same joint configuration (tool pointing straight down, ~15 cm above the table) with
  small random joint perturbations. The **policy alone** drives the arm for the whole episode: it moves the peg to the
  hole, descends, searches and inserts. Its actions are joint position targets; a fixed joint tracker on the robot
  (not part of the policy) converts them to torques every 4 ms.
- Hole: depth 25 mm, diametric clearance 2 mm, in a block on the table. The block is placed by hand: its position
  varies from episode to episode within about +-1 cm in x and y. There is no localisation system: the policy sees the
  hole only through its two cameras.
- Cameras: `scene` is fixed on the cell and looks at the work area from the side and above; `wrist` moves with the tool
  and looks down past the peg. Both give 120x160 RGB frames to the policy (captured once per planning step).
- F/T sensor: tared; contact wrench on the peg in the tool frame (tool z points down along the peg; a surface pushing
  the peg up appears as **negative** wrench[2]).
- Operator labels: `success` (peg inserted and held), `timeout` (10 s), `abort_force` (safety filter: contact force
  too high), `abort_workspace` (tool left the allowed region around the hole).
- Training: the policy was learned by imitation from demonstrations of an expert controller in this same cell, followed
  by several rounds of on-policy corrections. You get the 20 original demonstrations (`data/train`, with the camera
  frames re-captured at every 8th step); the correction data is not available.
- Nothing is known to have changed in the cell. The policy simply fails in a sizeable fraction of episodes, and the
  line wants a higher success rate without collecting new demonstrations.

## Logged data per episode (`wslib/kitlog.py` reads it; arrays in `ep_<id>.npz`)
| array | shape | meaning |
|---|---|---|
| t | [T] | time [s] (4 ms per step) |
| obs | [T, 27] | the policy's state input, channel groups below |
| action | [T, 6] | joint position targets the policy commanded [rad] (`q_target`) |
| img_scene, img_wrist | [K, 120, 160, 3] uint8 | the camera frames exactly as the policy saw them |
| img_step | [K] | step index of each frame (the policy plans at steps 0, 8, 16, ... and uses that step's frames) |

State channels (`obs`, in this order):
| group | dim | meaning |
|---|---|---|
| q, qd | 6+6 | joint angle [rad], joint velocity [rad/s] |
| rot_err | 3 | tool orientation error vs straight down (axis-angle, world) [rad] |
| tip_vel | 6 | tip linear [m/s] + angular [rad/s] velocity, world |
| wrench | 6 | measured F/T: force [N] (tool frame), moment [Nm] about the flange |
World/tool axes (nominal orientation): tool x ~ world y, tool y ~ world x, tool z ~ -world z.
`./tool frames <batch> <episode id>` writes a contact sheet of an episode's camera frames that you can open.
