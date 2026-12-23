## The robot and the task
- 6-DOF arm (FR5), joint-torque control at 250 Hz, gravity compensated outside the policy. A cylindrical peg
  (radius 8 mm, length 60 mm) is rigidly mounted on the flange; a wrist force/torque sensor sits between flange and peg.
- Every episode starts from the same joint configuration (tool pointing straight down, ~15 cm above the table) with
  small random joint perturbations. The **policy alone** drives the arm for the whole episode: it moves the peg to the
  hole, descends, searches and inserts. Its actions are joint position targets; a fixed joint tracker on the robot
  (not part of the policy) converts them to torques every 4 ms.
- Hole: depth 25 mm in a block on the table. The cell's localisation system gives the robot a *belief* of the
  hole-top position (`hole_belief`, world frame).
- F/T sensor: tared; contact wrench on the peg in the tool frame (tool z points down along the peg; a surface pushing
  the peg up appears as **negative** wrench[2]).
- Operator labels: `success` (peg inserted and held), `timeout` (10 s), `abort_force` (safety filter: contact force
  too high), `abort_workspace` (tool left the allowed region around the hole).
- The policy was learned by imitation (plus corrections) from scripted demonstrations in the original cell. The
  demonstrations are the training dataset you get (`data/train`).
- The line reports that since a recent change on the cell the policy fails more often. Nobody knows why.

## Observation (33 channels, in this order)
| group | dim | meaning |
|---|---|---|
| q, qd | 6+6 | joint angle [rad], joint velocity [rad/s] |
| tip_pos | 3 | peg tip position [m], world frame |
| rot_err | 3 | tool orientation error vs straight down (axis-angle, world) [rad] |
| tip_vel | 6 | tip linear [m/s] + angular [rad/s] velocity, world |
| wrench | 6 | measured F/T: force [N] (tool frame), moment [Nm] about the flange |
| hole_belief | 3 | believed hole-top position [m], world frame |
World/tool axes (nominal orientation): tool x ~ world y, tool y ~ world x, tool z ~ -world z.
Action: 6 joint position targets [rad] (`q_target`), one per 4 ms step.
