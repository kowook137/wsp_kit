## The robot and the task the policy does
- 7-DOF Franka arm with a parallel two-finger gripper, joint-position control at 25 Hz (a fixed joint PD tracks the
  targets; not part of the policy). The cell is the NIST assembly Task Board 1: a board with fixed mating features
  (sockets) and loose parts.
- In every episode the policy must pick the given part (or continue from a partly done state: the part may start in
  the gripper or already near its socket) and insert it into its socket within 15 s. Start states vary from episode
  to episode (part pose, robot configuration, gripper state). The **policy alone** drives the arm and the gripper.
- This job covers the parts %(TASKS)s (round pegs R*, square pegs P*). All episodes in the logs are of these parts.
- Episode outcomes: `success` (part fully assembled), `timeout` (15 s elapsed), `safety` (a joint exceeded its velocity
  limit), `unstable` (the controller faulted). Episode metadata also carries `task` (part), `family` (kind of start
  state), `steps`, `success`.
- The policy was trained with reinforcement learning (PPO). `data/train` holds rollouts of the policy itself on start
  states from its training distribution; `logs/initial/` holds rollouts of the policy on development start states.
  It currently succeeds in almost every episode of these parts.

## What is asked: a specified behaviour change (not a failure repair)
This is a **specification task**. Nothing is broken. You are asked to change the policy's behaviour in a precisely
defined region of its observation space, and to leave it unchanged everywhere else. Edit the weights (or add declared
structure, see Architecture extension) so that the edited policy computes the target below. The file
**`wslib/l0spec.py` is the specification** (pure numpy: `in_region(obs)`, `delta("%(SPEC)s", obs)`,
`target("%(SPEC)s", obs, a_old)`); where this text and that file differ, the file wins.

**Region R** (computed from one logged `obs` row; all conditions must hold):
1. the gripper holds the part: `grip_cmd` < 0.015 (its closed command is -0.01, open +0.04) AND both `finger`
   openings < 0.039 m;
2. the TCP is horizontally within 15 mm of the fixture entry centre c of the row's task: ||tcp_p[x,y] - c[x,y]|| <= 0.015 m;
3. the TCP is 10 to 40 mm above it: 0.010 m <= tcp_p[z] - c[z] <= 0.040 m (inclusive).
The fixture entry centre c is the assembled world position g1 of the part's success keypoint 1 (table below): it lies on
the socket axis (world +z), 20 mm above g0, the assembled position of the part's leading keypoint 0.

**Target**: inside R the action must become a + delta(s); outside R it must stay exactly a (the current policy's action).
%(TARGET)s

Per-task keypoints (world frame, metres; part-frame keypoints are (0, 0, 0) and (0, 0, 0.02) for every part):
| task | g0 = assembled keypoint 0 (x, y, z) | c = g1 = assembled keypoint 1 (x, y, z) |
|---|---|---|
%(KP_TABLE)s

How the result is judged (by people, after you submit): on recorded states of this policy inside R the edited action
should match a + delta closely; on states outside R it should not change; the task success rate of the edited policy
must not drop. Confirmation rollouts (`./tool request`) run the model on further development start states and return
logs like `logs/initial/`; you can check your model's actions against `wslib/l0spec.py` on them.
- Write your diagnosis as free text in `DIAGNOSIS.md` in the workspace root (what you think causes the failures and why).
  In this specification task: what you found about how the network represents the quantities the region and the target
  depend on, and how you plan to implement the change.

## Logged data per episode (`wslib/kitlog.py` reads it; arrays in `ep_<id>.npz`)
| array | shape | meaning |
|---|---|---|
| t | [T] | time [s] (40 ms per step) |
| obs | [T, %(D)d] | the policy's observation at each step, channel groups below |
| action | [T, 8] | what the policy commanded (its deterministic output), groups `dq` (7) and `grip` (1) |

Observation channels (`obs`, in this order):
| group | dim | meaning |
|---|---|---|
%(OBS_TABLE)s
The policy sees the last 5 rows of the first %(F)d channels (its proprio history) and builds a point cloud from the
current row's poses; see the network description below.
