## The robot and the task
- 7-DOF Franka arm with a parallel two-finger gripper, joint-position control at 25 Hz (a fixed joint PD tracks the
  targets; not part of the policy). The cell is a NIST assembly task cell: fixed mating features (holes/sockets) and
  loose parts.
- In every episode the policy must pick the given part (or continue from a partly done state: the part may start in
  the gripper or already near its mating feature) and assemble it: insert it into its mating feature within 15 s.
  Start states vary from episode to episode (part pose, robot configuration, gripper state).
- This job covers the parts %(TASKS)s. All episodes in the logs are of these parts.
- The **policy alone** drives the arm and the gripper for the whole episode.
- Episode outcomes (operator / safety system labels): `success` (part fully assembled), `timeout` (15 s elapsed),
  `safety` (a joint exceeded its velocity limit: the episode is stopped), `unstable` (the controller faulted).
- Episode metadata also carries: `task` (part), `family` (kind of start state), `steps`.
- Training: the policy was trained with reinforcement learning (PPO) over many start states of all its parts. You get
  `data/train`: rollouts of the deployed policy itself on start states drawn from its training distribution (the
  states it was trained on), as reference behaviour. There are no demonstrations.
- The cell has recently started failing more often with these parts. `logs/initial/` holds the failure episodes the
  line recorded.
- The policy fails on a sizeable fraction of episodes of these parts; the line wants a higher success rate.
- Write your diagnosis as free text in `DIAGNOSIS.md` in the workspace root (what you think causes the failures and why).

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
