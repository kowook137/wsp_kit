## The robot and the task
- 7-DOF Franka arm with a parallel two-finger gripper, joint-position control at 25 Hz (a fixed joint PD tracks the
  targets; not part of the policy). The cell is a NIST assembly task cell: fixed sockets and loose pegs / rods
  (types R4, R8, R12, R16 round, P4, P8, P12, P16 square).
- In every episode there are **2 or 3 parts** in the cell, each with its own socket. The episode succeeds when all of
  them are inserted at the same time. The time limit is 15 s per part (30 s or 45 s). Start states vary: parts lying
  loose, one part already in the gripper, or some parts already inserted.
- The policy alone drives the arm and the gripper for the whole episode.
- **Symptom: with several parts in the cell, the policy assembles nothing.** The line wants it to complete the
  multi-part episodes.
- Episode outcomes: `success` (all parts inserted), `timeout`, `safety` (a joint exceeded its velocity limit).
  Episode metadata: `layout_id` (which set of parts and sockets), `k` (number of parts), `start_kind` (loose / held /
  assembled start), `steps`, `outcome`, `success`.
- %(SCOPE)s
- Retention requirement: when only one slot of the observation is occupied, the policy must keep acting like the
  single-part reference policy (`./tool slotcheck <model>` reports the difference on logged states).
- Write your diagnosis as free text in `DIAGNOSIS.md` in the workspace root (what you think causes the failures and why).
%(PREVIOUS)s
## Logged data
`logs/initial/` (and every confirmation batch): rollouts of the current policy in the multi-part cell.
| array | shape | meaning |
|---|---|---|
| t | [T] | time [s] (40 ms per step) |
| obs | [T, 75] | the policy's observation at each step, channel groups below |
| action | [T, 8] | what the policy commanded (its deterministic output), groups `dq` (7) and `grip` (1) |

Observation channels (`obs`, in this order):
| group | dim | meaning |
|---|---|---|
%(OBS_TABLE)s
The policy sees the last 5 rows of the first 39 channels (its proprio history) and builds one point-cloud token per
occupied slot from the current row (see the network description below).

`data/train/` (reference rollouts): %(TRAIN)s
