# WSP know-how: PIH (wap_pih) + BPP (bpp_wsp)

Source paths are relative to `/home/wook/Airlab/weight_as_policy/`. Lessons already covered by the 10 approved KB entries and RECIPE_v0_2.md are left out unless the source adds something. **[NEG]** marks a negative result.

## 1. Choosing the target and the problem

- Pick a target that can actually improve. On BPP the policy was PPO-saturated, and Claude alone, Astra alone and an LLM-GA (2 agents, 29 commits, about $70) all failed to improve it significantly: edits changed behaviour, but every change made it worse. **[NEG]** `wap_pih/BRIEF.md:14`
- For research runs, use failures injected with a known cause (pose offset, friction, wrench bias, clearance) so that headroom and a correct answer both exist. `wap_pih/BRIEF.md:14`
- Before any repair, check that an oracle repair exists. Known-cause one-tensor edits of `layers.0.bias` recovered wrench_bias/2 from 0.38 to 0.91 and pose_offset/2 from 0.05 to 0.85, which shows the targets are answerable. `wap_pih/notes.md:103`, `wap_pih/STATUS.md:18`
- Gate the repair on a working baseline. C step 1 was stopped because BC-only r1 success was 0.25/0.11 (ODE) and 0 (ACT), below the 0.7 gate. Failures inside the training region are not a generalisation problem. `wap_pih/STATUS.md:103`, `wap_pih/BRIEF.md:287`
- The experiment needs a real out-of-region failure. After BC+DAgger, ODE r1 was 0.90–0.93 while r5 was 0.09–0.11 and r10 was 0.000, which left room to repair. `wap_pih/STATUS.md:111`
- If a scripted planner drives part of the task (for example the approach), it can solve the generalisation for free. The policy must run the whole task, and hole-relative inputs (`tip_rel`, `q_ref`, `search`, `mode`) must be removed. `wap_pih/BRIEF.md:244`, `wap_pih/BRIEF.md:247`, `wap_pih/notes.md:202`
- Pick the repair base by a rule fixed in advance, such as the median-success seed or the last DAgger round, and never take the max. All rounds fell within ~2 SE of each other, so taking the best would be selection on noise. `wap_pih/notes.md:52`, `wap_pih/notes.md:225`, `wap_pih/STATUS.md:118`

## 2. Diagnosis

- Before the first patch, write a cause hypothesis and the evidence for it. It gets graded against the true cause. `wap_pih/BRIEF.md:88`
- Pose offset is easily misread as friction: a misaligned peg riding the rim gives a lateral/normal force ratio of about 0.78. This happened in both the MLP and ODE rounds (pre-patch diagnosis 2/3, final 3/3). `wap_pih/notes.md:121`, `wap_pih/STATUS.md:82`
- From a single passive episode, pose offset cannot be told apart from tight clearance: both touch at the believed surface height, track normally and never enter. Wrench bias is separable through a free-space tare check (accuracy 1.00). `wap_pih/notes.md:92`
- A batch test helps: the mean final tip position of successful episodes relative to the belief shows a systematic offset (11/15 conditions correct). The estimate is biased toward 0 by selection (true (1.2, −0.9) mm, estimated (0.21, −0.29) mm), so its direction is right and its magnitude is not. `wap_pih/notes.md:97`
- Friction mainly hurts the surface search, not the insertion. Stick-slip drops surface speed to 0.08–0.4 mm/s from ~1 mm/s. `wap_pih/notes.md:89`
- Severe wrench bias (−12 N) makes the policy believe it is already pressing > 25 N, so it lifts and never touches (F_max 0). There is a cliff between −6 N and −8/−9 N. `wap_pih/notes.md:90`
- Check whether the found fault actually limits this base. The ODE wrench agent found the exact −8 N bias, showed that ODE is bias-robust, and repaired a press/stall instead. `wap_pih/STATUS.md:83`
- A model's normaliser leaks the training range. The C2 agent read the hole-position training range from `normalizer input_stats`. Strip `input_stats` from the workspace state_dict and the TASK text; scale/offset can stay. `wap_pih/notes.md:292`, `wap_pih/BRIEF.md:310`
- With `input_stats` stripped, the C10 agents still diagnosed the position-range problem, and their repairs succeeded (see §6). `wap_pih/BRIEF.md:329`, `wap_pih/STATUS.md:133`
- In §13 (3 failures, no successes), the ACT agent named a near-hole "lunge" (+15..40 mm x in one chunk when qd ~ 0) as the failure mechanism. `wap_pih/STATUS.md:188`
- Stopping without a fix can be the right call. The image-ODE agent found overfitting to the 20 demo hole positions (snaps to demo endpoints 2–13 mm off) and no consistent shape-fixed injection, so it submitted the base and asked for more demos or augmentation ($4.09, 0 episodes). `wap_pih/STATUS.md:191`
- Under-sampled demos create failure modes of their own. The 2 mm demos are almost contact-free (max |F| 0.6–3 N in 29/30), so BC never sees force corrections, and once the policy touches the surface it keeps pressing until a force abort. `wap_pih/notes.md:239`, `wap_pih/notes.md:251`
- A single unusual demo can skew everything. One press-and-search demo in n30 widened the 'limits' range for Fz from 2.3 to 28.9 N, about 12× compression of normal contact forces, and is the top-ranked (untested) cause of ACT n30 < n20. `wap_pih/notes.md:242`
- Open-loop checks on demo states expose execution bugs. ACT targets were ~0.01 rad off (ODE 2–10e-4) and it commanded 0.011 rad away from q at rest, so in closed loop it accelerates and dives. `wap_pih/notes.md:264`
- (BPP) First find what explains the variance in the metric. Utilization variance was the open space left at termination (corr −0.92), not trapped volume (corr −0.04). `bpp_wsp/notes.md:55`
- (BPP) Check whether "bad-looking" decisions are deliberate. Big-gap choices had median logit margins of 14 over the best gap-free option, and 43% of Pareto-dominated choices were rated better than the dominating alternatives by the critic. The heuristics, not the policy, were missing strategy. `bpp_wsp/notes.md:62`, `bpp_wsp/notes.md:96`
- (BPP) Localize what the head reads with within-state variance analysis. 99.1% of fc3 variance lay on one "quality" direction, and z, max-height and x+y had their own directions orthogonal to it. These are the editable axes. `bpp_wsp/notes.md:66`, `bpp_wsp/notes.md:68`
- (BPP) A feature that no layer decodes (gap ≤ 0.34 everywhere) cannot be amplified by an edit. It would have to be built. `bpp_wsp/notes.md:98`
- (BPP) A last-decision counterfactual via env replay, without the network, bounds what a fix could gain. Only 10.6% of episodes could have placed the episode-ending box. `bpp_wsp/notes.md:65`

## 3. Edit design

- Writing a known affine controller into ReLU MLP weights is exact. Use ReLU(y)−ReLU(−y)=y unit pairs and fold the input normalisation into W0/b0 (E_affine 4e-27 f64, max error 1.2e-4 Nm f32). `wap_pih/notes.md:57`, `wap_pih/STATUS.md:13`
- Caveat for that P0 result: it was produced by the agent that designed the observation layout and gains, so it shows the construction, not that an independent LLM finds it. `wap_pih/notes.md:70`
- Behind a nonlinear input transform (asinh), a bias is no longer additive, so the wrench fix needed 2 scalars (in_mean, in_std) instead of 1 and cost ~2× ($1.29 / 720 ep vs $0.68 / 360 ep), but it was reached. `wap_pih/STATUS.md:50`, `wap_pih/STATUS.md:56`
- On ODE, every successful edit sat in the condition pathway (cond_net / normaliser), using closed-form LS and no gradients. `wap_pih/STATUS.md:84`
- The friction fix on asinh combined a contact-ramped Fz re-map with ×4 lateral-search and ×2 damping columns in layer 0. `wap_pih/STATUS.md:53`
- (BPP) Rank-1 "write port": `scorer.shortcut.weight[:,256:512] += c·e d_fᵀ`, where e is the within-state quality direction in h2 and d_f is the feature direction orthogonal to q, calibrated by one slope. It shifts logits by −κ·f per unit of the feature and changes one tensor, rank 1. `bpp_wsp/notes.md:79`, `bpp_wsp/final_report.md:44`
- (BPP) Size κ from the logit margins: compute the κ at which an alternative overtakes the chosen candidate (percentiles 0.23/0.73/1.99/4.73/9.58), then pick doses that flip about 19/50/87% of the eligible steps. `bpp_wsp/notes.md:112`
- (BPP) A circuit that needs a footprint-rectangle-overlap test cannot be expressed by one dot-product attention head (that tests one half-space). It was judged infeasible to hand-wire. `bpp_wsp/final_report.md:66`

## 4. Retention and safety

- Measure preservation under the same fault at other severities, not only on nominal. An offset compensation is by definition wrong when there is no offset: the oracle pose fix dropped nominal 0.90 → 0.19. `wap_pih/notes.md:105`, `wap_pih/BRIEF.md:94`
- Report side effects explicitly. ODE wrench edit hard-coded −8 N (nominal 0.000, /3 0.095); pose edit nominal 0.220; MLP nominal −0.06 / −0.26 / +0.07. `wap_pih/STATUS.md:80`, `wap_pih/STATUS.md:25`
- Same-fault /1 and /3 severities all improved in P3 round 1, with no regressions. `wap_pih/STATUS.md:25`
- Extensions must be identity at init. Zero-initialised extensions reproduced base outcomes bit-exactly on dev and holdout (operator vs agent forward 8e-7; image ODE kit vs server 2.4e-7). `wap_pih/notes.md:302`, `wap_pih/STATUS.md:201`
- The §13 extension edit was built to have Δ=0 exactly on training states, using a contact-force-gated block and two out-of-range guards. That kept retention but did not help (see §7). `wap_pih/STATUS.md:204`
- Keep safety (joint/force limits, workspace, timeout) outside the policy, unchanged by edits. `wap_pih/BRIEF.md:37`, `wap_pih/BRIEF.md:248`
- Before deployment, run an offline gate: a cap on action change vs base on recorded states, joint/velocity limits, a NaN check and human approval, with staged rollout options. `wap_pih/BRIEF.md:430`
- (BPP) Run controls next to the edit: ablation, a random direction or unrelated units of the same norm, and at least 3 dose strengths. `bpp_wsp/notes.md:44`

## 5. Verification, statistics and budget

- Run an A/A test first. The same model run twice must give Δ exactly 0, including across worker counts (23 vs 3 workers: max |dq| = 0). `wap_pih/BRIEF.md:21`, `wap_pih/notes.md:47`
- Run A/A' (1e-4 relative weight noise) to see chaos. 11% of outcomes flipped, and P0 differed in 9/100 outcomes from 1e-7 rad state differences. Contact is chaotic. `wap_pih/notes.md:75`, `wap_pih/notes.md:68`
- Pairing did not reduce variance for the binary outcome under nominal (paired sd 0.33 vs unpaired 0.29). It did under friction/2 (0.33 vs 0.49). `wap_pih/notes.md:76`
- Paired SE(success): 0.088 at n=20, 0.061 at 40, 0.040 at 80, 0.026 at 160. A +0.10 change needs n ≥ ~100 per condition to reach 2 SE. `wap_pih/notes.md:77`
- Log continuous metrics too (depth, max force, alignment, spikes, insertion time, lateral force). Paired SE at n=160: depth 0.022, F_max 2.0 N, T 0.09 s. `wap_pih/BRIEF.md:23`, `wap_pih/notes.md:79`
- Keep dev (selection), holdout (confirmation, inaccessible to the agent) and test (once) separate. Holdout n=200 was the judge. `wap_pih/BRIEF.md:24`, `wap_pih/BRIEF.md:90`
- Make dev and holdout positions disjoint random sets (separate RNG streams). `wap_pih/BRIEF.md:274`, `wap_pih/notes.md:193`
- Only claim differences beyond seed spread. A1 asinh deltas were all inside seed SD; the original base was the "lucky seed" (wrench_bias/2 per seed 0.385 / 0.055 / 0.045). `wap_pih/STATUS.md:36`, `wap_pih/BRIEF.md:225`
- Fix the budget in the ledger before starting: an episode cap (3000, probe+eval), $20 per condition, and a turn/context policy. `wap_pih/BRIEF.md:95`, `wap_pih/BRIEF.md:273`
- Persistent agents get more expensive per turn: the last BPP turn was 470k tokens / $6.5. Use context summaries or session restarts. `wap_pih/BRIEF.md:25`
- Actual blind-repair costs were low: MLP $0.68 / $2.16 / $3.93 (360 / 2290 / 2036 ep), ODE $2.94 / $4.53 / $4.74, C10 ≤ $20, §13 ACT $8.50 with 10 episodes. `wap_pih/notes.md:123`, `wap_pih/STATUS.md:85`, `wap_pih/STATUS.md:186`
- Changed verification culture (practical mode): no heavy statistics by the agent. Confirm with ~100 episodes, or ≤ 50 episodes / ≤ 3 batches in real-robot mode. Final judgement uses operating metrics (success, takt, retention). `wap_pih/BRIEF.md:342`, `wap_pih/BRIEF.md:443`
- Very-few-failure repair is possible. From 3 logged failures and 10 confirmation episodes, the ACT image policy went from 0.350 to 0.572 (+0.222 ± 0.026, 201 gained / 68 lost); abort_force 186 → 4, but timeouts rose 69 → 148. `wap_pih/STATUS.md:185`
- Replay fidelity ≠ closed-loop determinism. Logged-state replay was exact (fidelity 0.0), but the server image eval of identical weights gave 0.540 / 0.515 / 0.530 (20–41 of 200 flips). Fix: holdout n=600 and use the mean of repeated base runs. `wap_pih/STATUS.md:177`, `wap_pih/STATUS.md:180`
- A Δ within the eval nondeterminism range is no effect. relief_v4 gave −0.012 ± 0.019 with unchanged failure-type distribution. **[NEG]** `wap_pih/STATUS.md:206`
- (BPP) Know the minimum detectable effect before testing: paired SE ~0.15 pp per 2000 episodes, so gains < 0.4 pp cannot be confirmed. Set the decision rule beforehand ("oracle gain ≤ 0.4 pp → not worth building"). `bpp_wsp/final_report.md:69`, `bpp_wsp/notes.md:115`
- (BPP) Leave budget unspent when no hypothesis has evidence behind it: trying variants without evidence is the forbidden edit search. 11 of 20 passes were left unused on purpose. `bpp_wsp/final_report.md:5`
- (BPP) Before building a missing capability, test an oracle upper bound: the base plus a perfect feature term, no weight change, never a final candidate. `bpp_wsp/final_report.md:78`, `bpp_wsp/notes.md:110`
- (BPP) Phase-resolve paired effects by grouping episodes on the state at the first divergent decision. Every edit was harmful in every phase. `bpp_wsp/notes.md:92`

## 6. Architecture extension

- "Shape fixed" was the main cause of the C2 failure. It forced out-of-distribution generalisation to be folded into the existing weights. The user then allowed capacity/structure additions. `wap_pih/BRIEF.md:291`
- Allowed ops: Linear, standard activations, residual add, concat, FiLM, LayerNorm, LoRA. Results must be a pure network: no state-dependent Python branches, no external controller code, no new sensor inputs. Cap 25% of base params (~0.93M; image ODE 6.78M). `wap_pih/BRIEF.md:296`, `wap_pih/notes.md:300`, `wap_pih/STATUS.md:199`
- Accept extensions as a declarative spec (JSON, module whitelist) plus a state_dict that the harness builds and validates (shapes, finiteness, cap, topological order), never as agent torch code, which would break isolation. `wap_pih/BRIEF.md:304`, `wap_pih/notes.md:295`
- Report the added structure: what it is, how many params, and whether LS/closed form was used. `wap_pih/BRIEF.md:328`
- C10 results with extension: agent A r1 −0.12 / r5 +0.82 / r10 +0.86 (its gate was an embedded go-to-hole controller); agent B r1 −0.03 / r5 +0.89 / r10 +0.66. Run 2 independent agents with sibling workspaces denied. `wap_pih/STATUS.md:135`, `wap_pih/BRIEF.md:316`
- Gradient-trained adapters of the same capacity (769k params, base frozen) on N=10/20/50 new demos kept r1 but got r5 ≤ +0.14 and r10 ≈ 0, well below the hand-built extensions. `wap_pih/STATUS.md:137`, `wap_pih/notes.md:315`
- The user rejected "repeat the alignment chunk at the known hole position": it presupposes knowing the hole position. Do not hint at or steer toward it. `wap_pih/BRIEF.md:293`

## 7. Failures and negative results

- **[NEG]** BPP: five targeted rank-1 edits each changed behaviour as predicted, and none improved utilization (best −0.09 ± 0.14 pp; E03 −2.44). Dose-response on z and x+y peaks at κ ≈ 0, so the policy is at a local optimum on its separable axes. `bpp_wsp/final_report.md:3`, `bpp_wsp/notes.md:91`
- **[NEG]** BPP: a critic used as a one-step lookahead teacher is clairvoyant (s' contains the next box), so it rewards risky stacking. Following it cost −2.4 pp. One-step P_acc is myopic and points the same way. Neither is a usable teacher. `bpp_wsp/final_report.md:63`, `bpp_wsp/notes.md:94`
- **[NEG]** BPP: even a perfect gap detector gave no gain (dev −0.13 ± 0.10, holdout +0.03 ± 0.10, κ 8 −3.92). Removing trapped volume ended episodes earlier with more open space. The accepted gap is a price paid for a flatter surface, not an unseen error. `bpp_wsp/final_report.md:99`, `bpp_wsp/final_report.md:109`
- **[NEG]** BPP: low decodability of a feature can mean the policy does not need it separately (the quality score already prices gap jointly), not that it is missing. `bpp_wsp/final_report.md:111`
- **[NEG]** BPP: a tallroom/headroom oracle was harmful at both doses (−0.15, −0.35 pp). Only 4.8% of decisions had an alternative, and the policy already avoided it. `bpp_wsp/final_report.md:105`
- **[NEG]** BPP: candidate self-attention does not reorder the ranking (corr 0.98–0.99), so it is not an edit target. `bpp_wsp/notes.md:101`
- **[NEG]** A1: asinh force encoding gave no zero-shot robustness. It equalised layer-1 sensitivity as designed (s0.5 2.99 → 0.31), but a bias shifts the operating point and friction changes dynamics, not force scale. `wap_pih/STATUS.md:33`, `wap_pih/STATUS.md:40`
- **[NEG]** A2: asinh vs naive on ODE showed no effect beyond seed noise. ACT showed a small, consistent gain (+0.027 to +0.039, 5/5 seeds). `wap_pih/STATUS.md:94`
- **[NEG]** C2 (shape fixed): a yaw-compression "virtual world" edit (field in/out conjugation + LS cond_net.0 + ridge cond_net.2) gave r1 −0.095 ± 0.031, r5 +0.035 (n.s.), r10 0, for $13.10. `wap_pih/STATUS.md:122`
- **[NEG]** ODE friction repair: +0.27 was below the privileged DAgger arm (0.720 vs 0.680). This is the one cell where the agent lost to the comparison arm. `wap_pih/STATUS.md:79`
- **[NEG]** §13 image ODE with extension (relief_v4, +222k params): Δ −0.012 ± 0.019. The agent judged the aim error to have no signal in the features, so it could not be fixed without data. `wap_pih/STATUS.md:204`
- **[NEG]** ACT temporal ensembling (m ∈ {0.01, 0.1, 0.5}) did not fix ACT dives (20/20 force aborts at 0.54–0.69 s). Execution was left unchanged. `wap_pih/notes.md:268`

## 8. Harness and setup pitfalls

- Claude Code permission rules need absolute paths starting with `//` (`Read(//home/...)`). In BPP this mistake made the whole rule set silently ignored. `wap_pih/BRIEF.md:81`
- Enforce hiding with real permissions (separate dir, Read deny, opaque condition IDs), not instructions, and run a hostile leak test first. 11 attempts were denied; the audit-hook sandbox blocks open/listdir outside the workspace, subprocess, os.system, symlink and ctypes. `wap_pih/BRIEF.md:80`, `wap_pih/notes.md:115`
- Wait loops with `pgrep -f <pattern>` match their own bash command line and never end (8 h idle, ES queue never started). Use pid waits or completion files, and do not leave server jobs without a local waiter. `wap_pih/notes.md:124`, `wap_pih/BRIEF.md:288`
- Refitting a min/max ('limits') normaliser every DAgger round blew the action range up 10–40× from runaway learner states (ode_seed2 0.90 → 0.00, loss 2.6e8). Fit once on BC data and keep it fixed. mean/std is far less outlier-sensitive. `wap_pih/notes.md:177`
- ODE repo trains without gradient clipping, and MSE/vel_scale² amplifies 1e4× → NaN (1/3 seeds; DAgger arm NaN on pose/friction). Minimal fix: clip_grad_norm 1.0 + skip non-finite steps, recorded as a deviation. `wap_pih/notes.md:219`, `wap_pih/notes.md:230`
- Comparison arms can be invalid. Fine-tune with the base r1 normaliser gave step-0 loss 648 and collapsed r1. Full-region DAgger collapsed to 1–3% because of runaway-state labels. Fix with a robust percentile normaliser, runaway truncation (|qd| > 1.0 rad/s or |a−q| > 0.15), and replay. `wap_pih/notes.md:287`, `wap_pih/notes.md:309`
- Even the fixed upper bound collapsed (r1 ≤ 0.065), likely from 6–13× coarser joint-action resolution under a global normaliser (not ablated). Normaliser refit alone took full fine-tune to 0. `wap_pih/notes.md:321`, `wap_pih/notes.md:324`
- With 'limits' normalisation, contact spikes set the wrench range (Fz ~100–200 N), so typical 5 N contact occupies ~±0.05 of the normalised input. `wap_pih/notes.md:187`
- The comparison expert also fails under faults (scripted ref 0.24 on wrench_bias/2), so DAgger needs a privileged fault-compensated expert, with queries counted. `wap_pih/BRIEF.md:101`
- Sim setup changes results heavily. Stiffer contact (solref 2.5 ms) gave 12% success with p90 spikes 3100 N vs 57% at solref 10 ms. Claims hold for this setup only. `wap_pih/notes.md:38`
- Expert bugs found while tuning: wrong sign in force limiting, and a spiral starting during approach that skipped the centre. Validate the expert (calib success) before trusting demos. `wap_pih/notes.md:43`, `wap_pih/BRIEF.md:206`
- An IK tolerance mismatch (stop 1e-9 on e·e vs assert |e| < 1e-5) broke some resets. It was refined only on failure, so earlier pools stayed unchanged. `wap_pih/notes.md:210`
- Asset md5 differed between local and server only by an absolute meshdir path. Store a meshdir-normalised hash. `wap_pih/STATUS.md:152`
- Ops: the judge stalled in rsync (manual recovery), and low disk needed export via /dev/shm and a disk guard that stops agents below 0.8 GB. `wap_pih/STATUS.md:207`, `wap_pih/STATUS.md:178`
- Do not start runs on a scene a peer is still editing. Wait for a freeze, then record its md5. `wap_pih/STATUS.md:150`
- Agent permission denials in B were compound Bash commands outside the allow-list and a Read of its own /tmp background output. These were not escapes, but they are friction to plan for. `wap_pih/notes.md:235`
- (BPP) Freeze the harness (git commit + manifest) before pass 1. Run self-tests with random-init weights (counted=false), and log every harness change with a reason. `bpp_wsp/notes.md:19`, `bpp_wsp/notes.md:71`
- (BPP) A single pass wrapper that alone runs the network, auto-logs to the ledger, and refuses passes beyond the budget and a second final test prevents silent extra evaluations. `bpp_wsp/notes.md:20`
- (BPP) Verify that the analysis path reproduces the official eval (utilization identical on 96 seeds, dump logits = rollout logits) and that oracle features match the env exactly (0 mismatches / 1.76M). `bpp_wsp/notes.md:25`, `bpp_wsp/final_report.md:82`
- (BPP) Disclose post-hoc computations on recorded activations (GELU applied to recorded pre-activations), and check that the findings hold on raw values too. `bpp_wsp/final_report.md:12`

## 9. Rules imposed by the user

- The operator session knows the fault and the oracle, so it must never be the editor. Editing is done by a separate headless agent, and the operator only runs and judges. `wap_pih/BRIEF.md:69`
- The repair agent gets the task description, the architecture and base weights, budgeted inspect/probe/patch/evaluate tools, and fault-condition rollouts with robot-observable signals only. It does not get fault names, severities, sim params, harness code, notes, oracle patches or privileged state. `wap_pih/BRIEF.md:71`, `wap_pih/BRIEF.md:76`
- Editors must see weights and activations directly. Blind mutation driven only by edit-code text and scores is forbidden. `wap_pih/BRIEF.md:15`
- For C: hide the training position range, harness and answer direction. Do not say "position generalisation failure"; the agent diagnoses it. TASK may only state the rule "structure can be extended". `wap_pih/BRIEF.md:269`, `wap_pih/BRIEF.md:307`
- Training is allowed only to obtain the base policy. Repairs are gradient-free. Closed form (LS/ridge) was allowed in B/C10/§13 (`no gradients (closed form only)`); RECIPE v0.2 later bans all fitting. `wap_pih/BRIEF.md:40`, `wap_pih/notes.md:307`, `wap_pih/STATUS.md:186`
- Sim is only the testbed and not part of the kit. Rollouts are asynchronous requests (request → operator runs → logs). Env-rerunning counterfactual probes are removed and replaced by offline replay/input shift. Assume no privileged info exists. `wap_pih/BRIEF.md:416`, `wap_pih/BRIEF.md:425`
- Compute input OOD from the original training dataset; normaliser range is secondary. `wap_pih/BRIEF.md:427`
- Mark KB evidence as "observable in real logs" vs "sim only". Include side effects and injected/natural in every entry, and keep failed cases as entries too. `wap_pih/BRIEF.md:437`, `wap_pih/BRIEF.md:394`
- Train comparison arms fairly: same demos, data/episode budget and seeds (≥ 3, or 5 with little data). Record all recipes and do not change the recipe mid-experiment. `wap_pih/BRIEF.md:164`, `wap_pih/notes.md:221`, `wap_pih/BRIEF.md:324`
- Claim only what was measured. "ODE > ACT" has to be measured in this environment. `wap_pih/BRIEF.md:62`, `wap_pih/BRIEF.md:170`
- Record cost end to end (rollouts, LLM calls, tokens, wall-clock) in an append-only ledger, written automatically. `wap_pih/BRIEF.md:25`
- (BPP) The network runs only through the pass wrapper: no gradient, autograd or optimizer. Edits are tensor arithmetic only, with no shape changes and no whole-tensor × constant edits. `bpp_wsp/final_report.md:10`, `bpp_wsp/notes.md:22`
- (BPP) Never select by the test set. A holdout is used only to confirm the final choice, and the final test runs once per model. `bpp_wsp/notes.md:32`, `wap_pih/BRIEF.md:24`
