# mcl_SEA_RL_simulations

Reinforcement learning (DDPG) for tuning two cascade controllers on a Series Elastic Actuator (SEA):

- **PD_cascade** — classical PD inner torque loop (`Kp_inner`, `Kd_inner`)
- **SDS_cascade** — Spring Dynamics Shaping inner loop (`ωn`, `ζ`)

The repository contains six experiment folders, each progressively extending the action space, the task distribution, and the perturbations seen during training. They all share the same plant model, DDPG agent template, and low-level controller code; they differ in **what the policy controls** and **what conditions it is trained/tested on**.

---

## 1. Common backbone

All variants share the following components (with minor file-level edits between folders):

### Plant — 4-state SEA
States: `x = [q_m, q̇_m, q_l, q̇_l]ᵀ`

```
J_m·q̈_m = τ_m − τ_s − B_m·q̇_m
J_l·q̈_l = τ_s − B_l·q̇_l (+ τ_d)        % τ_d only when disturbance is enabled
τ_s     = K_s·(q_m − q_l)
```

Nominal parameters (identical across folders):
`J_m = 3.0956e−4`, `J_l = 2.5653e−4`, `B_m = 6.3513e−4`, `B_l = 1.5e−3`.
`K_s` is `1.0`/`1.2`/`2.2` depending on the folder.

### Low-level controller (`lowlevel_ctrl.m`)
A cascade structure:

- **Outer loop** (PD impedance):
  `u_ref = K_p^out·(q_ref − q_l) + K_d^out·(q̇_ref − q̇_l)`, saturated to `±5 Nm`.
- **Inner loop** uses motor + load compensation:
  - `PD_cascade`: `τ_pd = K_p^in·(u_ref − τ_s) − K_d^in·τ̇_s`
  - `SDS_cascade`: 2nd-order shaping filter on `u_ref` with parameters `(ωn, ζ)`, then
    `τ_design = (J_m / K_s)·(ωn²·u_filt − 2ζ·ωn·τ̇_s − ωn²·τ_s)`.
- Final motor torque: `τ_m = τ_inner + τ_motor + τ_load`, saturated to `±2 Nm`.

### RL agent (`create_ddpg_agent.m`)
- DDPG with `tanh` actor, additive Gaussian exploration noise (`σ` decays from 0.3 to 0.05).
- Hidden sizes: `64×64` for the 2-dim-action variant, `128×128` for higher-dim variants.
- LRs: actor `1e-4`, critic `1e-3`. Target smoothing `5e-3`. Buffer `1e5`–`2e5`.
- Sample time `1/50 s` (policy runs at 50 Hz, inner loop integrates at 1 kHz).

### Observation (7-dim, normalized)
`obs = [q_m, q̇_m, q_l, q̇_l, q_target, q̇_target, e_q] / scales`.
The policy never sees the reference type or disturbance state directly — it must infer task context from this signal.

### Multi-seed training (`train_multiseed.m`)
3 random seeds × `n_episodes` per controller. Each episode is 3 s long → 150 policy steps. Returns smoothed mean ± std reward curves and a per-seed metrics struct.

### Evaluation (`evaluate_policy.m`)
For each reference type, runs `n_episodes_per_type` deterministic rollouts, logs trajectories and computes:
- **NTE** (normalised tracking error): `mean(|q_target − q_l|) / range(q_target)`
- **Total reward** per episode

---

## 2. Experiment variants — at a glance

| Folder | Action dim | Outer PD | Reference task | Load disturbance | Plant mismatch | q_des shaping |
|---|---|---|---|---|---|---|
| `sds_rl_compare_fixed_outer` | **2** (inner only) | **Fixed, hand-designed** | sine, fixed `f=1 Hz` | — | — | — |
| `sds_rl_compare_multiref`     | 2 (inner only) | Fixed                         | sine / step / trapezoid (random) | — | — | — |
| `sds_rl_compare_4dim`         | **4** (outer + inner) | **Learned**         | sine / step / trapezoid (random) | — | — | — |
| `sds_rl_compare_overnight`    | 4              | Learned                       | sine / step / trapezoid (random) | **Random per-episode** | — | — |
| `sds_rl_compare_5dim`         | **5** (+ `Δq_des`) | Learned                   | sine / step / trapezoid (random) | Random per-episode | — | **Yes** |
| `sds_rl_compare_comprehensive`| 4              | Learned                       | sine / step / trapezoid (random) | Random per-episode | **Random `J_l, B_l ±30%`** | — |

Reading the table left-to-right roughly traces the natural progression of the project: start with a clean baseline (only inner gains), broaden the task, give the policy more authority (outer gains), then add increasingly realistic perturbations.

---

## 3. Per-folder details

### 3.1 `sds_rl_compare_fixed_outer/` — minimal baseline

**Question:** can RL tune the inner loop alone, with a hand-designed outer PD, on a single sinusoidal task?

- **Action (2-dim):** `[p1, p2]` ⇒ `[K_p^in, K_d^in]` for PD or `[ωn, ζ]` for SDS.
- **Outer PD:** fixed at `ω_out = 60 rad/s`, `ζ_out = 0.7` ⇒ `K_p^out = ω²·J_l`, `K_d^out = 2ζω·J_l`.
- **Reference:** sine only, `A = 0.3 rad`, `f = 1 Hz`, random initial phase.
- **Inner ranges:**
  - PD: `K_p^in ∈ [3, 28]`, `K_d^in ∈ [0.025, 0.21]`
  - SDS: `ωn ∈ [100, 300] rad/s`, `ζ ∈ [0.4, 1.7]`
- **Post-training extra:** sim-to-real test with `+20% J_l` perturbed plant.
- **Output:** `rl_compare_fixed_outer.mat` + learning curves, trajectories, parameter evolution, sim-to-real bar chart.

### 3.2 `sds_rl_compare_multiref/` — multi-reference task

**Question:** can a single policy generalise across qualitatively different reference shapes without seeing the reference type in its observation?

- **Action:** still 2-dim (inner only).
- **Outer PD:** still fixed, but at `ω_out = 30 rad/s`, `ζ_out = 0.7` (lower bandwidth than `fixed_outer`).
- **Reference (uniformly random per episode):**
  - `sine`: `f = 1 Hz`, `A = 0.3 rad`, random phase
  - `step`: `A` signed in `[0.15, 0.30]`, applied at `t = 0.5 s`
  - `trapezoid`: `t_up/hold/down = 0.3/2.0/0.3 s`, signed `A` in `[0.15, 0.30]`
- **Training:** `n_episodes = 300` (extra episodes for the harder distribution).
- **Plots include:** per-reference-type tracking grid, per-type NTE/reward bars, parameter trajectories grouped by reference type.

### 3.3 `sds_rl_compare_4dim/` — learn the outer loop too

**Question:** how much does giving the policy authority over the outer PD gains help?

- **Action (4-dim):** `[K_p^out, K_d^out, p1, p2]`, all rate-limited.
- **Outer PD ranges:** `ω_out ∈ [5, 60] rad/s`, `ζ_out ∈ [0.3, 1.7]` ⇒ `K_p^out`, `K_d^out` derived from these.
- **Inner ranges:** PD `K_p^in ∈ [3, 28]`, `K_d^in ∈ [0.025, 0.21]`; SDS `ωn ∈ [100, 300]`, `ζ ∈ [0.3, 1.7]`.
- **Reference:** same multi-reference distribution as `multiref`.
- **Training:** `n_episodes = 400` (larger action space ⇒ slower learning).
- **Notable plots:** `plot_multiref_parameters_4dim.m` shows all four learned parameters over time, separated by reference type — useful for seeing whether the policy actually adapts gains to the task.

### 3.4 `sds_rl_compare_overnight/` — add load disturbance

**Question:** does the policy learn disturbance rejection when external torques are randomized at training time?

- **Same 4-dim action** as `4dim`.
- **Disturbance during training (random per episode):**
  - 30% none
  - 40% step torque, signed amplitude in `[−0.3, +0.3] Nm`, onset in `[0.5, 2.0] s`
  - 30% sinusoidal torque, `A ∈ [−0.3, 0.3] Nm`, `f ∈ [0.5, 4.5] Hz`
- **Plant dynamics:** extended `sea_dynamics(x, τ_m, plant, τ_d)` accepts a load disturbance term.
- **Inner ranges:** wider than `4dim` (PD `K_p^in ∈ [1, 50]`, SDS `ωn ∈ [100, 500]`, `ζ ∈ [0.4, 1.7]`).
- **Post-training tests** (run automatically after training):
  1. **Step disturbance scan** — amplitudes `{0, 0.1, 0.2, 0.3, 0.4} Nm` × 3 reference types, NTE recorded.
  2. **Sine disturbance frequency sweep** — `{0.5, 1, 2, 4, 8} Hz` at `0.2 Nm`, NTE on sine reference.
- **Outputs:** `overnight_full_results.mat`, `fig_step_disturbance_scan.png`, `fig_sine_disturbance_sweep.png`.

### 3.5 `sds_rl_compare_5dim/` — reference shaping (`Δq_des`)

**Question:** if the policy can additionally bias the desired position relative to `q_target`, does it learn to *anticipate* tracking lag?

- **Action (5-dim):** `[K_p^out, K_d^out, p1, p2, Δq_des]`.
  - `Δq_des ∈ [−0.10, +0.10] rad`, with rate limit `0.02` per policy step (≈ `1 rad/s` at 50 Hz).
  - Outer PD operates on `q_des = q_target + Δq_des` (NOT `q_target` directly).
- **Critical reward design:** reward is still computed against `q_target`, not `q_des`. This forces the policy to discover *when* shaping helps tracking rather than gaming the metric.
- **Training:** disturbances enabled (same scheme as `overnight`).
- **SDS `ζ` range widened to `[0.3, 2.0]`**.
- **Extra plot:** `plot_q_des_evolution.m` shows `q_target` vs `q_des` vs `q_l` per reference type — directly visualises the learned shaping policy.
- **Post-training tests:** identical step + sine disturbance batteries as `overnight`.
- **Outputs:** `overnight_5dim_full.mat`, `fig_q_des_shaping.png`.

### 3.6 `sds_rl_compare_comprehensive/` — domain randomization

**Question:** how robust is the policy to plant parameter mismatch, and does it extrapolate beyond the training range?

- **Same 4-dim action** as `4dim` / `overnight`.
- **Plant mismatch during training:** `J_l` and `B_l` independently scaled by random factors in `[0.7, 1.3]` per episode.
- **Compensation vs dynamics:** the controller computes feedforward / compensation terms using the **nominal** plant, while the simulator integrates the **perturbed** plant. This mirrors a realistic deployment with parameter uncertainty.
- **Disturbances also enabled** (same as `overnight`).
- **Post-training tests** (run automatically — A skipped, embedded in training eval):
  - **B. Step disturbance scan** — five amplitudes × three references.
  - **C. Sine disturbance freq sweep** — five frequencies on sine tracking.
  - **D. Plant extrapolation** — `J_l/J_l_nom ∈ {0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5}`. The values 0.5 and 1.5 are **outside the training range**; plots shade the in-distribution region.
  - **E. Unseen reference frequencies** — sine at `{0.5, 2, 3} Hz` (training freq is 1 Hz).
- **Outputs:** `overnight_comprehensive_full.mat` plus four post-hoc figures (`fig_testB_*`, `fig_testC_*`, `fig_testD_*`, `fig_testE_*`).

---

## 4. Shared utility scripts

Every variant ships approximately the same set of helpers:

- `main_compare.m` — entry point: setup → multi-seed training → evaluation → plots → save.
- `create_sea_env.m`, `sea_reset.m`, `sea_step.m`, `sea_dynamics.m` — `rlFunctionEnv` glue.
- `eval_reference.m` — multi-reference generator (sine / step / trapezoid).
- `eval_disturbance.m` *(disturbance variants only)* — step / sine torque profiles.
- `disturbance_rollout_eval.m` *(disturbance variants only)* — single deterministic rollout under a fixed disturbance config, returns NTE and recovery time.
- `plot_*.m` — learning curves, trajectories, per-type metrics, parameter evolution, sim-to-real bars, etc.
- `test_on_new_reference.m` *(most folders)* — manual rollout on out-of-distribution references (chirp, multi-sine, custom anonymous fn).
- `payload_sweep_test.m` *(most folders)* — replays a trained policy on a swept `J_l`, computes Spearman rank-correlations between payload and learned `(p1, p2)` to check whether the policy adapts gains in a structured way.

---

## 5. How to run an experiment

```matlab
cd sds_rl_compare_<variant>
main_compare        % trains both controllers, evaluates, plots, saves .mat
```

Outputs land in the folder as:

- `*.mat` (e.g. `rl_compare_4dim.mat`, `overnight_full_results.mat`) — full results struct.
- `fig_*.png` — figures generated by the `plot_*` scripts.
- For `overnight` / `5dim` / `comprehensive`: an intermediate `*_intermediate.mat` is saved after each controller finishes, so a crash mid-run does not lose work.

Post-hoc on a saved run:

```matlab
load overnight_comprehensive_full.mat
test_on_new_reference          % edit ref_type at top of file first
payload_sweep_test             % rolls trained agents on swept J_l
```

---

## 6. Key design choices

- **Why a fixed outer PD in early variants?** It separates "inner-loop tuning" from "outer-loop tuning" so that any improvement from SDS over PD cannot be confused with the policy compensating via the outer PD. The 4-dim variants then drop this restriction to ask the next question.
- **Why the 5th action `Δq_des`?** Tracking error against `q_target` is the metric, but giving the policy a knob to phase-shift / lead the reference is a legitimate trick a real engineer would use. Keeping the reward against `q_target` (not `q_des`) prevents reward hacking.
- **Why nominal compensation in the `comprehensive` variant?** A real controller does not magically know the true `J_l` of the day. Compensating with nominal values while integrating with perturbed values is the correct sim-to-real proxy.
- **Why a 50 Hz policy with a 1 kHz inner loop?** RL policies should not be expected to operate at the rate of a torque controller. The inner loop runs the cascade controller at 1 kHz with the most recent set of policy-commanded gains.
- **Rate limits on actions:** all action channels are rate-limited per policy step. This (a) prevents the policy from issuing physically unrealistic step changes in gains and (b) regularises learning.

---

## 7. Suggested next steps

- **Cross-variant comparison** — train all six configurations with identical seeds and plot a single learning-curve grid + a bar chart of in-distribution / out-of-distribution NTE.
- **LMI-certified ranges** — replace the hand-picked `(ωn, ζ)` and `(K_p^in, K_d^in)` ranges with the feasibility manifold from the SDS LMI synthesis pipeline, so the policy is restricted to a stability-certified region.
- **LPV layer on top of `comprehensive`** — feed `(ωn, ζ)` produced by an LMI-LPV scheduler as defaults, and let the policy only output corrective deltas.
