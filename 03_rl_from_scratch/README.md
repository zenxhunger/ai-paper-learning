# 03 · RL from Scratch in Pure JAX (REINFORCE → GAE → PPO → 37 Details)

A minimal, framework-free pure-JAX implementation of the foundational policy-gradient reinforcement learning progression, built to develop first-hand intuition for both **RL mechanics/failure modes** and **JAX functional programming** (`PRNGKey`, PyTrees, `jax.value_and_grad`, `@jax.jit`, `jax.lax.scan`), cross-checked against a CleanRL-faithful PyTorch PPO reference.

## Papers Covered

| # | Paper | Core Concepts Verified |
|---|---|---|
| 1 | [REINFORCE (Williams, 1992)](https://link.springer.com/article/10.1007/BF00992696) & [Pong from Pixels (Karpathy, 2016)](https://karpathy.github.io/2016/05/31/rl/) | Policy Gradient, Credit Assignment, Discount Factor (`γ`), Baseline |
| 2 | [GAE (Schulman et al., 2015)](https://arxiv.org/abs/1506.02438) | Critic `V(s)`, Advantage Function, GAE `λ` Bias-Variance Tradeoff |
| 3 | [PPO (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347) | Distribution Drift, Policy Cliff, Clipped Surrogate Objective (`ε`) |
| 4 | [Deep RL That Matters (Henderson et al., 2017)](https://arxiv.org/abs/1709.06560) & [37 Implementation Details of PPO (Huang et al., 2022)](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/) | Obs/Reward Normalization, Orthogonal `0.01` Init, Grad Clip `0.5`, 10-Seed Variance |

## Setup & Reproduction (Apple Silicon M2 CPU)

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Module 01: REINFORCE (CartPole-v1, 5 seeds)
JAX_PLATFORMS=cpu .venv/bin/python 01_reinforce.py --all
JAX_PLATFORMS=cpu .venv/bin/python 01_diagnostics.py       # 20 seeds, failure modes, gradient direction (~5 min)
JAX_PLATFORMS=cpu .venv/bin/python render_exp01_story.py   # article close-up, full replay + 4 figures (macOS font: Hiragino Sans GB)
JAX_PLATFORMS=cpu .venv/bin/python export_exp01_web.py <dir>  # all 120 rounds of seed 4 for the interactive web figures
JAX_PLATFORMS=cpu .venv/bin/python 06_fork_yellow.py --reps 30  # fork seed 4's yellow run at rounds 59 / 61: control vs baseline vs time-limit fix (~6 min)

# Module 02: Actor-Critic + GAE lambda sweep (Pendulum-v1, 5 seeds)
JAX_PLATFORMS=cpu .venv/bin/python 02_gae_a2c.py --all
JAX_PLATFORMS=cpu .venv/bin/python 02_diagnostics.py       # fixed setup, 20 seeds, ablation, gradient directions (~20 min)
JAX_PLATFORMS=cpu .venv/bin/python render_exp02_story.py   # article replay + 3 figures

# Module 08: Critic + GAE on the car (CartPole-v1, the green car with b -> V(s), 20 seeds)
JAX_PLATFORMS=cpu .venv/bin/python 08_critic_cartpole.py --seeds $(seq 0 19)                  # lambda 0 / 0.95 / 1 (~15 min)
JAX_PLATFORMS=cpu .venv/bin/python 08_critic_cartpole.py --seeds $(seq 0 19) --lambdas 0.95 1 --no-bootstrap
JAX_PLATFORMS=cpu .venv/bin/python 08_diagnostics.py       # update direction per lambda, 45 snapshots (~25 min)

# Module 09: PPO on the car (CartPole-v1, the lambda=1 Critic car with 10 passes per round, 20 seeds; ~7 s per seed)
for lr in 3e-4 1e-3 3e-3; do
  JAX_PLATFORMS=cpu .venv/bin/python 09_ppo_cartpole.py --seeds $(seq 0 19) --epochs 1 --no-clip --lr $lr
  JAX_PLATFORMS=cpu .venv/bin/python 09_ppo_cartpole.py --seeds $(seq 0 19) --epochs 10 --no-clip --lr $lr
  JAX_PLATFORMS=cpu .venv/bin/python 09_ppo_cartpole.py --seeds $(seq 0 19) --epochs 10 --clip 0.2 --lr $lr
done
.venv/bin/python export_ppo_web.py <dir>                    # data for the fourth article's figures

# Module 03: PPO Clip vs No-Clip (CartPole-v1, K=10 reuse epochs, 5 seeds)
JAX_PLATFORMS=cpu .venv/bin/python 03_ppo_clip.py --all

# Module 04: 37-Details Ablation (Pendulum-v1), 10-Seed Fork & CleanRL PyTorch Check
JAX_PLATFORMS=cpu .venv/bin/python 04_details_and_seeds.py --only all
JAX_PLATFORMS=cpu .venv/bin/python 05_seed_splits.py         # one program, 10 seeds, all 126 ways to split them (~1 min)

# Generate all 4 figures
.venv/bin/python plot_results.py --only all
```

## Measured Results (2026-11-28 / 11-29, M2 CPU)

### Module 01 · REINFORCE (`CartPole-v1`, max 500, 5 seeds, 120 updates)

| Setting | Final 20-Update Mean | Median `grad_norm` | Max `grad_norm` | Key Observation |
|---|---:|---:|---:|---|
| `γ = 1.0`, no baseline | `458.9 ± 50.6` | `10.10` | `48.27` | Reaches 500 under Adam, then kicks itself off (seed 4 drops to `367.1`) |
| `γ = 0.99`, no baseline | **`333.8 ± 119.8`** | `3.85` | `13.04` | No gain from discounting alone; 51% of episodes in updates 61–120 leave the track (36% on 20 seeds) |
| `γ = 0.99`, + mean baseline | **`483.6 ± 21.5`** | **`1.51`** | **`5.81`** | Beats discount-only in 5/5 seeds here and 17/20 in the re-check |
| `γ = 1.0`, + mean baseline (added 2026-12-04) | `483.8 ± 17.5` | `6.52` | `29.45` | Baseline without discount: completes the 2x2; best and most stable on 20 seeds |

![Module 01 REINFORCE](figures/01_reinforce.png)

**Diagnostics (`01_diagnostics.py`)**

- **20-seed re-check** (final 20 updates): `413.9 / 371.1 / 479.7` (γ=1 / γ=0.99 / γ=0.99 + baseline). Baseline beats discount-only by `108.5` (bootstrap 95% CI `[57, 164]`). The γ=1 vs γ=0.99 gap shrinks to `42.8`, CI `[-19, 108]`: **not resolved**. Baseline vs γ=1 is `65.7`, CI `[6, 130]`, but only 10/20 wins; it comes from a few low-scoring γ=1 seeds.
- **Baseline vs discount, 2x2 on 20 seeds** (γ=1 + baseline added 2026-12-04): γ=1 + baseline `487.7`, every seed ≥ 457, seed SD `13` vs `120` for γ=1. The baseline helps either way: `+73.8` over γ=1, CI `[23, 131]`; `+108.5` over γ=0.99. Discounting does not: `−42.8` without a baseline, CI `[−108, 19]`; `−8.1` with one, CI `[−35, 10]`. The γ=1 gain comes from rescuing collapsed seeds (seed 9: `98 → 500`, seed 5: `141 → 489`); on seeds where γ=1 already reaches ~500, the baseline run is often slightly lower (462–500). Failure modes 61–120, 20 seeds: `80/7/13%`, same as γ=0.99 + baseline. Direction agreement of the γ=1 − mean weighting on the same 45 snapshots: `0.16`.
- **Failure modes, updates 61–120** (full 500 / pole fell / left the track). 5 seeds: γ=1 `68/16/16%`, γ=0.99 `26/23/51%`, + baseline `87/8/6%`. 20 seeds: `59/13/29%`, `40/25/36%`, `80/6/13%`. Leaving the track is the discount-only group's most common *failure* on 20 seeds, not its most common outcome, and the other groups do it too. All 20 discount-only seeds left the track at least once; the top seed holds 13% of those episodes.
- **Grad norm is not a noise measure.** Late-training medians are `15.1 / 4.8 / 1.3`, but grad norm ÷ RMS weight is about `0.06` in all three groups. Most of the gap is the scale of the weights, which Adam largely normalizes: red's gradient is 11× green's, its parameter step 1.8×.
- **Direction agreement** (same policies and rollouts, three weightings of the original cars, plus γ=1 − mean in the 2x2 line above; mean cosine between gradients of independent 5-episode batches; 45 policy snapshots): `0.08 / 0.05 / 0.16`. Discounting alone does not make the direction more consistent; subtracting the mean does (higher than discount-only in 33/45 snapshots).
- These results fit together but do not prove that direction inconsistency causes the off-track failures.

**Why seed 4's yellow car collapses after round 59 (`06_fork_yellow.py`, 2026-12-02)**

Seed 4, γ=0.99 without a baseline, climbs from a 355–447 average in rounds 54–57 to all five episodes at 500 in round 58 (454 in round 59, with two off-track episodes), then from round 60 on almost every episode leaves the track on the left (final-20 mean `140`). The run is replayed exactly up to a fork round, then continued to round 120 with the same parameters and Adam state, 30 replicates per arm (replicate 0 = the original random stream and reproduces the logged run; replicates 1–29 use fresh action-sampling streams shared across arms, so the comparison is paired).

| Fork | Arm | Final-20 mean / median | Replicates < 250 | Full / pole / track, last 20 rounds |
|---|---|---:|---:|---|
| round 59 (before the collapse) | yellow, unchanged | `413.7 / 472.0` | 3/30 | `59 / 16 / 24%` |
| | + batch-mean baseline | `467.0 / 496.4` | 2/30 | `83 / 8 / 9%` |
| | time-limit fix | `370.3 / 408.9` | 7/30 | `46 / 9 / 45%` |
| round 61 (already collapsed) | yellow, unchanged | `364.0 / 433.3` | 8/30 | `48 / 12 / 40%` |
| | + batch-mean baseline | `427.9 / 494.8` | 6/30 | `70 / 5 / 25%` |
| | time-limit fix | `355.9 / 396.3` | 9/30 | `46 / 17 / 37%` |

- **The collapse is mostly the random draw.** From the same round-59 parameters, the original stream is the worst of 30 continuations; 29/30 reach a 450+ round again. Even from the collapsed round-61 state, 23/30 yellow replicates recover to a 450+ round without any change.
- **The left drift is in the parameters.** At fork 59 all 733 yellow off-track episodes in the last 20 rounds (101–120) leave on the left (3,560 of 3,592 over all rounds).
- **The baseline helps, but 30 replicates do not settle by how much.** Paired difference at fork 59: `+53.3`, 95% CI `[+4, +102]`, 19 better / 9 worse; without the largest pair (the original stream, `+358`) it is `+42.8`, CI `[-4, +89]`. At fork 61: `+63.9`, CI `[-11, +139]`. The clearer effect is fewer off-track episodes (`24% → 9%`, `40% → 25%`).
- **Treating the 500-step limit as the end is not the cause.** Adding `γ^(T−t)·100` to returns of truncated episodes is no better than the control (`−43.3`, CI `[−110, +24]`; `−8.1`, CI `[−39, +25]`) and leaves the track more often.

### Module 02 · Actor-Critic + GAE (`Pendulum-v1`)

**First attempt (80 updates, 5 seeds) did not learn.** A random policy scores `-1237`; λ = 0 / 0.95 / 1 scored `-1363 / -1198 / -1180`. λ = 0 reported EV `0.93` against its own bootstrapped target, but `-2.40` against the discounted rewards actually collected up to step 200.

![Module 02, first attempt](figures/02_gae_a2c.png)

**Fixed setup** (`02_diagnostics.py`): 400 updates, 20 extra critic steps per batch, and bootstrapping at the 200-step time limit (it is a truncation, not a terminal state). Final 10-update mean, 5 seeds:

| Setting | λ = 0 | λ = 0.95 | λ = 1 |
|---|---:|---:|---:|
| 80 updates (first attempt) | `-1363` | `-1198` | `-1180` |
| 400 updates | `-1528` | `-1210` | `-1157` |
| 400 + critic steps | `-1533` | `-1052` | `-1123` |
| 400 + time-limit bootstrap | `-1564` | `-1037` | `-1019` |
| **400 + both** | **`-1088`** | **`-927`** | **`-994`** |

**20 seeds, both fixes**

| | λ = 0 | λ = 0.95 | λ = 1 |
|---|---:|---:|---:|
| Final 10-update mean | `-1052 ± 90` | **`-918 ± 32`** | `-994 ± 20` |
| Time within 30° of upright, updates 391–400 (random: 6%) | 16% | **26%** | 22% |
| Episodes with ≥ 3 net turns, updates 31–40 | **82%** | 29% | 31% |

- 0.95 vs 1: `+76` (bootstrap 95% CI `[64, 87]`), 20/20 wins. 0.95 vs 0: `+134`, CI `[89, 177]`, 17/20 wins. All beat random; **none balances the pole reliably**. These results are for this task and setup only.
- **Bias–variance, measured on gradients** (60 snapshots from 15 runs; same policy, critic and rollouts, only λ changes; reference = rollouts continued for 500 extra steps, so no critic in the return):

| Mean cosine | λ = 0 | λ = 0.95 | λ = 1 |
|---|---:|---:|---:|
| Agreement between 5-episode batches (noise) | **`0.54`** | `0.19` | `0.09` |
| 400-batch average vs. reference (bias) | `0.19` | `0.82` | **`0.89`** |
| Single batch vs. reference (net) | `0.11` | **`0.34`** | `0.24` |

  0.95 beats 1 on the single-batch measure in 53/60 snapshots, but beats 0 in only 34/60. λ = 0 is polarised: on average its single-batch gradient points away from the reference in 25/60 snapshots (0.95: none). The reference is itself noisy (mean split-half cosine 0.89); the ordering of the means is unchanged on the 52 snapshots above 0.8. This fits the scores but does not prove the cause.

### Module 08 · Critic + GAE on the car (`CartPole-v1`, 20 seeds, 120 updates, same seeds and actor init as module 01)

Changes one thing from the green car (γ = 0.99, minus the batch mean): the mean `b` becomes a critic `V(s)` and the weight is the GAE advantage. The 500-step limit bootstraps with `V` of the last state (only a real failure ends with 0). Critic: same MLP, own Adam `1e-3`, 21 full-batch steps per round, not tuned.

| | AUC (mean steps, 120 rounds) | final 20 | late outcomes (full / pole / track %) |
|---|---|---|---|
| green car (module 01) | `354.5` | `479.7` | `80 / 7 / 13` |
| λ = 0 | `167.4` | `224.4` | 14/20 seeds never learn stably |
| λ = 0.95 | `362.2` | `497.8` | `93.8 / 3.0 / 3.2` |
| λ = 1 | `379.3` | `499.8` | `99.1 / 0.6 / 0.3` |
| λ = 1, no bootstrap | `369.5` | `487.9` | `88.5` full |

- Paired AUC over 20 seeds (bootstrap 95% CI): λ=1 − green `+25 [6, 46]`, but only 12 wins (17 on the final-20 mean, 3 ties): the gain comes from green's slow seeds (green AUC 244–398 across seeds, λ=1 361–397), and without the largest (seed 14, `+136`) it is `+19 [3, 37]`; λ=0.95 − λ=1 `−17 [−27, −8.5]`; λ=1 bootstrap − no bootstrap `+9.8 [7, 13]`, 19 wins; λ=1 no bootstrap − green `+15 [−3.5, 36]`.
- λ = 0 grades its own homework: explained variance in rounds 21–60 is `0.94` against its own target but `0.32` against the returns actually collected.
- **Update direction** (`08_diagnostics.py`; 45 snapshots = seeds 0–4 × λ 0/0.95/1 runs × rounds 20/40/60; same actor, critic and episodes for all three weightings; gradients summed over steps, see the docstring; reference from 4,000 episodes played to 1,000 steps, split-half cosine `0.97`):

| | λ = 0 | λ = 0.95 | λ = 1 |
|---|---|---|---|
| Agreement between 5-episode batches (noise) | **`0.58`** | `0.27` | `0.25` |
| 400-batch average vs. reference (bias) | `0.30` | `0.82` | **`0.96`** |
| Single batch vs. reference (net) | `0.20` | `0.42` | **`0.43`** |

  On the car, 0.95 buys little stability over 1 and loses accuracy; λ = 0 points away from the reference in 12/45 snapshots (0.95: 2, 1: 0).

### Module 09 · PPO on the car (`CartPole-v1`, 20 seeds, 120 updates, starting from module 08's λ = 1 car)

The policy goes over each round's 5 episodes 10 times (full batch, importance ratio `ρ`), with or without PPO's clip (`ε = 0.2`); the critic, seeds and everything else are module 08's. With 1 pass the code reproduces module 08 exactly on 19/20 seeds (seed 4 drifts from round 42 by float error). No advantage normalisation, entropy bonus, gradient clipping or lr decay. Mean steps over 120 rounds (AUC); "drop" = some round, then ≥ 250 steps fewer within the next 6 rounds:

| actor lr | 1 pass | 10 passes, no limit | 10 passes, clip 0.2 |
|---|---|---|---|
| `3e-4` | `40.1` | `399.3` (1 drop) | `403.7` (1 drop) |
| `1e-3` | `222.0` | `360.1` (**14 drops**) | **`406.7`** (1 drop) |
| `3e-3` (module 08) | `379.3` | `112.0` (**18 drops**) | `361.9` (0 drops) |

- At module 08's lr, 10 passes without a limit collapse (−267 vs 1 pass, CI `[−308, −220]`); with clip there are no drops but it is not faster (−17, `[−45, 8]`). With a smaller step, one pass is too slow and reuse pays off: at `1e-3`, clip − 1 pass `+185 [172, 196]`, 20/20 wins.
- At `1e-3`, no limit vs clip: similar early speed (rounds to a 10-round mean ≥ 475: median 38.5 vs 41.5), but 14 vs 1 seeds drop; AUC clip − no limit `+47 [−0.5, 99]`, 11 wins. Per-seed max KL (median) `0.88` vs `0.03`; every one of the 14 drops has a round with KL > 0.1 between peak and bottom, but only 52 of the 290 rounds with KL > 0.1 are followed by a drop. The clip run's single drop (seed 0) has KL ≤ 0.005.
- Against module 08's λ = 1 car: clip at `3e-4` `+24 [19, 30]`, 20/20 wins, seed SD 7.7 vs 11.2; clip at `1e-3` `+27 [13, 41]`, 15 wins (`+25` without seed 6). Final-20 means are all ≈ 500 (ceiling).

### Module 03 · PPO Clip vs No-Clip (`CartPole-v1`, 50k steps, `K = 10` epochs, 5 seeds) + CleanRL Check

| Setting | Peak → Final Mean | `max_KL` (median) | Mean `clipfrac` | Key Observation |
|---|---:|---:|---:|---|
| `no_clip` (JAX) | `448.4 → 348.0 ± 152.9` | **`0.932`** | `0.0%` | **Policy cliff reproduced**: collapses from ~350 to ~100 at 19k steps |
| `clip_0.1` (JAX) | `495.2 →` **`472.4 ± 7.9`** | **`0.003`** | `4.2%` | 300× smaller KL drift; tightest variance across all 5 seeds |
| `clip_0.2` (JAX) | `487.2 → 407.2 ± 67.6` | `0.011` | `2.6%` | Looser fence under aggressive `K=10` increases late-stage variance |
| `clip_0.5` (JAX) | `483.4 → 391.5 ± 140.1` | `0.058` | `1.6%` | Variance scales monotonically with fence width (`7.9 → 67.6 → 140.1 → 152.9`) |
| **CleanRL PyTorch `ε = 0.2`** | **`471.8 ± 15.5`** | — | — | Cross-framework check matches our pure-JAX implementation |

![Module 03 PPO Clip](figures/03_ppo_clip.png)

### Module 04 · Implementation Details Ablation & 10-Seed Fork (`Pendulum-v1`, 80k steps, 5/10 seeds)

| Setting | Final 10-Update Mean (5s) | Median `grad_norm` | Key Observation |
|---|---:|---:|---|
| `full_ppo` (all details on) | **`-1057.3 ± 92.3`** | `0.46` | Clean steady climb |
| `default_init` (no orthogonal `0.01`) | `-1067.0 ± 115.9` | `0.64` | Slightly noisier variance in early ramp |
| `no_grad_clip_advnorm` | `-1097.6 ± 43.8` | `0.21` | Slower progress without advantage normalization |
| **`no_obs_rew_norm`** | **`-1171.9 ± 85.7`** | **`195.34`** | **425× gradient explosion** on raw `[-1600, 0]` rewards; stalls flat |

> **These Module 04 results are superseded and will be rerun.** The script treated Pendulum's 200-step time limit as a real terminal state. Bootstrapping `gamma * V(s_200)` there (`bootstrap_timeout=True`), with nothing else changed, moves `full_ppo` from `-1051.6` to `-203.2` (10 seeds, same 80k steps), so "full solve needs 200k–300k steps" was wrong. Module 03 also merges `truncated` into `done` (CartPole's 500-step limit); its effect has not been measured yet.

![Module 04 Details & Seeds](figures/04_details_and_seeds.png)


### Seed selection · one program, two "different" groups (`05_seed_splits.py`)

Full PPO with the time limit bootstrapped, seeds 0–9, identical code and settings: mean `-203.2`, std `38.0`.

- Ranking the scores first and comparing the best five with the worst five gives `-176.8` vs `-229.6`, Welch `p = 0.038`. It is the **only one of the 126 possible splits** below 0.05 (median `p = 0.45`).
- 20,000 simulations of ten draws from one normal distribution: groups fixed in advance reach `p < 0.05` in **4%** of cases; best five vs worst five in **98%**. Choosing groups after seeing the scores produces "significance" almost every time.
- The original setup (before the time-limit fix) gave `p = 0.0146` for best vs worst, with 7 of 126 splits below 0.05.

![Seed splits](figures/seed_splits.png)

## Two Real JAX Engineering Lessons Hit During This Build

1. **Dynamic shapes trigger XLA recompilation**: Variable-length episode batches caused `@jax.jit` to recompile every update (>60s stall). Fixing buffer capacity with `padding + mask` reduced compilation to once.
2. **Per-step scalar JAX dispatch tax**: Calling a jitted 4-dim MLP inside a Python `while not done` loop incurs ~0.2ms Python→XLA overhead per step. Snapshotting the parameter PyTree to NumPy once per rollout (`to_numpy_tree`) while keeping all batched gradient updates and GAE `lax.scan` in `@jax.jit` cut 5-seed runtime from >120s to ~17–25s.
