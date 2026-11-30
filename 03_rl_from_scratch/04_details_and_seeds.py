#!/usr/bin/env python3
"""Module 04: Implementation Details Ablation, 10-Seed Variance & CleanRL Cross-Framework Check.

Verifies Concept 10 (Henderson et al., 2017; Huang et al., 2022):
  A) Ablating key PPO implementation details on Pendulum-v1 (5 seeds each, pure JAX):
     - full_ppo             (orthogonal 0.01 init + obs/rew norm + adv norm + grad clip 0.5)
     - no_obs_rew_norm      (disable observation & reward scaling on [-1600, 0] rewards)
     - default_init         (replace orthogonal 0.01 init with standard fan-in init)
     - no_grad_clip_advnorm (disable global grad clip 0.5 & minibatch advantage norm)
  B) Henderson (2017) 10-seed fork test: identical PPO config on 10 seeds (0..9),
     computing Welch's 2-sample t-test between top-5 vs bottom-5 and random split.
  C) CleanRL-style PyTorch PPO reconciliation on CartPole-v1 (same 5 seeds as Module 03).
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import time

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from scipy import stats
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

from jax_rl_core import (
    RewardScaler,
    RunningMeanStd,
    adam_update,
    compute_gae,
    explained_variance,
    init_adam,
    init_mlp,
    mlp_forward,
    mlp_forward_np,
    save_json,
    to_numpy_tree,
)

RUNS_DIR = Path(__file__).resolve().parent / "runs" / "04_details_and_seeds"


# ---------------------------------------------------------------------------
# Part A & B: Continuous-action PPO in pure JAX on Pendulum-v1
# ---------------------------------------------------------------------------

def init_cont_ppo(key: jax.Array, obs_dim: int, act_dim: int, orthogonal: bool = True) -> dict:
    k1, k2 = jax.random.split(key)
    return {
        "actor": init_mlp(k1, [obs_dim, 64, 64, act_dim], orthogonal=orthogonal, out_scale=0.01),
        "log_std": jnp.zeros((act_dim,), dtype=jnp.float32),
        "critic": init_mlp(k2, [obs_dim, 64, 64, 1], orthogonal=orthogonal, out_scale=1.0),
    }


def gauss_logp(mean: jax.Array, log_std: jax.Array, action: jax.Array) -> jax.Array:
    std = jnp.exp(log_std)
    return jnp.sum(
        -0.5 * (((action - mean) / std) ** 2 + 2.0 * log_std + jnp.log(2.0 * jnp.pi)),
        axis=-1,
    )


@jax.jit
def act_cont(params, obs, key):
    mean = mlp_forward(params["actor"], obs)
    std = jnp.exp(params["log_std"])
    act = mean + std * jax.random.normal(key, mean.shape)
    logp = gauss_logp(mean, params["log_std"], act)
    val = mlp_forward(params["critic"], obs)[0]
    return act, logp, val


@partial(jax.jit, static_argnames=("adv_norm", "max_grad_norm"))
def ppo_cont_step(
    params,
    opt_state,
    obs,
    actions,
    old_logp,
    advantages,
    returns,
    lr,
    clip_eps,
    adv_norm: bool = True,
    max_grad_norm: float = 0.5,
):
    if adv_norm:
        adv = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)
    else:
        adv = advantages

    def loss_fn(p):
        mean = mlp_forward(p["actor"], obs)
        new_logp = gauss_logp(mean, p["log_std"], actions)
        log_ratio = new_logp - old_logp
        ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
        pg1 = -adv * ratio
        pg2 = -adv * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        pg_loss = jnp.mean(jnp.maximum(pg1, pg2))

        values = mlp_forward(p["critic"], obs).squeeze(-1)
        vf_loss = 0.5 * jnp.mean((values - returns) ** 2)
        approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
        clipfrac = jnp.mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32))
        return pg_loss + 0.5 * vf_loss, (approx_kl, clipfrac)

    (loss, (kl, cf)), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    new_params, new_opt, gnorm = adam_update(
        params, grads, opt_state, lr=lr, max_grad_norm=max_grad_norm
    )
    return new_params, new_opt, kl, cf, gnorm


def run_pendulum_ppo(
    seed: int,
    use_obs_rew_norm: bool = True,
    use_orthogonal: bool = True,
    use_adv_norm: bool = True,
    max_grad_norm: float = 0.5,
    total_steps: int = 80_000,
    rollout_len: int = 1024,
    update_epochs: int = 10,
    num_minibatches: int = 8,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    lr: float = 1e-3,
    clip_eps: float = 0.2,
    bootstrap_timeout: bool = False,
) -> dict:
    """bootstrap_timeout: add gamma * V(s_200) at the 200-step limit, which is not a real terminal state.

    The default keeps the first published results reproducible.
    """
    env = gym.make("Pendulum-v1")
    obs_rms = RunningMeanStd(shape=(3,))
    rew_scaler = RewardScaler(gamma=gamma)

    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_cont_ppo(init_key, obs_dim=3, act_dim=1, orthogonal=use_orthogonal)
    opt_state = init_adam(params)

    obs, _ = env.reset(seed=seed)
    obs_rms.update(obs)

    ep_ret_raw = 0.0
    completed = []
    hist = {"steps": [], "mean_return": [], "ev": [], "grad_norm": []}

    rng_env = np.random.default_rng(seed)
    num_updates = total_steps // rollout_len
    mb_size = rollout_len // num_minibatches

    for upd in range(1, num_updates + 1):
        np_params = to_numpy_tree(params)
        log_std_np = np_params["log_std"]
        std_np = np.exp(log_std_np)
        b_obs = np.zeros((rollout_len, 3), dtype=np.float32)
        b_act = np.zeros((rollout_len, 1), dtype=np.float32)
        b_logp = np.zeros((rollout_len,), dtype=np.float32)
        b_rew = np.zeros((rollout_len,), dtype=np.float32)
        b_done = np.zeros((rollout_len,), dtype=np.float32)
        b_val = np.zeros((rollout_len,), dtype=np.float32)

        for t in range(rollout_len):
            in_obs = obs_rms.normalize(obs) if use_obs_rew_norm else obs.astype(np.float32)
            mean_np = mlp_forward_np(np_params["actor"], in_obs)
            act_np = (mean_np + std_np * rng_env.standard_normal(mean_np.shape)).astype(np.float32)
            logp = float(np.sum(-0.5 * (((act_np - mean_np) / std_np) ** 2 + 2.0 * log_std_np + np.log(2.0 * np.pi))))
            val = float(mlp_forward_np(np_params["critic"], in_obs)[0])
            env_act = np.clip(act_np, -2.0, 2.0)
            next_obs, rew, terminated, truncated, _ = env.step(env_act)
            done = terminated or truncated

            b_obs[t] = in_obs
            b_act[t] = act_np
            b_logp[t] = logp
            b_rew[t] = rew_scaler.scale(float(rew), done) if use_obs_rew_norm else float(rew)
            if truncated and bootstrap_timeout:
                end_in = obs_rms.normalize(next_obs) if use_obs_rew_norm else next_obs.astype(np.float32)
                b_rew[t] += gamma * float(mlp_forward_np(np_params["critic"], end_in)[0])
            b_done[t] = float(done)
            b_val[t] = val
            ep_ret_raw += float(rew)

            if done:
                completed.append(ep_ret_raw)
                ep_ret_raw = 0.0
                obs, _ = env.reset(seed=seed * 10000 + upd * rollout_len + t)
            else:
                obs = next_obs
            obs_rms.update(obs)

        next_in = obs_rms.normalize(obs) if use_obs_rew_norm else obs.astype(np.float32)
        next_val = jnp.asarray(float(mlp_forward_np(np_params["critic"], next_in)[0]), dtype=jnp.float32)
        adv, ret = compute_gae(
            jnp.asarray(b_rew),
            jnp.asarray(b_val),
            jnp.asarray(b_done),
            next_val,
            gamma,
            gae_lambda,
        )

        cur_lr = lr * (1.0 - (upd - 1) / num_updates)
        gnorms = []
        rng = np.random.default_rng(seed * 1000 + upd)
        for _ in range(update_epochs):
            inds = rng.permutation(rollout_len)
            for start in range(0, rollout_len, mb_size):
                mb = inds[start : start + mb_size]
                params, opt_state, _, _, gn = ppo_cont_step(
                    params,
                    opt_state,
                    jnp.asarray(b_obs[mb]),
                    jnp.asarray(b_act[mb]),
                    jnp.asarray(b_logp[mb]),
                    adv[mb],
                    ret[mb],
                    cur_lr,
                    clip_eps,
                    adv_norm=use_adv_norm,
                    max_grad_norm=max_grad_norm,
                )
                gnorms.append(float(gn))

        hist["steps"].append(upd * rollout_len)
        hist["mean_return"].append(float(np.mean(completed[-10:])) if completed else -1600.0)
        hist["ev"].append(explained_variance(b_val, np.asarray(ret)))
        hist["grad_norm"].append(float(np.median(gnorms)))

    env.close()
    return {
        "seed": seed,
        **hist,
        "final_10_mean": float(np.mean(hist["mean_return"][-10:])),
        "median_grad_norm": float(np.median(hist["grad_norm"])),
    }


# ---------------------------------------------------------------------------
# Part C: CleanRL-faithful PyTorch PPO reference on CartPole-v1 (cross-framework check)
# ---------------------------------------------------------------------------

def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class CleanRLAgent(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            _layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            _layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            _layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            _layer_init(nn.Linear(64, act_dim), std=0.01),
        )

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


def run_cleanrl_pytorch_cartpole(
    seed: int,
    total_steps: int = 50_000,
    rollout_len: int = 512,
    update_epochs: int = 10,
    num_minibatches: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    lr: float = 1e-3,
    clip_eps: float = 0.2,
) -> dict:
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = gym.make("CartPole-v1")
    agent = CleanRLAgent(4, 2)
    optimizer = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)

    obs, _ = env.reset(seed=seed)
    ep_ret = 0.0
    completed = []
    steps_hist, ret_hist = [], []

    num_updates = total_steps // rollout_len
    mb_size = rollout_len // num_minibatches

    for upd in range(1, num_updates + 1):
        frac = 1.0 - (upd - 1.0) / num_updates
        optimizer.param_groups[0]["lr"] = frac * lr

        b_obs = torch.zeros((rollout_len, 4))
        b_act = torch.zeros((rollout_len,), dtype=torch.long)
        b_logp = torch.zeros((rollout_len,))
        b_rew = torch.zeros((rollout_len,))
        b_done = torch.zeros((rollout_len,))
        b_val = torch.zeros((rollout_len,))

        for t in range(rollout_len):
            obs_t = torch.tensor(obs, dtype=torch.float32)
            with torch.no_grad():
                act, logp, _, val = agent.get_action_and_value(obs_t)
            next_obs, rew, terminated, truncated, _ = env.step(int(act.item()))
            done = terminated or truncated
            b_obs[t] = obs_t
            b_act[t] = act
            b_logp[t] = logp
            b_rew[t] = float(rew)
            b_done[t] = float(done)
            b_val[t] = val.squeeze(-1)
            ep_ret += float(rew)
            if done:
                completed.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset(seed=seed * 10000 + upd * rollout_len + t)
            else:
                obs = next_obs

        with torch.no_grad():
            next_val = agent.critic(torch.tensor(obs, dtype=torch.float32)).squeeze(-1)
            adv = torch.zeros_like(b_rew)
            lastgaelam = 0.0
            for t in reversed(range(rollout_len)):
                nextnonterminal = 1.0 - b_done[t]
                nextvalues = next_val if t == rollout_len - 1 else b_val[t + 1]
                delta = b_rew[t] + gamma * nextvalues * nextnonterminal - b_val[t]
                lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
                adv[t] = lastgaelam
            ret = adv + b_val

        for _ in range(update_epochs):
            inds = np.random.permutation(rollout_len)
            for start in range(0, rollout_len, mb_size):
                mb = inds[start : start + mb_size]
                _, newlogp, entropy, newval = agent.get_action_and_value(b_obs[mb], b_act[mb])
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()
                mb_adv = adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                vf_loss = 0.5 * ((newval.squeeze(-1) - ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * vf_loss - 0.01 * entropy.mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        steps_hist.append(upd * rollout_len)
        ret_hist.append(float(np.mean(completed[-10:])) if completed else ep_ret)

    env.close()
    return {
        "seed": seed,
        "steps": steps_hist,
        "mean_return": ret_hist,
        "final_10_mean": float(np.mean(ret_hist[-10:])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 04: PPO 37-Details Ablation, 10-Seed Fork & CleanRL Check")
    parser.add_argument(
        "--only",
        choices=["full_ppo", "no_obs_rew_norm", "default_init", "no_grad_clip_advnorm", "cleanrl", "all"],
        default="all",
        help="Run a single group or all groups",
    )
    args = parser.parse_args()

    t0 = time.time()
    seeds_5 = [0, 1, 2, 3, 4]
    seeds_10 = list(range(10))

    out_path = RUNS_DIR / "results.json"
    saved = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    ablations = saved.get("ablations", {})
    seed_analysis = saved.get("seed_analysis", {})
    cleanrl_ref = saved.get("cleanrl_cartpole", {})

    ablation_cfgs = [
        ("full_ppo", dict(use_obs_rew_norm=True, use_orthogonal=True, use_adv_norm=True, max_grad_norm=0.5)),
        ("no_obs_rew_norm", dict(use_obs_rew_norm=False, use_orthogonal=True, use_adv_norm=True, max_grad_norm=0.5)),
        ("default_init", dict(use_obs_rew_norm=True, use_orthogonal=False, use_adv_norm=True, max_grad_norm=0.5)),
        ("no_grad_clip_advnorm", dict(use_obs_rew_norm=True, use_orthogonal=True, use_adv_norm=False, max_grad_norm=0.0)),
    ]

    for name, kwargs in ablation_cfgs:
        if args.only not in ("all", name):
            continue
        run_seeds = seeds_10 if name == "full_ppo" else seeds_5
        runs = [run_pendulum_ppo(s, **kwargs) for s in run_seeds]
        finals_5 = [r["final_10_mean"] for r in runs[:5]]
        gnorms_5 = [r["median_grad_norm"] for r in runs[:5]]
        ablations[name] = {
            "final_mean_5seed": float(np.mean(finals_5)),
            "final_std_5seed": float(np.std(finals_5)),
            "median_grad_norm": float(np.mean(gnorms_5)),
            "runs": runs,
        }
        print(
            f"[04A_ablation] {name:22s} | final_10(5s)={np.mean(finals_5):7.1f} ± {np.std(finals_5):5.1f} "
            f"| med_gnorm={np.mean(gnorms_5):6.2f}"
        )

    if "full_ppo" in ablations and len(ablations["full_ppo"]["runs"]) >= 10:
        runs_10 = ablations["full_ppo"]["runs"]
        sorted_runs = sorted(runs_10, key=lambda r: r["final_10_mean"])
        bottom5 = [r["final_10_mean"] for r in sorted_runs[:5]]
        top5 = [r["final_10_mean"] for r in sorted_runs[5:]]
        t_cherry, p_cherry = stats.ttest_ind(top5, bottom5, equal_var=False)
        even5 = [r["final_10_mean"] for r in runs_10 if r["seed"] % 2 == 0]
        odd5 = [r["final_10_mean"] for r in runs_10 if r["seed"] % 2 == 1]
        t_split, p_split = stats.ttest_ind(even5, odd5, equal_var=False)
        seed_analysis = {
            "all_10_finals": {r["seed"]: r["final_10_mean"] for r in runs_10},
            "top5_mean": float(np.mean(top5)),
            "bottom5_mean": float(np.mean(bottom5)),
            "cherry_pick_t": float(t_cherry),
            "cherry_pick_p": float(p_cherry),
            "even_vs_odd_t": float(t_split),
            "even_vs_odd_p": float(p_split),
        }
        print(
            f"[04B_10seeds] top5={np.mean(top5):.1f} vs bottom5={np.mean(bottom5):.1f} "
            f"(Welch t={t_cherry:.2f}, p={p_cherry:.4f}) | even vs odd p={p_split:.4f}"
        )

    if args.only in ("all", "cleanrl"):
        cleanrl_runs = [run_cleanrl_pytorch_cartpole(s) for s in seeds_5]
        cr_finals = [r["final_10_mean"] for r in cleanrl_runs]
        cleanrl_ref = {
            "final_mean": float(np.mean(cr_finals)),
            "final_std": float(np.std(cr_finals)),
            "runs": cleanrl_runs,
        }
        print(f"[04C_cleanrl_pt] CartPole-v1 (5s) | final_10={np.mean(cr_finals):6.1f} ± {np.std(cr_finals):5.1f}")

    save_json(
        out_path,
        {"ablations": ablations, "seed_analysis": seed_analysis, "cleanrl_cartpole": cleanrl_ref},
    )
    print(f"Saved to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
