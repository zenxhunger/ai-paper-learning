#!/usr/bin/env python3
"""Module 02: Actor-Critic + GAE lambda sweep in pure JAX (Schulman et al., 2015).

Verifies Concepts 5-7 on Pendulum-v1 (continuous control) across 5 random seeds:
  - lambda = 0.0  (1-step TD residual: low variance, high critic bias early on)
  - lambda = 0.95 (GAE sweet spot in [0.92, 0.99])
  - lambda = 1.0  (Monte Carlo minus critic baseline: unbiased, higher variance)
Also logs Critic Explained Variance so we can watch the critic learn in real time.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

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

RUNS_DIR = Path(__file__).resolve().parent / "runs" / "02_gae_a2c"


def init_continuous_ac(key: jax.Array, obs_dim: int, act_dim: int) -> dict:
    k1, k2 = jax.random.split(key)
    return {
        "actor": init_mlp(k1, [obs_dim, 64, 64, act_dim], orthogonal=True, out_scale=0.01),
        "log_std": jnp.zeros((act_dim,), dtype=jnp.float32),
        "critic": init_mlp(k2, [obs_dim, 64, 64, 1], orthogonal=True, out_scale=1.0),
    }


def gaussian_log_prob(mean: jax.Array, log_std: jax.Array, action: jax.Array) -> jax.Array:
    std = jnp.exp(log_std)
    var = std * std
    return jnp.sum(-0.5 * (((action - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi)), axis=-1)


@jax.jit
def act_and_value(params, obs, key):
    mean = mlp_forward(params["actor"], obs)
    std = jnp.exp(params["log_std"])
    action = mean + std * jax.random.normal(key, mean.shape)
    value = mlp_forward(params["critic"], obs)[0]
    return action, value


@jax.jit
def a2c_update(params, opt_state, obs, actions, advantages, returns, lr):
    # Normalize advantages to isolate GAE bias-variance shape from scale jitter
    adv_norm = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)

    def loss_fn(p):
        mean = mlp_forward(p["actor"], obs)
        logp = gaussian_log_prob(mean, p["log_std"], actions)
        pg_loss = -jnp.mean(logp * adv_norm)
        values = mlp_forward(p["critic"], obs).squeeze(-1)
        vf_loss = 0.5 * jnp.mean((values - returns) ** 2)
        entropy = jnp.mean(jnp.sum(p["log_std"] + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1))
        return pg_loss + 0.5 * vf_loss - 0.001 * entropy

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt, gnorm = adam_update(params, grads, opt_state, lr=lr, max_grad_norm=0.5)
    return new_params, new_opt, loss, gnorm


@jax.jit
def critic_update(critic, opt_state, obs, returns, lr):
    def loss_fn(p):
        return 0.5 * jnp.mean((mlp_forward(p, obs).squeeze(-1) - returns) ** 2)

    new_critic, new_opt, _ = adam_update(critic, jax.grad(loss_fn)(critic), opt_state, lr=lr, max_grad_norm=0.5)
    return new_critic, new_opt


def run_single_seed(
    seed: int,
    gae_lambda: float,
    total_steps: int = 80_000,
    rollout_len: int = 1000,
    gamma: float = 0.99,
    lr: float = 3e-3,
    extra_critic_steps: int = 0,
    bootstrap_timeout: bool = False,
    recorder=None,
) -> dict:
    """Defaults reproduce the first 80k-step attempt.

    extra_critic_steps: critic-only regression steps per batch, after the joint update.
    bootstrap_timeout: Pendulum only ever ends on its 200-step time limit, so add gamma * V(s_200)
        instead of treating the limit as a real terminal state.
    """
    env = gym.make("Pendulum-v1")
    obs_rms = RunningMeanStd(shape=(3,))
    rew_scaler = RewardScaler(gamma=gamma)

    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_continuous_ac(init_key, obs_dim=3, act_dim=1)
    opt_state = init_adam(params)
    critic_opt = init_adam(params["critic"])

    obs, _ = env.reset(seed=seed)
    obs_rms.update(obs)

    ep_ret_raw = 0.0
    completed_returns = []
    eval_steps, eval_returns, ev_hist, adv_std_hist, real_ev_hist = [], [], [], [], []

    rng = np.random.default_rng(seed)
    num_updates = total_steps // rollout_len
    for upd in range(1, num_updates + 1):
        np_params = to_numpy_tree(params)
        std_np = np.exp(np_params["log_std"])
        b_obs = np.zeros((rollout_len, 3), dtype=np.float32)
        b_act = np.zeros((rollout_len, 1), dtype=np.float32)
        b_rew = np.zeros((rollout_len,), dtype=np.float32)
        b_done = np.zeros((rollout_len,), dtype=np.float32)
        b_val = np.zeros((rollout_len,), dtype=np.float32)
        real_rew = np.zeros((rollout_len,), dtype=np.float32)
        raw_rew = np.zeros((rollout_len,), dtype=np.float32)
        b_theta = np.zeros((rollout_len,), dtype=np.float32)

        for t in range(rollout_len):
            b_theta[t] = env.unwrapped.state[0]
            norm_obs = obs_rms.normalize(obs)
            mean_np = mlp_forward_np(np_params["actor"], norm_obs)
            act_np = (mean_np + std_np * rng.standard_normal(mean_np.shape)).astype(np.float32)
            val = float(mlp_forward_np(np_params["critic"], norm_obs)[0])
            env_act = np.clip(act_np, -2.0, 2.0)
            next_obs, rew, terminated, truncated, _ = env.step(env_act)
            done = terminated or truncated

            b_obs[t] = norm_obs
            b_act[t] = act_np
            b_rew[t] = real_rew[t] = rew_scaler.scale(float(rew), done)
            raw_rew[t] = float(rew)
            if truncated and bootstrap_timeout:
                b_rew[t] += gamma * float(mlp_forward_np(np_params["critic"], obs_rms.normalize(next_obs))[0])
            b_done[t] = float(done)
            b_val[t] = val
            ep_ret_raw += float(rew)

            if done:
                completed_returns.append(ep_ret_raw)
                ep_ret_raw = 0.0
                obs, _ = env.reset(seed=seed * 10000 + upd * rollout_len + t)
            else:
                obs = next_obs
            obs_rms.update(obs)

        next_val = jnp.asarray(
            float(mlp_forward_np(np_params["critic"], obs_rms.normalize(obs))[0]),
            dtype=jnp.float32,
        )
        adv, ret = compute_gae(
            jnp.asarray(b_rew),
            jnp.asarray(b_val),
            jnp.asarray(b_done),
            next_val,
            gamma,
            gae_lambda,
        )
        # Multiple critic-assisted A2C steps? Keep 1 pure on-policy step for A2C,
        # and let critic catch up cleanly via 1 step to reveal lambda bias-variance directly.
        cur_lr = lr * (1.0 - (upd - 1) / num_updates)
        params, opt_state, _, _ = a2c_update(
            params, opt_state, jnp.asarray(b_obs), jnp.asarray(b_act), adv, ret, cur_lr
        )
        for _ in range(extra_critic_steps):
            critic, critic_opt = critic_update(params["critic"], critic_opt, jnp.asarray(b_obs), ret, cur_lr)
            params = {**params, "critic": critic}

        ev = explained_variance(b_val, np.asarray(ret))
        eval_steps.append(upd * rollout_len)
        eval_returns.append(float(np.mean(completed_returns[-5:])) if completed_returns else -1600.0)
        ev_hist.append(ev)
        adv_std_hist.append(float(np.std(np.asarray(adv))))
        # Same critic, scored on rewards actually collected before the time limit (no critic in the target).
        real_ret = np.zeros(rollout_len)
        running = 0.0
        for t in reversed(range(rollout_len)):
            running = real_rew[t] + gamma * (1.0 - b_done[t]) * running
            real_ret[t] = running
        real_ev_hist.append(explained_variance(b_val, real_ret))
        if recorder is not None:
            recorder(upd, np_params, obs_rms, rew_scaler, b_theta.reshape(-1, 200), raw_rew.reshape(-1, 200))

    env.close()
    return {
        "seed": seed,
        "steps": eval_steps,
        "mean_return": eval_returns,
        "explained_variance": ev_hist,
        "adv_std": adv_std_hist,
        "real_explained_variance": real_ev_hist,
        "final_10_mean": float(np.mean(eval_returns[-10:])),
        "final_ev": float(np.mean(ev_hist[-10:])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 02: Actor-Critic + GAE lambda sweep in pure JAX")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda in [0, 1]")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--all", action="store_true", help="Run all 3 lambdas (0.0, 0.95, 1.0)")
    args = parser.parse_args()

    t0 = time.time()
    lambdas = [0.0, 0.95, 1.0] if args.all else [args.gae_lambda]
    out_path = RUNS_DIR / "results.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for lam in lambdas:
        name = f"gae_lambda_{lam:.2f}"
        runs = [run_single_seed(s, gae_lambda=lam) for s in args.seeds]
        finals = [r["final_10_mean"] for r in runs]
        evs = [r["final_ev"] for r in runs]
        adv_stds = [float(np.mean(r["adv_std"])) for r in runs]
        summary[name] = {
            "gae_lambda": lam,
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals)),
            "final_ev_mean": float(np.mean(evs)),
            "mean_adv_std": float(np.mean(adv_stds)),
            "runs": runs,
        }
        print(
            f"[02_gae_a2c] {name:18s} | final_10={np.mean(finals):7.1f} ± {np.std(finals):5.1f} "
            f"| EV={np.mean(evs):5.2f} | adv_std={np.mean(adv_stds):5.2f}"
        )
    save_json(out_path, summary)
    print(f"Saved to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
