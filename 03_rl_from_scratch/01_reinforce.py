#!/usr/bin/env python3
"""Module 01: REINFORCE from scratch in pure JAX (Williams, 1992).

Verifies Concepts 1-4 on CartPole-v1 across 5 random seeds:
  1. gamma=1.0, no baseline  (raw Monte Carlo -> high variance, huge grad norm)
  2. gamma=0.99, no baseline (shrinks weights; direction agreement is measured in 01_diagnostics.py)
  3. gamma=0.99, with batch mean baseline (unbiased variance reduction)
  4. gamma=1.0, with batch mean baseline (baseline only, no discount: completes the 2x2)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from jax_rl_core import (
    adam_update,
    init_adam,
    init_mlp,
    mlp_forward,
    mlp_forward_np,
    save_json,
    to_numpy_tree,
)

RUNS_DIR = Path(__file__).resolve().parent / "runs" / "01_reinforce"


@jax.jit
def sample_action(params, obs, key):
    logits = mlp_forward(params, obs)
    action = jax.random.categorical(key, logits)
    return action


@jax.jit
def reinforce_step(params, opt_state, obs, actions, weights, mask, lr):
    """Fixed-shape padded update so JAX compiles XLA ONCE instead of recompiling every episode length!"""
    def loss_fn(p):
        logits = mlp_forward(p, obs)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        chosen_logp = log_probs[jnp.arange(actions.shape[0]), actions]
        # Policy Gradient: maximize E[log pi(a|s) * weight] => minimize negative (masked mean)
        return -jnp.sum(chosen_logp * weights * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt, gnorm = adam_update(params, grads, opt_state, lr=lr, max_grad_norm=0.0)
    return new_params, new_opt, loss, gnorm


def discounted_returns(rewards: list[float], gamma: float) -> np.ndarray:
    out = np.zeros(len(rewards), dtype=np.float32)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def run_single_seed(
    seed: int,
    gamma: float,
    use_baseline: bool,
    num_updates: int = 120,
    episodes_per_batch: int = 5,
    lr: float = 3e-3,
    final_actor: list | None = None,
    recorder=None,
) -> dict:
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_mlp(init_key, [4, 64, 64, 2], orthogonal=True, out_scale=0.01)
    opt_state = init_adam(params)

    ep_returns_history = []
    grad_norms = []
    steps_history = []
    total_steps = 0

    rng = np.random.default_rng(seed)
    for upd in range(num_updates):
        np_params = to_numpy_tree(params)
        batch_obs, batch_act, batch_ret = [], [], []
        batch_ep_scores = []
        batch_ep_states = []

        for ep in range(episodes_per_batch):
            obs, _ = env.reset(seed=seed * 10000 + upd * episodes_per_batch + ep)
            ep_obs, ep_act, ep_rew = [], [], []
            done = False
            while not done:
                logits = mlp_forward_np(np_params, np.asarray(obs, dtype=np.float32))
                probs = np.exp(logits - np.max(logits))
                probs /= probs.sum()
                act = int(rng.choice(2, p=probs))
                next_obs, rew, terminated, truncated, _ = env.step(act)
                done = terminated or truncated
                ep_obs.append(obs)
                ep_act.append(act)
                ep_rew.append(float(rew))
                obs = next_obs
                total_steps += 1
            batch_obs.append(np.asarray(ep_obs, dtype=np.float32))
            batch_act.append(np.asarray(ep_act, dtype=np.int32))
            batch_ret.append(discounted_returns(ep_rew, gamma))
            batch_ep_scores.append(sum(ep_rew))
            batch_ep_states.append((np.asarray(ep_obs + [obs], dtype=np.float32), bool(terminated)))

        raw_obs = np.concatenate(batch_obs, axis=0)
        raw_act = np.concatenate(batch_act, axis=0)
        ret_arr = np.concatenate(batch_ret, axis=0)
        if use_baseline:
            # Subtract batch mean return as an action-independent baseline b
            weights = ret_arr - float(np.mean(ret_arr))
        else:
            weights = ret_arr

        # Pad to fixed capacity (episodes_per_batch * 500) so XLA compiles only ONCE
        max_len = episodes_per_batch * 500
        n = raw_obs.shape[0]
        pad_obs = np.zeros((max_len, 4), dtype=np.float32)
        pad_act = np.zeros((max_len,), dtype=np.int32)
        pad_w = np.zeros((max_len,), dtype=np.float32)
        pad_mask = np.zeros((max_len,), dtype=np.float32)
        pad_obs[:n] = raw_obs
        pad_act[:n] = raw_act
        pad_w[:n] = weights
        pad_mask[:n] = 1.0

        prev_params = params
        params, opt_state, _, gnorm = reinforce_step(
            params,
            opt_state,
            jnp.asarray(pad_obs),
            jnp.asarray(pad_act),
            jnp.asarray(pad_w),
            jnp.asarray(pad_mask),
            lr,
        )
        ep_returns_history.append(float(np.mean(batch_ep_scores)))
        grad_norms.append(float(gnorm))
        steps_history.append(total_steps)
        if recorder is not None:
            recorder(upd + 1, prev_params, params, weights, batch_ep_states)

    env.close()
    if final_actor is not None:
        final_actor.extend(to_numpy_tree(params))
    return {
        "seed": seed,
        "updates": list(range(1, num_updates + 1)),
        "steps": steps_history,
        "mean_return": ep_returns_history,
        "grad_norm": grad_norms,
        "final_20_mean": float(np.mean(ep_returns_history[-20:])),
        "median_grad_norm": float(np.median(grad_norms)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 01: REINFORCE in pure JAX")
    parser.add_argument("--gamma", type=float, default=1.0, help="Discount factor (e.g. 1.0 or 0.99)")
    parser.add_argument("--baseline", action="store_true", help="Subtract batch mean return as baseline")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--all", action="store_true", help="Run all 3 comparison groups together")
    args = parser.parse_args()

    t0 = time.time()
    if args.all:
        configs = [
            ("gamma1.0_no_baseline", 1.0, False),
            ("gamma0.99_no_baseline", 0.99, False),
            ("gamma0.99_with_baseline", 0.99, True),
            ("gamma1.0_with_baseline", 1.0, True),
        ]
    else:
        tag = f"gamma{args.gamma}_{'with' if args.baseline else 'no'}_baseline"
        configs = [(tag, args.gamma, args.baseline)]

    out_path = RUNS_DIR / "results.json"
    summary = {}
    if out_path.exists():
        import json
        summary = json.loads(out_path.read_text(encoding="utf-8"))

    for name, gamma, use_baseline in configs:
        runs = [run_single_seed(s, gamma=gamma, use_baseline=use_baseline) for s in args.seeds]
        finals = [r["final_20_mean"] for r in runs]
        gnorms = [r["median_grad_norm"] for r in runs]
        max_gnorms = [float(np.max(r["grad_norm"])) for r in runs]
        summary[name] = {
            "gamma": gamma,
            "use_baseline": use_baseline,
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals)),
            "median_grad_norm_mean": float(np.mean(gnorms)),
            "max_grad_norm_mean": float(np.mean(max_gnorms)),
            "runs": runs,
        }
        print(
            f"[01_reinforce] {name:25s} | final_20={np.mean(finals):6.1f} ± {np.std(finals):5.1f} "
            f"| grad_norm med={np.mean(gnorms):6.2f}, max={np.mean(max_gnorms):7.2f}"
        )
        for r in runs:
            milestones = [r["mean_return"][i] for i in (0, 29, 59, 89, 119)]
            m_str = " -> ".join(f"{v:5.1f}" for v in milestones)
            print(f"    seed {r['seed']}: upd[1/30/60/90/120] = {m_str} | final_20={r['final_20_mean']:5.1f}")

    save_json(out_path, summary)
    print(f"Saved to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
