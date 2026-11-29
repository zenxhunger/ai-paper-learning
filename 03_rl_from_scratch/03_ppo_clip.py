#!/usr/bin/env python3
"""Module 03: Clipped PPO from scratch in pure JAX (Schulman et al., 2017).

Verifies Concepts 8-9 on CartPole-v1 (5 random seeds) with K=10 reuse epochs per batch:
  - no_clip  (clip_eps=0 -> policy cliff / distribution drift collapse!)
  - clip_0.1 (tight safety rope)
  - clip_0.2 (paper optimum)
  - clip_0.5 (loose rope)

Logs the 4 core RL debugging dashboards:
  episode_return, approx_kl, clipfrac, entropy, explained_variance.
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

from jax_rl_core import (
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

RUNS_DIR = Path(__file__).resolve().parent / "runs" / "03_ppo_clip"


def init_discrete_ac(key: jax.Array, obs_dim: int, act_dim: int, orthogonal: bool = True) -> dict:
    k1, k2 = jax.random.split(key)
    return {
        "actor": init_mlp(k1, [obs_dim, 64, 64, act_dim], orthogonal=orthogonal, out_scale=0.01),
        "critic": init_mlp(k2, [obs_dim, 64, 64, 1], orthogonal=orthogonal, out_scale=1.0),
    }


@jax.jit
def act_discrete(params, obs, key):
    logits = mlp_forward(params["actor"], obs)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    action = jax.random.categorical(key, logits)
    logp = log_probs[action]
    val = mlp_forward(params["critic"], obs)[0]
    return action, logp, val


@partial(jax.jit, static_argnames=("use_clip", "adv_norm", "max_grad_norm"))
def ppo_minibatch_step(
    params,
    opt_state,
    obs,
    actions,
    old_logp,
    advantages,
    returns,
    lr,
    clip_eps,
    use_clip: bool = True,
    adv_norm: bool = True,
    max_grad_norm: float = 0.5,
):
    if adv_norm:
        adv = (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + 1e-8)
    else:
        adv = advantages

    def loss_fn(p):
        logits = mlp_forward(p["actor"], obs)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        probs = jnp.exp(log_probs)
        new_logp = log_probs[jnp.arange(actions.shape[0]), actions]
        log_ratio = new_logp - old_logp
        ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))

        # Approximate KL & fraction of samples hitting the clip fence
        approx_kl = jnp.mean((ratio - 1.0) - log_ratio)
        if use_clip:
            pg1 = -adv * ratio
            pg2 = -adv * jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
            clipfrac = jnp.mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32))
        else:
            # Unclipped multi-epoch surrogate: invites distribution drift & cliff collapse
            pg_loss = jnp.mean(-adv * ratio)
            clipfrac = jnp.array(0.0, dtype=jnp.float32)

        values = mlp_forward(p["critic"], obs).squeeze(-1)
        vf_loss = 0.5 * jnp.mean((values - returns) ** 2)
        entropy = -jnp.mean(jnp.sum(probs * log_probs, axis=-1))
        total_loss = pg_loss + 0.5 * vf_loss - 0.01 * entropy
        return total_loss, (approx_kl, clipfrac, entropy)

    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
    new_params, new_opt, gnorm = adam_update(
        params, grads, opt_state, lr=lr, max_grad_norm=max_grad_norm
    )
    approx_kl, clipfrac, entropy = aux
    return new_params, new_opt, approx_kl, clipfrac, entropy, gnorm


def run_ppo_cartpole(
    seed: int,
    clip_eps: float,
    use_clip: bool = True,
    total_steps: int = 50_000,
    rollout_len: int = 512,
    update_epochs: int = 10,
    num_minibatches: int = 4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    lr: float = 1e-3,
    anneal_lr: bool = True,
) -> dict:
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_discrete_ac(init_key, obs_dim=4, act_dim=2, orthogonal=True)
    opt_state = init_adam(params)

    obs, _ = env.reset(seed=seed)
    ep_ret = 0.0
    completed = []
    hist = {"steps": [], "mean_return": [], "approx_kl": [], "clipfrac": [], "entropy": [], "ev": []}

    num_updates = total_steps // rollout_len
    mb_size = rollout_len // num_minibatches

    rng_env = np.random.default_rng(seed)
    for upd in range(1, num_updates + 1):
        np_params = to_numpy_tree(params)
        b_obs = np.zeros((rollout_len, 4), dtype=np.float32)
        b_act = np.zeros((rollout_len,), dtype=np.int32)
        b_logp = np.zeros((rollout_len,), dtype=np.float32)
        b_rew = np.zeros((rollout_len,), dtype=np.float32)
        b_done = np.zeros((rollout_len,), dtype=np.float32)
        b_val = np.zeros((rollout_len,), dtype=np.float32)

        for t in range(rollout_len):
            obs_f = np.asarray(obs, dtype=np.float32)
            logits = mlp_forward_np(np_params["actor"], obs_f)
            lse = np.log(np.sum(np.exp(logits - np.max(logits)))) + np.max(logits)
            log_probs = logits - lse
            probs = np.exp(log_probs)
            act = int(rng_env.choice(2, p=probs))
            logp = float(log_probs[act])
            val = float(mlp_forward_np(np_params["critic"], obs_f)[0])
            next_obs, rew, terminated, truncated, _ = env.step(act)
            done = terminated or truncated

            b_obs[t] = obs_f
            b_act[t] = act
            b_logp[t] = logp
            b_rew[t] = float(rew)
            b_done[t] = float(done)
            b_val[t] = val
            ep_ret += float(rew)

            if done:
                completed.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset(seed=seed * 10000 + upd * rollout_len + t)
            else:
                obs = next_obs

        next_val = jnp.asarray(
            float(mlp_forward_np(np_params["critic"], np.asarray(obs, dtype=np.float32))[0]),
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

        cur_lr = lr * (1.0 - (upd - 1) / num_updates) if anneal_lr else lr
        kls, cfs, ents = [], [], []
        rng = np.random.default_rng(seed * 1000 + upd)
        for _ in range(update_epochs):
            inds = rng.permutation(rollout_len)
            for start in range(0, rollout_len, mb_size):
                mb = inds[start : start + mb_size]
                params, opt_state, kl, cf, ent, _ = ppo_minibatch_step(
                    params,
                    opt_state,
                    jnp.asarray(b_obs[mb]),
                    jnp.asarray(b_act[mb]),
                    jnp.asarray(b_logp[mb]),
                    adv[mb],
                    ret[mb],
                    cur_lr,
                    clip_eps,
                    use_clip=use_clip,
                    adv_norm=True,
                    max_grad_norm=0.5,
                )
                kls.append(float(kl))
                cfs.append(float(cf))
                ents.append(float(ent))

        hist["steps"].append(upd * rollout_len)
        hist["mean_return"].append(float(np.mean(completed[-10:])) if completed else ep_ret)
        hist["approx_kl"].append(float(np.mean(kls)))
        hist["clipfrac"].append(float(np.mean(cfs)))
        hist["entropy"].append(float(np.mean(ents)))
        hist["ev"].append(explained_variance(b_val, np.asarray(ret)))

    env.close()
    peak = float(np.max(hist["mean_return"]))
    final = float(np.mean(hist["mean_return"][-10:]))
    return {
        "seed": seed,
        **hist,
        "peak_return": peak,
        "final_10_mean": final,
        "max_approx_kl": float(np.max(hist["approx_kl"])),
        "mean_clipfrac": float(np.mean(hist["clipfrac"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 03: PPO Clip vs No-Clip in pure JAX")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="Clip epsilon (0 = disable clip)")
    parser.add_argument("--no-clip", action="store_true", help="Disable PPO clipping (reproduce policy cliff)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--all", action="store_true", help="Run all 4 groups (no_clip, 0.1, 0.2, 0.5)")
    args = parser.parse_args()

    t0 = time.time()
    if args.all:
        configs = [
            ("no_clip", 0.0, False),
            ("clip_0.1", 0.1, True),
            ("clip_0.2", 0.2, True),
            ("clip_0.5", 0.5, True),
        ]
    elif args.no_clip or args.clip_eps <= 0.0:
        configs = [("no_clip", 0.0, False)]
    else:
        configs = [(f"clip_{args.clip_eps:g}", args.clip_eps, True)]

    out_path = RUNS_DIR / "results.json"
    summary = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for name, eps, use_clip in configs:
        runs = [run_ppo_cartpole(s, clip_eps=eps, use_clip=use_clip) for s in args.seeds]
        finals = [r["final_10_mean"] for r in runs]
        peaks = [r["peak_return"] for r in runs]
        kls = [r["max_approx_kl"] for r in runs]
        cfs = [r["mean_clipfrac"] for r in runs]
        summary[name] = {
            "clip_eps": eps,
            "use_clip": use_clip,
            "final_mean": float(np.mean(finals)),
            "final_std": float(np.std(finals)),
            "peak_mean": float(np.mean(peaks)),
            "max_kl_median": float(np.median(kls)),
            "mean_clipfrac": float(np.mean(cfs)),
            "runs": runs,
        }
        print(
            f"[03_ppo_clip] {name:10s} | peak={np.mean(peaks):5.1f} -> final={np.mean(finals):5.1f} ± {np.std(finals):5.1f} "
            f"| max_KL(med)={np.median(kls):6.3f} | clipfrac={np.mean(cfs)*100:4.1f}%"
        )
    save_json(out_path, summary)
    print(f"Saved to {out_path} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
