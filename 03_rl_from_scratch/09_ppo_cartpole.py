#!/usr/bin/env python3
"""Module 09: PPO on the car (CartPole-v1), changing one thing from the best car of module 08.

Module 08's lambda = 1 car (a Critic V(s), GAE with lambda = 1, the 500-step limit bootstrapped) updates its
policy once per round. Here the policy goes over the same 5 episodes `epochs` times (full batch each time),
with the importance ratio rho = pi_new(a|s) / pi_old(a|s), so the update still estimates the gradient of the
policy that played:
  clip None   loss = -mean(rho * A)                                   (reuse without a limit)
  clip eps    loss = -mean(min(rho * A, clip(rho, 1-eps, 1+eps) * A))  (PPO)
With epochs = 1 both are exactly module 08 (rho = 1, same gradient). Everything else is module 08's: same
actor and critic, Adam lr 3e-3 for the actor, critic lr 1e-3 with 21 steps per round, 5 episodes per round,
120 rounds, same reset seeds and action-sampling stream, so seed k starts identically in every module.

Per round it also logs, between the policy that played and the policy after the epochs, on the round's steps:
  kl        mean of (rho - 1 - log rho)         (approximate KL)
  out       share of steps with |rho - 1| > 0.2   (how much moved beyond PPO's default range)
Usage: .venv/bin/python 09_ppo_cartpole.py [--seeds 0 1 2 3 4] [--epochs 10] [--lr 3e-3] [--clip 0.2 | --no-clip]
Writes runs/09_ppo_cartpole/<group>.json, e.g. epochs10_clip0.2.json (merged by seed).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from functools import partial
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np

from jax_rl_core import adam_update, init_adam, init_mlp, mlp_forward, mlp_forward_np, save_json, to_numpy_tree

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "09_ppo_cartpole"
_spec = importlib.util.spec_from_file_location("critic08", ROOT / "08_critic_cartpole.py")
m8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m8)
LAM, MAX_LEN = 1.0, m8.MAX_LEN


@jax.jit
def log_probs(params, obs, actions):
    return jax.nn.log_softmax(mlp_forward(params, obs), axis=-1)[jnp.arange(actions.shape[0]), actions]


@partial(jax.jit, static_argnames=("use_clip",))
def actor_epoch(params, opt_state, obs, actions, weights, mask, old_logp, lr, clip_eps, use_clip: bool):
    n = jnp.maximum(jnp.sum(mask), 1.0)

    def loss_fn(p):
        ratio = jnp.exp(log_probs(p, obs, actions) - old_logp)
        if use_clip:
            obj = jnp.minimum(ratio * weights, jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * weights)
        else:
            obj = ratio * weights
        return -jnp.sum(obj * mask) / n

    grads = jax.grad(loss_fn)(params)
    new_params, new_opt, gnorm = adam_update(params, grads, opt_state, lr=lr, max_grad_norm=0.0)
    return new_params, new_opt, gnorm


@jax.jit
def drift(params, obs, actions, mask, old_logp):
    log_ratio = log_probs(params, obs, actions) - old_logp
    ratio = jnp.exp(log_ratio)
    n = jnp.maximum(jnp.sum(mask), 1.0)
    kl = jnp.sum(((ratio - 1.0) - log_ratio) * mask) / n
    out = jnp.sum((jnp.abs(ratio - 1.0) > 0.2) * mask) / n
    return kl, out


def run_single_seed(seed: int, epochs: int, clip_eps: float | None, num_updates: int = 120, episodes_per_batch: int = 5,
                    lr: float = 3e-3, critic_lr: float = 1e-3, extra_critic_steps: int = 20) -> dict:
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)  # identical to modules 01 and 08
    actor = init_mlp(init_key, [4, 64, 64, 2], orthogonal=True, out_scale=0.01)
    key, critic_key = jax.random.split(key)
    critic = init_mlp(critic_key, [4, 64, 64, 1], orthogonal=True, out_scale=1.0)
    a_opt, c_opt = init_adam(actor), init_adam(critic)
    rng = np.random.default_rng(seed)
    use_clip = clip_eps is not None

    hist = {"mean_return": [], "kl": [], "out": [], "outcomes": []}
    for upd in range(num_updates):
        np_actor, np_critic = to_numpy_tree(actor), to_numpy_tree(critic)
        obs_l, act_l, adv_l, tgt_l, scores, ends = [], [], [], [], [], []
        for ep in range(episodes_per_batch):
            obs, _ = env.reset(seed=seed * 10000 + upd * episodes_per_batch + ep)
            e_obs, e_act, e_rew = [], [], []
            done = False
            while not done:
                logits = mlp_forward_np(np_actor, np.asarray(obs, dtype=np.float32))
                probs = np.exp(logits - np.max(logits))
                probs /= probs.sum()
                act = int(rng.choice(2, p=probs))
                nxt, rew, terminated, truncated, _ = env.step(act)
                done = terminated or truncated
                e_obs.append(obs)
                e_act.append(act)
                e_rew.append(float(rew))
                obs = nxt
            e_obs = np.asarray(e_obs, dtype=np.float32)
            rew = np.asarray(e_rew, dtype=np.float32)
            values = mlp_forward_np(np_critic, e_obs)[:, 0]
            last_v = 0.0 if terminated else float(mlp_forward_np(np_critic, np.asarray(obs, dtype=np.float32))[0])
            adv = m8.gae(rew, values, last_v, LAM)
            obs_l.append(e_obs)
            act_l.append(np.asarray(e_act, dtype=np.int32))
            adv_l.append(adv)
            tgt_l.append(adv + values)
            scores.append(len(e_rew))
            ends.append(m8.outcome(np.asarray(obs), bool(terminated)))

        n = sum(len(o) for o in obs_l)
        pad = lambda arrs, shape, dtype: np.concatenate([np.concatenate(arrs), np.zeros((MAX_LEN - n, *shape), dtype)])
        o = jnp.asarray(pad(obs_l, (4,), np.float32))
        a = jnp.asarray(pad(act_l, (), np.int32))
        w = jnp.asarray(pad(adv_l, (), np.float32))
        tgt = jnp.asarray(pad(tgt_l, (), np.float32))
        mask = jnp.asarray(np.concatenate([np.ones(n, np.float32), np.zeros(MAX_LEN - n, np.float32)]))
        old_logp = log_probs(actor, o, a)
        for _ in range(epochs):
            actor, a_opt, _ = actor_epoch(actor, a_opt, o, a, w, mask, old_logp, lr, clip_eps or 0.0, use_clip)
        for _ in range(1 + extra_critic_steps):
            critic, c_opt, _ = m8.critic_step(critic, c_opt, o, tgt, mask, critic_lr)
        kl, out = drift(actor, o, a, mask, old_logp)

        hist["mean_return"].append(float(np.mean(scores)))
        hist["kl"].append(float(kl))
        hist["out"].append(float(out))
        hist["outcomes"].append(ends)
    env.close()
    m = hist["mean_return"]
    return {"seed": seed, "epochs": epochs, "clip": clip_eps, **hist, "final_20_mean": float(np.mean(m[-20:])), "auc": float(np.mean(m))}


def group_name(epochs: int, clip_eps: float | None) -> str:
    return f"epochs{epochs}_" + ("noclip" if clip_eps is None else f"clip{clip_eps:g}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=3e-3, help="actor learning rate (module 08 uses 3e-3)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--clip", type=float)
    g.add_argument("--no-clip", action="store_true")
    args = ap.parse_args()
    clip_eps = None if args.no_clip else args.clip
    name = group_name(args.epochs, clip_eps) + ("" if args.lr == 3e-3 else f"_lr{args.lr:g}")
    out = RUNS_DIR / f"{name}.json"  # one file per group, so groups can run in parallel
    t0 = time.time()
    old = {r["seed"]: r for r in json.loads(out.read_text())["runs"]} if out.exists() else {}
    for s in args.seeds:
        old[s] = r = run_single_seed(s, args.epochs, clip_eps, lr=args.lr)
        print(f"{name} seed {s}: auc {r['auc']:.1f} final20 {r['final_20_mean']:.1f} "
              f"max kl {max(r['kl']):.3f} ({time.time() - t0:.0f}s)", flush=True)
    save_json(out, {"epochs": args.epochs, "clip": clip_eps, "lambda": LAM, "lr": args.lr, "runs": [old[k] for k in sorted(old)]})
    print(f"saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
