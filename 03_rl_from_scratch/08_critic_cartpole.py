#!/usr/bin/env python3
"""Module 08: a Critic on the car (CartPole-v1), changing one thing from the green car.

The green car of module 01 (gamma=0.99) weights each action by G - b, where b is the mean return
of the round. Here b becomes a second network V(s) that looks at the state, and the weight is the
GAE advantage A with lambda in {0, 0.95, 1}. Everything else is the green car's: same actor, same
initial parameters, 5 episodes per round, 120 rounds, Adam lr 3e-3, the same reset seeds and the
same action-sampling random stream, so seed k here and seed k of module 01 start identically.

The 500-step limit is a time limit, not a failure: there the return is bootstrapped with V of the
last state; only a real failure (pole or track) ends with V = 0. This needs gamma < 1, otherwise a
state that can balance forever has no finite value.

Critic: same MLP shape, its own Adam (lr 1e-3), fitted to R = A + V for 1 + extra_critic_steps
full-batch steps per round (targets fixed within the round).

Usage: .venv/bin/python 08_critic_cartpole.py [--seeds 0 1 2 3 4] [--lambdas 0 0.95 1] [--no-bootstrap]
Writes runs/08_critic_cartpole/results.json (merged by group).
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

from jax_rl_core import adam_update, explained_variance, init_adam, init_mlp, mlp_forward, mlp_forward_np, save_json, to_numpy_tree

RUNS_DIR = Path(__file__).resolve().parent / "runs" / "08_critic_cartpole"
GAMMA = 0.99
MAX_LEN = 5 * 500


@jax.jit
def actor_step(params, opt_state, obs, actions, weights, mask, lr):
    def loss_fn(p):
        logp = jax.nn.log_softmax(mlp_forward(p, obs), axis=-1)[jnp.arange(actions.shape[0]), actions]
        return -jnp.sum(logp * weights * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt, gnorm = adam_update(params, grads, opt_state, lr=lr, max_grad_norm=0.0)
    return new_params, new_opt, gnorm


@jax.jit
def critic_step(params, opt_state, obs, targets, mask, lr):
    def loss_fn(p):
        v = mlp_forward(p, obs)[:, 0]
        return jnp.sum(((v - targets) ** 2) * mask) / jnp.maximum(jnp.sum(mask), 1.0)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    new_params, new_opt, _ = adam_update(params, grads, opt_state, lr=lr, max_grad_norm=0.0)
    return new_params, new_opt, loss


def gae(rewards: np.ndarray, values: np.ndarray, last_value: float, lam: float) -> np.ndarray:
    """values[t] = V(s_t); last_value = V(s_T) (0 after a real failure)."""
    nxt = np.append(values[1:], last_value)
    delta = rewards + GAMMA * nxt - values
    adv = np.zeros_like(delta)
    run = 0.0
    for t in reversed(range(len(delta))):
        run = delta[t] + GAMMA * lam * run
        adv[t] = run
    return adv


def discounted(rewards: np.ndarray) -> np.ndarray:
    out, run = np.zeros_like(rewards), 0.0
    for t in reversed(range(len(rewards))):
        run = rewards[t] + GAMMA * run
        out[t] = run
    return out


def outcome(obs_last: np.ndarray, terminated: bool) -> str:
    if not terminated:
        return "full"
    return "track" if abs(float(obs_last[0])) > 2.4 else "pole"


def run_single_seed(seed: int, lam: float, num_updates: int = 120, episodes_per_batch: int = 5,
                    lr: float = 3e-3, critic_lr: float = 1e-3, extra_critic_steps: int = 20,
                    bootstrap_timeout: bool = True, snapshots: dict | None = None) -> dict:
    """snapshots: {round: None} to fill with (actor, critic) as numpy trees at the start of that round."""
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)  # identical to module 01, so the actor starts the same
    actor = init_mlp(init_key, [4, 64, 64, 2], orthogonal=True, out_scale=0.01)
    key, critic_key = jax.random.split(key)
    critic = init_mlp(critic_key, [4, 64, 64, 1], orthogonal=True, out_scale=1.0)
    a_opt, c_opt = init_adam(actor), init_adam(critic)
    rng = np.random.default_rng(seed)

    hist = {"mean_return": [], "grad_norm": [], "ev_target": [], "ev_actual": [], "outcomes": []}
    for upd in range(num_updates):
        np_actor, np_critic = to_numpy_tree(actor), to_numpy_tree(critic)
        if snapshots is not None and upd + 1 in snapshots:
            snapshots[upd + 1] = (np_actor, np_critic)
        obs_l, act_l, adv_l, tgt_l, val_l, actual_l, scores, ends = [], [], [], [], [], [], [], []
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
            last_v = 0.0 if terminated or not bootstrap_timeout else float(mlp_forward_np(np_critic, np.asarray(obs, dtype=np.float32))[0])
            adv = gae(rew, values, last_v, lam)
            obs_l.append(e_obs)
            act_l.append(np.asarray(e_act, dtype=np.int32))
            adv_l.append(adv)
            tgt_l.append(adv + values)
            val_l.append(values)
            actual_l.append(discounted(rew))  # what was actually collected, no critic in it
            scores.append(len(e_rew))
            ends.append(outcome(np.asarray(obs), bool(terminated)))

        n = sum(len(o) for o in obs_l)
        pad = lambda arrs, shape, dtype: np.concatenate([np.concatenate(arrs), np.zeros((MAX_LEN - n, *shape), dtype)])
        o = jnp.asarray(pad(obs_l, (4,), np.float32))
        a = jnp.asarray(pad(act_l, (), np.int32))
        w = jnp.asarray(pad(adv_l, (), np.float32))
        tgt = jnp.asarray(pad(tgt_l, (), np.float32))
        mask = jnp.asarray(np.concatenate([np.ones(n, np.float32), np.zeros(MAX_LEN - n, np.float32)]))
        actor, a_opt, gnorm = actor_step(actor, a_opt, o, a, w, mask, lr)
        for _ in range(1 + extra_critic_steps):
            critic, c_opt, _ = critic_step(critic, c_opt, o, tgt, mask, critic_lr)

        v = np.concatenate(val_l)
        hist["mean_return"].append(float(np.mean(scores)))
        hist["grad_norm"].append(float(gnorm))
        hist["ev_target"].append(float(explained_variance(v, np.concatenate(tgt_l))))
        hist["ev_actual"].append(float(explained_variance(v, np.concatenate(actual_l))))
        hist["outcomes"].append(ends)
    env.close()
    m = hist["mean_return"]
    return {"seed": seed, "lambda": lam, "bootstrap_timeout": bootstrap_timeout, **hist, "final_20_mean": float(np.mean(m[-20:])), "auc": float(np.mean(m))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 0.95, 1.0])
    ap.add_argument("--no-bootstrap", action="store_true", help="control: treat the 500-step limit as a failure, like module 01")
    args = ap.parse_args()
    out = RUNS_DIR / "results.json"
    summary = json.loads(out.read_text()) if out.exists() else {}
    t0 = time.time()
    for lam in args.lambdas:
        name = f"lambda_{lam:g}" + ("_no_bootstrap" if args.no_bootstrap else "")
        runs = {r["seed"]: r for r in summary.get(name, {}).get("runs", [])}
        for s in args.seeds:
            runs[s] = run_single_seed(s, lam, bootstrap_timeout=not args.no_bootstrap)
            r = runs[s]
            print(f"{name} seed {s}: auc {r['auc']:.1f} final20 {r['final_20_mean']:.1f} "
                  f"ev target/actual (last 20) {np.mean(r['ev_target'][-20:]):.2f}/{np.mean(r['ev_actual'][-20:]):.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        summary[name] = {"lambda": lam, "gamma": GAMMA, "bootstrap_timeout": not args.no_bootstrap, "runs": [runs[k] for k in sorted(runs)]}
    save_json(out, summary)
    print(f"saved {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
