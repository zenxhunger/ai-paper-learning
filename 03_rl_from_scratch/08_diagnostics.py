#!/usr/bin/env python3
"""Module 08 diagnostics: on the car, does a small lambda give steadier but more biased updates?

Snapshots: seeds 0-4, the three Critic groups of 08_critic_cartpole.py (lambda 0 / 0.95 / 1, with the
time-limit bootstrap), rounds 20 / 40 / 60, taken at the start of the round: 45 (actor, critic) pairs.
Each training run is replayed and checked against runs/08_critic_cartpole/results.json.

For every snapshot, with the SAME actor, the SAME critic and the SAME episodes:
  batches    2,000 episodes (500-step limit, bootstrap with V at the limit) in 400 batches of 5.
             Each batch gives one policy gradient per lambda, weighted by the GAE advantage, exactly
             as in training (no normalisation).
  reference  4,000 more episodes played on to 1,000 steps. Only the actions of the first 500 steps
             enter the gradient; their weight is the actually collected discounted return (to step
             1,000, gamma = 0.99, so the cut-off is worth < 0.7%) minus V(s), the critic only reducing
             noise. Averaged over 800 batches of 5. Its two halves are compared as a reliability check.
  stability  mean pairwise cosine between the 400 batch gradients            (how alike two batches are)
  (gradients are summed over the steps of a batch, not averaged: see batch_grads)
  accuracy   cosine between the mean of the 400 batch gradients and the reference  (systematic bias)
  single     mean cosine between one batch gradient and the reference          (what one update gets)

The environment is a vectorised copy of Gymnasium's CartPole-v1 (checked against it at start-up).
Writes runs/08_critic_cartpole/diagnostics.json.
Usage: .venv/bin/python 08_diagnostics.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from jax_rl_core import mlp_forward, mlp_forward_np, save_json

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "08_critic_cartpole"
_spec = importlib.util.spec_from_file_location("critic08", ROOT / "08_critic_cartpole.py")
m8 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m8)

GAMMA, LAMBDAS = m8.GAMMA, (0.0, 0.95, 1.0)
SEEDS, ROUNDS = range(5), (20, 40, 60)
N_BATCHES, REF_BATCHES, LIMIT, REF_LIMIT = 400, 800, 500, 1000


class VecCartPole:
    """Gymnasium CartPole-v1 dynamics for many episodes at once (euler, float64 state)."""
    g, mc, mp, half, f, tau = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
    theta_max, x_max = 12 * 2 * math.pi / 360, 2.4

    def __init__(self, n: int, rng: np.random.Generator):
        self.s = rng.uniform(-0.05, 0.05, size=(n, 4))

    def step(self, act: np.ndarray) -> np.ndarray:
        x, xd, th, thd = self.s.T
        force = np.where(act == 1, self.f, -self.f)
        cos, sin = np.cos(th), np.sin(th)
        total, pml = self.mc + self.mp, self.mp * self.half
        temp = (force + pml * thd**2 * sin) / total
        thacc = (self.g * sin - cos * temp) / (self.half * (4.0 / 3.0 - self.mp * cos**2 / total))
        xacc = temp - pml * thacc * cos / total
        self.s = np.stack([x + self.tau * xd, xd + self.tau * xacc, th + self.tau * thd, thd + self.tau * thacc], 1)
        x, _, th, _ = self.s.T
        return (x < -self.x_max) | (x > self.x_max) | (th < -self.theta_max) | (th > self.theta_max)

    def obs(self) -> np.ndarray:
        return self.s.astype(np.float32)


def check_env() -> float:
    env, worst = gym.make("CartPole-v1"), 0.0
    rng = np.random.default_rng(0)
    for ep in range(20):
        obs, _ = env.reset(seed=ep)
        vec = VecCartPole(1, rng)
        vec.s = env.unwrapped.state.reshape(1, 4).astype(np.float64)
        done = False
        while not done:
            a = int(rng.integers(2))
            obs, _, term, trunc, _ = env.step(a)
            vterm = vec.step(np.array([a]))[0]
            worst = max(worst, float(np.abs(vec.obs()[0] - obs).max()))
            assert vterm == term, ep
            done = term or trunc
    env.close()
    return worst


def play(actor, n: int, limit: int, rng: np.random.Generator):
    """n episodes in parallel. Returns obs (n, limit+1, 4), actions (n, limit), length, failed."""
    env = VecCartPole(n, rng)
    obs = np.zeros((n, limit + 1, 4), np.float32)
    act = np.zeros((n, limit), np.int32)
    length = np.full(n, limit)
    failed = np.zeros(n, bool)
    alive = np.ones(n, bool)
    for t in range(limit):
        obs[:, t] = env.obs()
        lg = mlp_forward_np(actor, obs[:, t])
        a = (rng.random(n) < 1 / (1 + np.exp(lg[:, 0] - lg[:, 1]))).astype(np.int32)
        act[:, t] = a
        dead = env.step(a) & alive
        length[dead] = t + 1
        failed |= dead
        alive &= ~dead
        if not alive.any():
            obs[:, t + 1] = env.obs()
            break
    else:
        obs[:, limit] = env.obs()
    for i in np.where(failed)[0]:
        obs[i, length[i]:] = 0.0
    return obs, act, length, failed


def advantages(critic, obs, length, failed, lam: float) -> np.ndarray:
    """GAE over padded episodes; V at the 500-step limit bootstraps, a failure ends with 0."""
    n, T = obs.shape[0], obs.shape[1] - 1
    v = mlp_forward_np(critic, obs.reshape(-1, 4))[:, 0].reshape(n, T + 1)
    steps = np.arange(T)[None, :]
    inside = steps < length[:, None]
    nxt = v[:, 1:].copy()
    last = (steps == length[:, None] - 1)
    nxt[last & failed[:, None]] = 0.0
    delta = np.where(inside, 1.0 + GAMMA * nxt - v[:, :-1], 0.0)
    adv, run = np.zeros_like(delta), np.zeros(n)
    for t in reversed(range(T)):
        run = delta[:, t] + GAMMA * lam * run * inside[:, t]
        adv[:, t] = run
    return adv


@jax.jit
def batch_grads(actor, obs, act, weights, mask):
    """obs (L,4), act (L,), weights (k,L), mask (L,) -> (k, P) flat gradients, summed over steps.

    Training divides each batch by its number of steps. That only rescales one batch's gradient, so
    its direction (stability, single) is the same; but CartPole episodes differ in length, and averaging
    1/N-scaled batches would tilt the mean towards shorter episodes whenever the weights have an
    offset. Summing keeps the mean an unbiased estimate of the expected update direction."""
    def one(w):
        def loss(p):
            logp = jax.nn.log_softmax(mlp_forward(p, obs))[jnp.arange(act.shape[0]), act]
            return -jnp.sum(logp * w * mask)
        return ravel_pytree(jax.grad(loss)(actor))[0]
    return jax.vmap(one)(weights)


def grads_for(actor, obs, act, length, weights_list, n_batches: int, use: int) -> np.ndarray:
    """Split episodes into batches of 5; `use` = how many steps of each episode enter the gradient."""
    jactor = jax.tree_util.tree_map(jnp.asarray, actor)
    out = []
    cap = 5 * use
    for b in range(n_batches):
        idx = range(5 * b, 5 * b + 5)
        o, a, m, w = [], [], [], [[] for _ in weights_list]
        for i in idx:
            k = min(length[i], use)
            o.append(obs[i, :k]); a.append(act[i, :k])
            for j, wl in enumerate(weights_list):
                w[j].append(wl[i, :k])
        n = sum(len(x) for x in a)
        pad = cap - n
        O = np.concatenate(o + [np.zeros((pad, 4), np.float32)])
        A = np.concatenate(a + [np.zeros(pad, np.int32)])
        W = np.stack([np.concatenate(x + [np.zeros(pad)]) for x in w]).astype(np.float32)
        M = np.concatenate([np.ones(n, np.float32), np.zeros(pad, np.float32)])
        out.append(np.asarray(batch_grads(jactor, O, A, W, M)))
    return np.stack(out, 1)  # (k, n_batches, P)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def measure(actor, critic, rng) -> dict:
    obs, act, length, failed = play(actor, 5 * N_BATCHES, LIMIT, rng)
    W = [advantages(critic, obs, length, failed, lam) for lam in LAMBDAS]
    G = grads_for(actor, obs, act, length, W, N_BATCHES, LIMIT)  # (3, 400, P)

    robs, ract, rlen, rfail = play(actor, 5 * REF_BATCHES, REF_LIMIT, rng)
    v = mlp_forward_np(critic, robs[:, :LIMIT].reshape(-1, 4))[:, 0].reshape(len(rlen), LIMIT)
    inside = np.arange(REF_LIMIT)[None, :] < rlen[:, None]
    ret, run = np.zeros((len(rlen), REF_LIMIT)), np.zeros(len(rlen))
    for t in reversed(range(REF_LIMIT)):
        run = np.where(inside[:, t], 1.0 + GAMMA * run, 0.0)
        ret[:, t] = run
    R = grads_for(actor, robs, ract, rlen, [ret[:, :LIMIT] - v], REF_BATCHES, LIMIT)[0]
    ref = unit(R.mean(0))
    halves = float(unit(R[::2].mean(0)) @ unit(R[1::2].mean(0)))

    z = unit(G)
    s = z.sum(1)
    stability = ((s * s).sum(1) - N_BATCHES) / (N_BATCHES * (N_BATCHES - 1))
    accuracy = unit(G.mean(1)) @ ref
    single = (z @ ref).mean(1)
    return {"stability": stability.tolist(), "accuracy": accuracy.tolist(), "single": single.tolist(),
            "reference_halves": halves, "mean_length": float(length.mean()), "full_share": float((~failed).mean())}


def main() -> None:
    t0 = time.time()
    err = check_env()
    print(f"vectorised CartPole vs Gymnasium, max obs difference {err:.2e}")
    ref = json.loads((RUNS / "results.json").read_text())
    rows = []
    for lam in LAMBDAS:
        logged = {r["seed"]: r for r in ref[f"lambda_{lam:g}"]["runs"]}
        for seed in SEEDS:
            snaps = {r: None for r in ROUNDS}
            run = m8.run_single_seed(seed, lam, snapshots=snaps)
            assert run["mean_return"] == logged[seed]["mean_return"], (lam, seed)
            for rnd, (actor, critic) in snaps.items():
                res = measure(actor, critic, np.random.default_rng(1000 * seed + rnd))
                rows.append({"group": lam, "seed": seed, "round": rnd, **res})
                print(f"lambda {lam:g} seed {seed} round {rnd}: stab {np.round(res['stability'], 2)} "
                      f"acc {np.round(res['accuracy'], 2)} single {np.round(res['single'], 2)} "
                      f"ref halves {res['reference_halves']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    a = {k: np.array([r[k] for r in rows]) for k in ("stability", "accuracy", "single")}
    summary = {k: v.mean(0).tolist() for k, v in a.items()}
    summary["snapshots"] = len(rows)
    summary["opposite_accuracy"] = (a["accuracy"] < 0).sum(0).tolist()
    summary["single_095_beats_1"] = int((a["single"][:, 1] > a["single"][:, 2]).sum())
    summary["single_095_beats_0"] = int((a["single"][:, 1] > a["single"][:, 0]).sum())
    summary["reference_halves_mean"] = float(np.mean([r["reference_halves"] for r in rows]))
    print(json.dumps(summary, indent=1))
    save_json(RUNS / "diagnostics.json", {"lambdas": LAMBDAS, "summary": summary, "snapshots": rows, "env_check": err})


if __name__ == "__main__":
    main()
