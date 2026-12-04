#!/usr/bin/env python3
"""Module 01 diagnostics: what the score and grad-norm curves do (and do not) say.

1. outcomes   how each training episode ended: full 500 / pole fell / left the track
2. scale      grad norm vs. RMS of the weights vs. the parameter step Adam actually took
3. 20 seeds   re-check of the 5-seed ranking
4. agreement  same policy + same rollouts, four weightings (red, yellow, green, purple): mean pairwise cosine
              between gradients of independent 5-episode batches (1 = same direction, 0 = unrelated)

Writes runs/01_reinforce/diagnostics.json. Seeds 0-4 must reproduce results.json exactly.
"""
from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from jax_rl_core import mlp_forward, mlp_forward_np, save_json, to_numpy_tree

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "01_reinforce"
CONFIGS = [
    ("gamma1.0_no_baseline", 1.0, False),
    ("gamma0.99_no_baseline", 0.99, False),
    ("gamma0.99_with_baseline", 0.99, True),
    ("gamma1.0_with_baseline", 1.0, True),  # purple car, added 2026-12-04 to separate discount from baseline
]
AGREEMENT_GROUPS = 3  # direction agreement uses snapshots of the first three cars only, so earlier numbers stay comparable
N_SEEDS, LATE = 20, 60  # LATE: statistics below use updates 61-120
SNAPSHOTS, N_BATCHES, MAX_LEN = (30, 60, 90), 30, 2500

_spec = importlib.util.spec_from_file_location("reinforce01", ROOT / "01_reinforce.py")
m1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m1)


def outcome(states: np.ndarray, terminated: bool) -> str:
    if not terminated:
        return "full"
    return "track" if abs(float(states[-1, 0])) > 2.4 else "pole"


def train(seed: int, gamma: float, baseline: bool) -> dict:
    log = {"outcomes": [], "rms_w": [], "step": [], "snaps": {}}

    def rec(upd, prev, new, weights, episodes):
        log["outcomes"].append([outcome(*e) for e in episodes])
        log["rms_w"].append(float(np.sqrt(np.mean(weights**2))))
        log["step"].append(float(jnp.linalg.norm(ravel_pytree(new)[0] - ravel_pytree(prev)[0])))
        if upd in SNAPSHOTS:
            log["snaps"][upd] = to_numpy_tree(prev)

    log["run"] = m1.run_single_seed(seed, gamma, baseline, recorder=rec)
    return log


@jax.jit
def flat_grad(params, obs, act, w, mask):
    def loss(p):
        logp = jax.nn.log_softmax(mlp_forward(p, obs))[jnp.arange(act.shape[0]), act]
        return -jnp.sum(logp * w * mask) / jnp.sum(mask)
    return ravel_pytree(jax.grad(loss)(params))[0]


def rollout(env, params, rng):
    obs_l, act_l, lens = [], [], []
    for _ in range(5):
        obs, _ = env.reset(seed=int(rng.integers(1_000_000_000)))
        n, done = 0, False
        while not done:
            lg = mlp_forward_np(params, np.asarray(obs, np.float32))
            act = int(rng.random() < 1 / (1 + np.exp(lg[0] - lg[1])))
            obs_l.append(obs)
            act_l.append(act)
            obs, _, term, trunc, _ = env.step(act)
            n, done = n + 1, term or trunc
        lens.append(n)
    return np.asarray(obs_l, np.float32), np.asarray(act_l, np.int32), lens


def direction_agreement(params) -> list[float]:
    env, rng = gym.make("CartPole-v1"), np.random.default_rng(777)
    grads: list[list] = [[], [], [], []]
    for _ in range(N_BATCHES):
        obs, act, lens = rollout(env, params, rng)
        pad = MAX_LEN - len(obs)
        g1, g99 = (np.concatenate([m1.discounted_returns([1.0] * n, g) for n in lens]) for g in (1.0, 0.99))
        o, a = jnp.asarray(np.pad(obs, ((0, pad), (0, 0)))), jnp.asarray(np.pad(act, (0, pad)))
        mask = jnp.asarray(np.pad(np.ones(len(obs), np.float32), (0, pad)))
        for out, w in zip(grads, (g1, g99, g99 - g99.mean(), g1 - g1.mean())):
            out.append(np.asarray(flat_grad(params, o, a, jnp.asarray(np.pad(w, (0, pad))), mask)))
    env.close()
    res = []
    for g in grads:
        z = np.asarray(g)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        res.append(float(((z @ z.T).sum() - N_BATCHES) / (N_BATCHES * (N_BATCHES - 1))))
    return res


def main() -> None:
    ref = json.loads((RUNS / "results.json").read_text())
    out: dict = {"groups": {}}
    finals, agreement = {}, []
    for i, (name, gamma, baseline) in enumerate(CONFIGS):
        logs = [train(s, gamma, baseline) for s in range(N_SEEDS)]
        for r in ref[name]["runs"]:
            run = logs[r["seed"]]["run"]
            assert run["mean_return"] == r["mean_return"] and run["grad_norm"] == r["grad_norm"], (name, r["seed"])
        finals[name] = np.array([l["run"]["final_20_mean"] for l in logs])
        grad = np.array([l["run"]["grad_norm"] for l in logs])
        rms, step = (np.array([l[k] for l in logs]) for k in ("rms_w", "step"))
        grp = {"final20_per_seed": finals[name].tolist(), "rms_w": rms[:5].tolist(),
               "mean_return_per_seed": [l["run"]["mean_return"] for l in logs],
               "outcomes_late_per_seed": [dict(Counter(x for upd in l["outcomes"][LATE:] for x in upd)) for l in logs]}
        for n in (5, N_SEEDS):
            c = Counter(x for l in logs[:n] for upd in l["outcomes"][LATE:] for x in upd)
            first = Counter(x for l in logs[:n] for upd in l["outcomes"][:20] for x in upd)
            grp[f"{n}_seeds"] = {
                "final20": [float(finals[name][:n].mean()), float(finals[name][:n].std())],
                "outcomes_first20": dict(first),
                "outcomes_late": {k: v / sum(c.values()) for k, v in c.items()},
                "late_median_grad": float(np.median(grad[:n, LATE:])),
                "late_median_rms_w": float(np.median(rms[:n, LATE:])),
                "late_median_grad_over_rms_w": float(np.median(grad[:n, LATE:] / rms[:n, LATE:])),
                "late_median_adam_step": float(np.median(step[:n, LATE:])),
            }
        out["groups"][name] = grp
        print(name, json.dumps({k: grp[k] for k in ("5_seeds", "20_seeds")}, indent=1))
        if i < AGREEMENT_GROUPS:
            agreement += [direction_agreement(p) for l in logs[:5] for p in l["snaps"].values()]

    boot = np.random.default_rng(0).integers(0, N_SEEDS, (10_000, N_SEEDS))
    r, y, g, p = (finals[c[0]] for c in CONFIGS)
    out["paired_20_seeds"] = {
        k: {"mean": float(d.mean()), "ci95": np.percentile(d[boot].mean(1), [2.5, 97.5]).tolist(), "wins": int((d > 0).sum())}
        for k, d in (("red-yellow", r - y), ("green-yellow", g - y), ("green-red", g - r),
                     ("purple-red", p - r), ("green-purple", g - p), ("purple-yellow", p - y))
    }
    a = np.asarray(agreement)
    out["agreement"] = {
        "snapshots": len(a), "red_yellow_green_purple": a.mean(0).tolist(),
        "green_beats_yellow": int((a[:, 2] > a[:, 1]).sum()), "per_snapshot": a.tolist(),
    }
    print(json.dumps({"paired": out["paired_20_seeds"], "agreement": {k: v for k, v in out["agreement"].items() if k != "per_snapshot"}}, indent=1))
    save_json(RUNS / "diagnostics.json", out)


if __name__ == "__main__":
    main()
