#!/usr/bin/env python3
"""Module 02 diagnostics: did the first attempt learn anything, and what does lambda trade off?

1. random   score of a policy that never learned
2. ablation more steps / more critic training / bootstrapping at the time limit (5 seeds)
3. fixed    both fixes, 400k steps, 20 seeds
4. gradient same policy, critic and rollouts; only lambda changes. Reference direction: returns from
            rollouts continued for 500 extra steps (no critic in the return), on independent episodes.
              agreement  cosine between gradients of different 5-episode batches      (noise)
              alignment  cosine of the 400-batch average gradient with the reference  (bias)
              single     mean cosine of one batch's gradient with the reference       (net effect)

Writes runs/02_gae_a2c/{fixed,diagnostics}.json. ~20 min on 7 processes.
--upright only recomputes the share of time near upright and adds it to diagnostics.json.
"""
from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from jax_rl_core import explained_variance, mlp_forward, mlp_forward_np, save_json

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "02_gae_a2c"
LAMBDAS = (0.0, 0.95, 1.0)
GAMMA, T, EXTRA = 0.99, 200, 500
SNAPSHOTS = (50, 100, 200, 300)
FIXED = dict(total_steps=400_000, extra_critic_steps=20, bootstrap_timeout=True)
ABLATION = {
    "80k (first attempt)": dict(),
    "400k": dict(total_steps=400_000),
    "400k + critic": dict(total_steps=400_000, extra_critic_steps=20),
    "400k + timeout": dict(total_steps=400_000, bootstrap_timeout=True),
}

_spec = importlib.util.spec_from_file_location("a2c02", ROOT / "02_gae_a2c.py")
m2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m2)


def simulate(policy, n_episodes: int, n_steps: int, rng):
    """Vectorised copy of Gymnasium's Pendulum-v1 dynamics, without the time limit."""
    th, dth = rng.uniform(-np.pi, np.pi, n_episodes), rng.uniform(-1, 1, n_episodes)
    obs_l, act_l, rew_l = [], [], []
    for _ in range(n_steps):
        obs = np.stack([np.cos(th), np.sin(th), dth], 1)
        act = policy(obs, rng)
        u = np.clip(act[:, 0], -2, 2)
        norm_th = (th + np.pi) % (2 * np.pi) - np.pi
        rew_l.append(-(norm_th**2 + 0.1 * dth**2 + 0.001 * u**2))
        obs_l.append(obs)
        act_l.append(act)
        dth = np.clip(dth + (15.0 * np.sin(th) + 3.0 * u) * 0.05, -8, 8)
        th = th + dth * 0.05
    obs_l.append(np.stack([np.cos(th), np.sin(th), dth], 1))
    return np.stack(obs_l, 1), np.stack(act_l, 1), np.stack(rew_l, 1)


@jax.jit
def policy_grad(actor_params, obs, act, adv):
    def loss(p):
        logp = m2.gaussian_log_prob(mlp_forward(p["actor"], obs), p["log_std"], act)
        return -jnp.mean(logp * (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8))
    return ravel_pytree(jax.grad(loss)(actor_params))[0]


def batch_grads(actor, obs, act, adv):
    n = len(obs) // 5
    return np.stack([
        np.asarray(policy_grad(actor, obs[5 * k:5 * k + 5].reshape(-1, 3).astype(np.float32),
                               act[5 * k:5 * k + 5].reshape(-1, 1).astype(np.float32),
                               adv[5 * k:5 * k + 5].reshape(-1).astype(np.float32)))
        for k in range(n)
    ])


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def measure(params, obs_rms, sigma_r) -> dict:
    actor = {"actor": params["actor"], "log_std": params["log_std"]}
    std = np.exp(params["log_std"])

    def policy(obs, rng):
        mean = mlp_forward_np(params["actor"], obs_rms.normalize(obs))
        return mean + std * rng.standard_normal(mean.shape)

    def collect(n, steps, seed):
        obs, act, rew = simulate(policy, n, steps, np.random.default_rng(seed))
        rew = np.clip(rew / sigma_r, -10, 10)
        nobs = obs_rms.normalize(obs)
        return nobs, act, rew, mlp_forward_np(params["critic"], nobs)[..., 0]

    # Reference on independent episodes.
    obs, act, rew, val = collect(4000, T + EXTRA, 1)
    ret = np.zeros_like(rew)
    running = np.zeros(len(rew))
    for t in reversed(range(rew.shape[1])):
        running = rew[:, t] + GAMMA * running
        ret[:, t] = running
    real_ev = explained_variance(val[:, :T].ravel(), ret[:, :T].ravel())
    ref_batches = batch_grads(actor, obs[:, :T], act[:, :T], ret[:, :T] - val[:, :T])
    ref = unit(ref_batches.mean(0))
    half = len(ref_batches) // 2
    out = {
        "real_ev": real_ev,
        "ref_split_half": float(unit(ref_batches[:half].mean(0)) @ unit(ref_batches[half:].mean(0))),
    }

    obs, act, rew, val = collect(2000, T, 2)
    for lam in LAMBDAS:
        delta = rew + GAMMA * val[:, 1:] - val[:, :-1]  # val[:, T] bootstraps the time limit
        adv = np.zeros_like(delta)
        running = np.zeros(len(delta))
        for t in reversed(range(T)):
            running = delta[:, t] + GAMMA * lam * running
            adv[:, t] = running
        g = batch_grads(actor, obs[:, :T], act, adv)
        z, k = unit(g), len(g)
        out[str(lam)] = {
            "agreement": float(((z.sum(0) ** 2).sum() - k) / (k * (k - 1))),
            "alignment": float(unit(g.mean(0)) @ ref),
            "single": float((z @ ref).mean()),
            "self_ev": explained_variance(val[:, :-1].ravel(), (adv + val[:, :-1]).ravel()),
        }
    return out


def job(args):
    kind, lam, seed, kw = args
    grads = []

    def rec(upd, params, obs_rms, rew_scaler, theta, rew):
        if upd in SNAPSHOTS:
            grads.append({"update": upd, **measure(params, obs_rms, float(np.sqrt(rew_scaler.rms.var + 1e-8)))})

    run = m2.run_single_seed(seed, lam, recorder=rec if kind == "fixed" and seed < 5 else None, **kw)
    return kind, lam, seed, run, grads


def upright_share(theta) -> float:
    return float(np.mean(np.cos(theta) > np.cos(np.pi / 6)))  # within 30 degrees of straight up


def upright_job(args):
    lam, seed = args
    shares = []
    spins: dict = {"31-40": [], "391-400": []}

    def rec(upd, params, obs_rms, rew_scaler, theta, rew):
        if upd > 390:
            shares.append(upright_share(theta))
        if 31 <= upd <= 40 or upd > 390:
            # Gymnasium does not wrap the angle, so the difference is the net rotation.
            net_turns = np.abs(theta[:, -1] - theta[:, 0]) / (2 * np.pi)
            spins["31-40" if upd <= 40 else "391-400"].append(float(np.mean(net_turns >= 3)))

    run = m2.run_single_seed(seed, lam, recorder=rec, **FIXED)
    return lam, seed, float(np.mean(shares)), run["final_10_mean"], {k: float(np.mean(v)) for k, v in spins.items()}


def add_upright(pool, out: dict) -> None:
    """Time near upright, and share of episodes with >= 3 net turns (20 seeds), same runs as `fixed`."""
    res = pool.map(upright_job, [(l, s) for s in range(20) for l in LAMBDAS], chunksize=1)
    for lam, seed, _, final, _ in res:
        assert final == out["fixed_20"][str(lam)]["per_seed"][seed], (lam, seed)
    out["upright"] = {str(l): [x for k, _, x, _, _ in res if k == l] for l in LAMBDAS}
    obs, _, _ = simulate(lambda o, r: r.standard_normal((len(o), 1)), 2000, T, np.random.default_rng(0))
    out["upright"]["random"] = float(np.mean(obs[:, :T, 0] > np.cos(np.pi / 6)))
    out["spinning"] = {str(l): [sp for k, *_, sp in res if k == l] for l in LAMBDAS}
    for l, v in out["spinning"].items():
        print("spinning", l, {w: round(float(np.mean([x[w] for x in v])), 3) for w in v[0]}, "seeds > 50% at 31-40:", sum(x["31-40"] > 0.5 for x in v))
    print("upright", {k: np.mean(v).round(3) for k, v in out["upright"].items()})


def random_score() -> dict:
    _, _, rew = simulate(lambda o, r: r.standard_normal((len(o), 1)), 2000, T, np.random.default_rng(0))
    s = rew.sum(1)
    return {"mean": float(s.mean()), "episode_std": float(s.std())}


def main() -> None:
    if "--upright" in sys.argv:
        out = json.loads((RUNS / "diagnostics.json").read_text())
        with mp.get_context("spawn").Pool(7) as pool:
            add_upright(pool, out)
        save_json(RUNS / "diagnostics.json", out)
        return
    jobs = [("fixed", l, s, FIXED) for s in range(20) for l in LAMBDAS]
    jobs += [(k, l, s, kw) for k, kw in ABLATION.items() for l in LAMBDAS for s in range(5)]
    with mp.get_context("spawn").Pool(7) as pool:
        res = pool.map(job, jobs, chunksize=1)

    ref = json.loads((RUNS / "results.json").read_text())
    for kind, lam, seed, run, _ in res:
        if kind.startswith("80k"):
            old = next(r for r in ref[f"gae_lambda_{lam:.2f}"]["runs"] if r["seed"] == seed)
            assert run["mean_return"] == old["mean_return"], (lam, seed)

    save_json(RUNS / "fixed.json", {str(l): [r for k, x, _, r, _ in res if k == "fixed" and x == l] for l in LAMBDAS})
    out: dict = {"random": random_score(), "ablation": {}, "gradient": [g for *_, gs in res for g in gs]}
    for kind in [*ABLATION, "fixed"]:
        out["ablation"][kind] = {}
        for l in LAMBDAS:
            runs = [r for k, x, s, r, _ in res if k == kind and x == l and s < 5]
            f = [r["final_10_mean"] for r in runs]
            out["ablation"][kind][str(l)] = {
                "final10": f, "mean": float(np.mean(f)), "std": float(np.std(f)),
                "self_ev": [float(np.mean(r["explained_variance"][-10:])) for r in runs],
                "real_ev_cut_at_200": [float(np.mean(r["real_explained_variance"][-10:])) for r in runs],
            }
    f20 = {l: np.array([r["final_10_mean"] for k, x, _, r, _ in res if k == "fixed" and x == l]) for l in LAMBDAS}
    boot = np.random.default_rng(0).integers(0, 20, (10_000, 20))
    out["fixed_20"] = {str(l): {"per_seed": v.tolist(), "mean": float(v.mean()), "std": float(v.std())} for l, v in f20.items()}
    for a, b in ((0.95, 0.0), (0.95, 1.0), (1.0, 0.0)):
        d = f20[a] - f20[b]
        out["fixed_20"][f"{a}-{b}"] = {"mean": float(d.mean()), "ci95": np.percentile(d[boot].mean(1), [2.5, 97.5]).tolist(), "wins": int((d > 0).sum())}
    with mp.get_context("spawn").Pool(7) as pool:
        add_upright(pool, out)
    save_json(RUNS / "diagnostics.json", out)

    print("random", out["random"])
    for k, v in out["ablation"].items():
        print(k, {l: (round(x["mean"]), round(x["std"]), "self", round(float(np.median(x["self_ev"])), 2), "real", np.round(x["real_ev_cut_at_200"], 2).tolist()) for l, x in v.items()})
    print(json.dumps({k: v if "-" in k else {a: b for a, b in v.items() if a != "per_seed"} for k, v in out["fixed_20"].items()}, indent=1))
    G = out["gradient"]
    print(len(G), "snapshots; reference split-half", round(float(np.mean([g["ref_split_half"] for g in G])), 3), "real EV", round(float(np.mean([g["real_ev"] for g in G])), 3))
    for l in map(str, LAMBDAS):
        print(l, {m: round(float(np.mean([g[l][m] for g in G])), 3) for m in ("agreement", "alignment", "single", "self_ev")})


if __name__ == "__main__":
    main()
