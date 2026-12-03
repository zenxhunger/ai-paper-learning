#!/usr/bin/env python3
"""Why does the discount-only car (gamma=0.99, no baseline) collapse after round 60 on seed 4?

Seed 4, yellow car: rounds 54-58 reach 500, round 59 starts leaving the track on the left,
rounds 60-120 almost always leave the track and never recover. The green car (same discount,
minus the batch mean) drifts left at round 60 too, then recovers within 5 rounds.

Hypothesis: without a baseline every weight is positive and capped near 100, so drifting off
the track after ~150 steps is barely worse than surviving 500 steps; nothing pulls the policy back.
A second suspect: a 500-step time limit is treated as the episode ending, so the last steps of
a perfect episode get small weights, the same as the last steps before a failure.

Experiment: replay seed 4 exactly up to a fork round F (params and Adam state after F-1 updates),
then continue to round 120 with one change per arm:
  yellow    unchanged (control)
  baseline  subtract the batch mean return (what the green car does)
  timefix   for episodes cut at 500 steps, add gamma^(T-t) * 100 to every return,
            i.e. assume the cart would have kept surviving (100 = 1 / (1 - gamma))
Each arm runs REPS replicates. Replicate 0 continues the original random stream, so the
yellow arm's replicate 0 must reproduce the logged run exactly; replicates 1.. use fresh
action-sampling streams, shared across arms so the comparison is paired.

Usage: JAX_PLATFORMS=cpu .venv/bin/python 06_fork_yellow.py [--forks 59 61] [--reps 30]   (~6 min on M2)
       .venv/bin/python 06_fork_yellow.py --summarize
Writes runs/06_fork_yellow/results.json.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import time
from pathlib import Path

import gymnasium as gym
import jax.numpy as jnp
import numpy as np

from jax_rl_core import init_adam, init_mlp, mlp_forward_np, save_json, to_numpy_tree
import jax

ROOT = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("reinforce01", ROOT / "01_reinforce.py")
m1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m1)

SEED, GAMMA, LR, ROUNDS, EPISODES = 4, 0.99, 3e-3, 120, 5
OUT = ROOT / "runs" / "06_fork_yellow"
ARMS = ("yellow", "baseline", "timefix")


def play_round(env, params, rng, upd):
    """One round of 5 episodes, exactly as 01_reinforce.run_single_seed plays it."""
    np_params = to_numpy_tree(params)
    obs_all, act_all, episodes = [], [], []
    for ep in range(EPISODES):
        obs, _ = env.reset(seed=SEED * 10000 + upd * EPISODES + ep)
        ep_obs, ep_act, ep_rew = [], [], []
        done = False
        while not done:
            logits = mlp_forward_np(np_params, np.asarray(obs, dtype=np.float32))
            probs = np.exp(logits - np.max(logits))
            probs /= probs.sum()
            act = int(rng.choice(2, p=probs))
            obs_next, rew, terminated, truncated, _ = env.step(act)
            done = terminated or truncated
            ep_obs.append(obs)
            ep_act.append(act)
            ep_rew.append(float(rew))
            obs = obs_next
        obs_all.append(np.asarray(ep_obs, dtype=np.float32))
        act_all.append(np.asarray(ep_act, dtype=np.int32))
        outcome = "full" if truncated and not terminated else ("track" if abs(float(obs[0])) > 2.4 else "pole")
        episodes.append({"rewards": ep_rew, "outcome": outcome, "x_end": float(obs[0])})
    return obs_all, act_all, episodes


def weights_for(arm, episodes):
    rets = []
    for e in episodes:
        g = m1.discounted_returns(e["rewards"], GAMMA)
        if arm == "timefix" and e["outcome"] == "full":
            n = len(g)
            g = g + (GAMMA ** (n - np.arange(n))) / (1 - GAMMA)
        rets.append(g)
    w = np.concatenate(rets)
    return w - float(np.mean(w)) if arm == "baseline" else w


def update(params, opt_state, obs_all, act_all, w):
    max_len = EPISODES * 500
    raw_obs, raw_act = np.concatenate(obs_all), np.concatenate(act_all)
    n = raw_obs.shape[0]
    pad_obs = np.zeros((max_len, 4), np.float32); pad_obs[:n] = raw_obs
    pad_act = np.zeros((max_len,), np.int32); pad_act[:n] = raw_act
    pad_w = np.zeros((max_len,), np.float32); pad_w[:n] = w
    pad_mask = np.zeros((max_len,), np.float32); pad_mask[:n] = 1.0
    params, opt_state, _, _ = m1.reinforce_step(params, opt_state, jnp.asarray(pad_obs), jnp.asarray(pad_act),
                                                jnp.asarray(pad_w), jnp.asarray(pad_mask), LR)
    return params, opt_state


def run(arm, start_round, params, opt_state, rng, env):
    """Rounds start_round..120 with the given arm. Returns per-round summaries."""
    log = []
    for upd in range(start_round - 1, ROUNDS):
        obs_all, act_all, episodes = play_round(env, params, rng, upd)
        params, opt_state = update(params, opt_state, obs_all, act_all, weights_for(arm, episodes))
        log.append({
            "round": upd + 1,
            "steps": [len(e["rewards"]) for e in episodes],
            "outcomes": [e["outcome"] for e in episodes],
            "x_end": [round(e["x_end"], 2) for e in episodes],
        })
    return log


def summarize() -> None:
    """Final-20 means per arm, outcome shares, and paired differences against the control."""
    d = json.loads((OUT / "results.json").read_text())
    boot = np.random.default_rng(0)
    for fork, arms in d["forks"].items():
        print(f"fork at round {fork} ({d['reps']} replicates; replicate 0 is the original random stream)")
        final = {arm: np.array([np.mean([np.mean(r["steps"]) for r in log[-20:]]) for log in reps]) for arm, reps in arms.items()}
        for arm, reps in arms.items():
            out = [(o, x) for log in reps for r in log[-20:] for o, x in zip(r["outcomes"], r["x_end"])]
            share = {k: round(100 * sum(o == k for o, _ in out) / len(out)) for k in ("full", "pole", "track")}
            tracks = [x for o, x in out if o == "track"]
            low = int(np.sum(final[arm] < 250))
            print(f"  {arm:8s} final-20 mean {final[arm].mean():5.1f}, median {np.median(final[arm]):5.1f}, "
                  f"replicates below 250: {low}/{len(reps)} | full/pole/track % {share} | left of track {sum(x < 0 for x in tracks)}/{len(tracks)}")
        for arm in ARMS[1:]:
            diff = final[arm] - final["yellow"]
            ci = np.percentile([boot.choice(diff, len(diff)).mean() for _ in range(10000)], [2.5, 97.5])
            print(f"  {arm} - yellow: mean {diff.mean():+.1f}, 95% CI [{ci[0]:+.0f}, {ci[1]:+.0f}], "
                  f"better {int(np.sum(diff > 0))}, worse {int(np.sum(diff < 0))}, tied {int(np.sum(diff == 0))}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forks", type=int, nargs="+", default=[59, 61])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--summarize", action="store_true", help="print the summary of the saved results and exit")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    t0 = time.time()
    ref = json.loads((ROOT / "runs" / "01_reinforce" / "results.json").read_text())
    logged = next(r for r in ref["gamma0.99_no_baseline"]["runs"] if r["seed"] == SEED)["mean_return"]

    # Replay the original run up to the last fork point, saving the state at each fork.
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(SEED)
    key, init_key = jax.random.split(key)
    params = init_mlp(init_key, [4, 64, 64, 2], orthogonal=True, out_scale=0.01)
    opt_state = init_adam(params)
    rng = np.random.default_rng(SEED)
    saved = {}
    for upd in range(max(args.forks) - 1):
        if upd + 1 in args.forks:
            saved[upd + 1] = (params, opt_state, copy.deepcopy(rng.bit_generator.state))
        obs_all, act_all, episodes = play_round(env, params, rng, upd)
        assert float(np.mean([len(e["rewards"]) for e in episodes])) == logged[upd], f"replay diverged at round {upd + 1}"
        params, opt_state = update(params, opt_state, obs_all, act_all, weights_for("yellow", episodes))
    saved[max(args.forks)] = (params, opt_state, copy.deepcopy(rng.bit_generator.state))
    print(f"replayed to round {max(args.forks)} exactly ({time.time() - t0:.0f}s)")

    results = {"seed": SEED, "gamma": GAMMA, "reps": args.reps, "forks": {}}
    for fork in args.forks:
        p0, o0, rng_state = saved[fork]
        results["forks"][str(fork)] = {}
        for arm in ARMS:
            reps = []
            for rep in range(args.reps):
                if rep == 0:
                    rng = np.random.default_rng(); rng.bit_generator.state = copy.deepcopy(rng_state)
                else:
                    rng = np.random.default_rng([SEED, fork, rep])
                log = run(arm, fork, p0, o0, rng, env)
                if arm == "yellow" and rep == 0:
                    got = [float(np.mean(r["steps"])) for r in log]
                    assert got == logged[fork - 1:], "yellow replicate 0 does not reproduce the logged run"
                reps.append(log)
                final = np.mean([np.mean(r["steps"]) for r in log[-20:]])
                print(f"fork {fork} {arm:8s} rep {rep}: final-20 mean {final:5.1f} ({time.time() - t0:.0f}s)", flush=True)
            results["forks"][str(fork)][arm] = reps
    env.close()
    save_json(OUT / "results.json", results)
    print(f"saved {OUT / 'results.json'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
