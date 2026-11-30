#!/usr/bin/env python3
"""Export experiment 01 for the interactive figures on the site (seed 4).

  rounds.json   every training episode of all 120 rounds, all three cars, every step
  closeup.json  round 60, yellow car, episode 2: position and angle at every step
  weights.json  round 60, yellow car, all 5 episodes: states plus every action (0 left, 1 right);
                the page computes the weights from the episode lengths

Usage: export_exp01_web.py <output dir>

rounds.json keeps x (1/1000 of a track unit) and angle (1/1000 rad) as integers. Each episode is
[length, outcome, x0, dx0, a0, da0, codes]; `codes` holds the second differences of x then angle,
one character each, as chr(80 + d). The decoder is in zenxhunger src/scripts/live/shared.js.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

import render_exp01_story as story

SCALE, ZERO = 1000, 80
SAFE = {chr(c) for c in range(35, 127)} - {"\\"}


def encode(states: np.ndarray, terminated: bool) -> list:
    outcome = "full" if not terminated else ("track" if abs(float(states[-1, 0])) > 2.4 else "pole")
    head, codes = [], ""
    for col in (0, 2):
        q = np.rint(states[:, col].astype(np.float64) * SCALE).astype(int)
        d = np.diff(q)
        head += [int(q[0]), int(d[0])]
        codes += "".join(chr(ZERO + int(v)) for v in np.diff(d))
    assert set(codes) <= SAFE, sorted(set(codes) - SAFE)
    return [len(states) - 1, outcome, *head, codes]


def decode(ep: list) -> np.ndarray:
    n, _, x0, dx0, a0, da0, codes = ep
    cols = []
    for start, first, part in ((x0, dx0, codes[: n - 1]), (a0, da0, codes[n - 1:])):
        d = np.cumsum([first] + [ord(c) - ZERO for c in part])
        cols.append(np.concatenate([[start], start + np.cumsum(d)]) / SCALE)
    return np.stack(cols, 1)


def recover_actions(states: np.ndarray) -> str:
    """Training logs keep states, not actions. Replay both actions from every recorded state in the
    real environment: one reproduces the next state, the other lands far away."""
    env = gym.make("CartPole-v1").unwrapped
    env.reset(seed=0)
    actions = ""
    for now, after in zip(states[:-1], states[1:]):
        errors = []
        for action in (0, 1):
            env.state, env.steps_beyond_terminated = tuple(float(v) for v in now), None
            errors.append(float(np.abs(env.step(action)[0] - after).max()))
        assert min(errors) < 1e-5 and max(errors) > 0.1, errors
        actions += str(int(np.argmin(errors)))
    return actions


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((story.RUNS / "01_reinforce" / "results.json").read_text())
    cars, worst, steps = [], 0.0, 0
    for key, gamma, baseline, *_ in story.GROUPS:
        rounds: list = []

        def rec(upd, prev, new, weights, episodes):
            rounds.append(episodes)

        run = story.m1.run_single_seed(story.SEED, gamma, baseline, recorder=rec)
        old = next(r for r in ref[key]["runs"] if r["seed"] == story.SEED)
        assert run["mean_return"] == old["mean_return"], key
        packed = [[encode(*e) for e in eps] for eps in rounds]
        for eps, pk, score in zip(rounds, packed, old["mean_return"]):
            assert np.isclose(np.mean([p[0] for p in pk]), score)
            for (states, _), p in zip(eps, pk):
                worst = max(worst, float(np.abs(decode(p) - states[:, [0, 2]]).max()))
                steps += p[0]
        cars.append({"rounds": packed})
    assert worst <= 0.5 / SCALE + 1e-6, worst
    (out / "rounds.json").write_text(json.dumps({"seed": story.SEED, "cars": cars}, separators=(",", ":")))

    data = story.capture(ref)
    s = story.closeup_episode(data)
    (out / "closeup.json").write_text(json.dumps({
        "x": [round(float(v), 4) for v in s[:, 0]], "angle": [round(float(v), 5) for v in s[:, 2]],
    }, separators=(",", ":")))

    episodes = [{"episode": encode(*e), "actions": recover_actions(e[0])} for e in data[1]["eps"][60]]
    assert [e["episode"] for e in episodes] == cars[1]["rounds"][59]
    assert all(len(e["actions"]) == e["episode"][0] for e in episodes)
    (out / "weights.json").write_text(json.dumps(episodes, separators=(",", ":")))
    print(f"{steps} steps, {sum(len(r) for c in cars for r in c['rounds'])} episodes, max rounding error {worst:.5f}")


if __name__ == "__main__":
    main()
