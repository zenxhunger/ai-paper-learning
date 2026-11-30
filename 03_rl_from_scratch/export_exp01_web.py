#!/usr/bin/env python3
"""Export experiment 01 for the interactive figures on the site (seed 4).

  rounds.json   every training episode of all 120 rounds, all three cars, every step
  closeup.json  round 60, yellow car, episode 2: states plus the three weightings

Usage: export_exp01_web.py <output dir>

rounds.json keeps x (1/1000 of a track unit) and angle (1/1000 rad) as integers. Each episode is
[length, outcome, x0, dx0, a0, da0, codes]; `codes` holds the second differences of x then angle,
one character each, as chr(80 + d). The decoder is in zenxhunger src/scripts/live/data.js.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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
    _, r1, r99, base, flip = story.weights_example(data)
    (out / "closeup.json").write_text(json.dumps({
        "x": [round(float(v), 4) for v in s[:, 0]], "angle": [round(float(v), 5) for v in s[:, 2]],
        "red": [int(v) for v in r1], "yellow": [round(float(v), 2) for v in r99],
        "green": [round(float(v - base), 2) for v in r99], "firstNegative": flip,
    }, separators=(",", ":")))
    print(f"{steps} steps, {sum(len(r) for c in cars for r in c['rounds'])} episodes, max rounding error {worst:.5f}")


if __name__ == "__main__":
    main()
