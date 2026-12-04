#!/usr/bin/env python3
"""Export the data behind the figures of the third Chinese article (rl-gae, the car version) as one JSON file.

Groups, in the site's order: the green car of module 01 (gamma=0.99 minus the batch mean) and the Critic runs
of module 08 (lambda 0 / 0.95 / 1, plus lambda 1 and 0.95 without the time-limit bootstrap). 20 seeds each.

  curves     20-seed mean steps per round
  auc        per seed: mean steps over all 120 rounds (how fast it learns)
  final20    per seed: mean steps of the last 20 rounds
  pairs      paired comparisons of auc over 20 seeds: mean difference, 95% bootstrap CI, wins
  ev         lambda 0 / 0.95 / 1, median over 20 seeds per round: explained variance of V against its own training
             target, and against the discounted return actually collected (no critic in it)
  outcomes   rounds 61-120, 20 seeds: episodes that reached 500, dropped the pole, left the track
  direction  08_diagnostics.py, 45 snapshots: stability / accuracy / single for lambda 0 / 0.95 / 1
Usage: .venv/bin/python export_critic_web.py <output dir>
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
GROUPS = {"green": None, "lam0": "lambda_0", "lam095": "lambda_0.95", "lam1": "lambda_1",
          "lam1nb": "lambda_1_no_bootstrap", "lam095nb": "lambda_0.95_no_bootstrap"}
LATE = 60
PAIRS = (("lam1", "green"), ("lam095", "green"), ("lam0", "green"), ("lam095", "lam1"), ("lam0", "lam095"),
         ("lam1", "lam1nb"), ("lam095", "lam095nb"), ("lam1nb", "green"))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    diag1 = json.loads((ROOT / "runs" / "01_reinforce" / "diagnostics.json").read_text())
    crit = json.loads((ROOT / "runs" / "08_critic_cartpole" / "results.json").read_text())
    diag8 = json.loads((ROOT / "runs" / "08_critic_cartpole" / "diagnostics.json").read_text())
    r1 = lambda v: round(float(v), 1)
    r3 = lambda v: round(float(v), 3)

    steps, outcomes = {}, {}
    green = diag1["groups"]["gamma0.99_with_baseline"]
    steps["green"] = np.array(green["mean_return_per_seed"])
    outcomes["green"] = Counter()
    for s in green["outcomes_late_per_seed"]:
        outcomes["green"].update(s)
    for key, name in GROUPS.items():
        if name is None:
            continue
        runs = sorted(crit[name]["runs"], key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == list(range(20)), name
        steps[key] = np.array([r["mean_return"] for r in runs])
        outcomes[key] = Counter(x for r in runs for upd in r["outcomes"][LATE:] for x in upd)
    assert steps["green"].shape == (20, 120)
    assert np.allclose(steps["green"][:, -20:].mean(1), green["final20_per_seed"])

    auc = {k: v.mean(1) for k, v in steps.items()}
    boot = np.random.default_rng(0).integers(0, 20, (10_000, 20))
    pairs = {}
    for a, b in PAIRS:
        d = auc[a] - auc[b]
        pairs[f"{a}-{b}"] = {"mean": r1(d.mean()), "ci": [r1(c) for c in np.percentile(d[boot].mean(1), [2.5, 97.5])],
                             "wins": int((d > 0).sum())}

    ev = {}
    for key in ("lam0", "lam095", "lam1"):
        runs = crit[GROUPS[key]]["runs"]
        ev[key] = {kind: [r3(v) for v in np.median(np.array([r[f"ev_{kind}"] for r in runs]), 0)]
                   for kind in ("target", "actual")}

    snaps = diag8["snapshots"]
    direction = {m: [[r3(s[m][i]) for s in snaps] for i in range(3)] for m in ("stability", "accuracy", "single")}
    direction["mean"] = {m: [r3(v) for v in diag8["summary"][m]] for m in ("stability", "accuracy", "single")}
    direction["opposite"] = diag8["summary"]["opposite_accuracy"]
    direction["reference_halves"] = r3(diag8["summary"]["reference_halves_mean"])

    data = {"groups": list(GROUPS),
            "curves": {k: [r1(v) for v in s.mean(0)] for k, s in steps.items()},
            "auc": {k: [r1(v) for v in a] for k, a in auc.items()},
            "final20": {k: [r1(v) for v in s[:, -20:].mean(1)] for k, s in steps.items()},
            "pairs": pairs, "ev": ev,
            "outcomes": {k: {p: int(c.get(p, 0)) for p in ("full", "pole", "track")} for k, c in outcomes.items()},
            "direction": direction}
    (out / "critic.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    summary = {"auc": {k: r1(a.mean()) for k, a in auc.items()},
               "final20": {k: r1(s[:, -20:].mean()) for k, s in steps.items()},
               "pairs": pairs, "outcomes": data["outcomes"],
               "ev_21_60": {k: {kind: r3(np.mean(v[kind][20:60])) for kind in v} for k, v in ev.items()}}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
