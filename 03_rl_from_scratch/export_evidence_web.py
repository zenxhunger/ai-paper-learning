#!/usr/bin/env python3
"""Export the data behind the figures of the second Chinese article (rl-evidence) as one JSON file.

  curves     5-seed mean steps per round for each car (seeds 0-4), plus the final-20 means
  seeds      final-20 mean steps of every seed (0-19) for each of the four cars
  pairs      paired comparisons over 20 seeds: mean difference, 95% bootstrap CI, wins
  picks      the 5 seeds most favourable to yellow / red (07_cherry_pick.py) with paired t-test p values
  outcomes   rounds 61-120, 20 seeds, four cars: how many episodes reached 500, dropped the pole, left the track
  gradient   per round, median over 5 seeds: gradient norm, and gradient norm / RMS weight

Cars are in the site's order: red (gamma=1), yellow (gamma=0.99), green (gamma=0.99 minus the batch mean),
purple (gamma=1 minus the batch mean). Curves and gradient keep the first three, as the article shows them.
Usage: .venv/bin/python export_evidence_web.py <output dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
KEYS = ("gamma1.0_no_baseline", "gamma0.99_no_baseline", "gamma0.99_with_baseline")
PURPLE = "gamma1.0_with_baseline"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((ROOT / "runs" / "01_reinforce" / "results.json").read_text())
    diag = json.loads((ROOT / "runs" / "01_reinforce" / "diagnostics.json").read_text())
    r1 = lambda v: round(float(v), 1)

    curves, finals, grads, ratios, seeds, outcomes = [], [], [], [], [], []
    for key in KEYS:
        runs = sorted(ref[key]["runs"], key=lambda r: r["seed"])
        assert [r["seed"] for r in runs] == list(range(5))
        steps = np.array([r["mean_return"] for r in runs])
        curves.append([r1(v) for v in steps.mean(0)])
        finals.append(r1(steps[:, -20:].mean()))
        g = np.array([r["grad_norm"] for r in runs])
        w = np.array(diag["groups"][key]["rms_w"])
        grads.append([round(float(v), 3) for v in np.median(g, 0)])
        ratios.append([round(float(v), 4) for v in np.median(g / w, 0)])
        seeds.append([r1(v) for v in diag["groups"][key]["final20_per_seed"]])
        late = diag["groups"][key]["outcomes_late_per_seed"]
        outcomes.append({k: int(sum(s.get(k, 0) for s in late)) for k in ("full", "pole", "track")})
    late = diag["groups"][PURPLE]["outcomes_late_per_seed"]
    seeds.append([r1(v) for v in diag["groups"][PURPLE]["final20_per_seed"]])
    outcomes.append({k: int(sum(s.get(k, 0) for s in late)) for k in ("full", "pole", "track")})

    red, yellow = (np.array(s) for s in seeds[:2])
    order = np.argsort(yellow - red, kind="stable")
    picks = {}
    for name, chosen in (("yellow", order[-5:]), ("red", order[:5]), ("all", np.arange(20))):
        chosen = np.sort(chosen)
        picks[name] = {"seeds": chosen.tolist(), "yellow": r1(yellow[chosen].mean()), "red": r1(red[chosen].mean()),
                       "p": round(float(stats.ttest_rel(yellow[chosen], red[chosen]).pvalue), 4)}
    assert picks["yellow"]["seeds"] == [5, 6, 9, 14, 15] and picks["red"]["seeds"] == [1, 3, 4, 18, 19]

    pairs = {k: {"mean": r1(v["mean"]), "ci": [r1(c) for c in v["ci95"]], "wins": v["wins"]}
             for k, v in diag["paired_20_seeds"].items()}
    data = {"curves": curves, "finals5": finals, "seeds": seeds, "pairs": pairs, "picks": picks,
            "outcomes": outcomes, "gradient": {"norm": grads, "ratio": ratios}}
    (out / "evidence.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(json.dumps({"finals5": finals, "picks": picks, "outcomes": outcomes, "pairs": pairs}, ensure_ascii=False))


if __name__ == "__main__":
    main()
