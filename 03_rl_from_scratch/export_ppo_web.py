#!/usr/bin/env python3
"""Export the data behind the figures of the fourth Chinese article (rl-ppo-clip, the car version) as one JSON file.

Three ways to update the policy, each at three actor learning rates, 20 seeds each:
  once   the lambda = 1 car of module 08: one pass over the round's 5 episodes (at 3e-3 this is module 08's own data)
  free   module 09, 10 passes with the importance ratio and no limit
  clip   module 09, 10 passes with PPO's clip, eps = 0.2

  grid    per learning rate and way: 20-seed mean steps per round, mean of the 120-round average (auc), and how many
          seeds had a big drop (some round, then 250 steps fewer within the next 6 rounds)
  seeds   lr 1e-3, free and clip: every seed's steps per round, its auc and its biggest drop (peak round, bottom round)
  kl      lr 1e-3, free and clip: median over seeds of the largest per-round KL; rounds with KL > 0.1; big drops that
          had a round with KL > 0.1 from the peak until the bottom
  pairs   paired comparisons of auc over 20 seeds: mean difference, 95% bootstrap CI, wins
Usage: .venv/bin/python export_ppo_web.py <output dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs" / "09_ppo_cartpole"
LRS = ("0.0003", "0.001", "0.003")
WAYS = ("once", "free", "clip")
DROP, WINDOW = 250, 6


def load(way: str, lr: str) -> list[dict]:
    if way == "once" and lr == "0.003":
        runs = json.loads((ROOT / "runs" / "08_critic_cartpole" / "results.json").read_text())["lambda_1"]["runs"]
    else:
        base = {"once": "epochs1_noclip", "free": "epochs10_noclip", "clip": "epochs10_clip0.2"}[way]
        runs = json.loads((RUNS / (base + ("" if lr == "0.003" else f"_lr{float(lr):g}") + ".json")).read_text())["runs"]
    runs = sorted(runs, key=lambda r: r["seed"])
    assert [r["seed"] for r in runs] == list(range(20)), (way, lr)
    return runs


def biggest_drop(steps: np.ndarray) -> tuple[float, int, int]:
    """Largest fall from some round to the lowest of the next WINDOW rounds: (size, peak round, bottom round), 1-based."""
    best = (0.0, 0, 0)
    for i in range(len(steps) - 1):
        j = i + int(np.argmin(steps[i:i + WINDOW + 1]))
        if steps[i] - steps[j] > best[0]:
            best = (float(steps[i] - steps[j]), i + 1, j + 1)
    return best


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    r1 = lambda v: round(float(v), 1)
    runs = {(w, lr): load(w, lr) for w in WAYS for lr in LRS}
    steps = {k: np.array([r["mean_return"] for r in v]) for k, v in runs.items()}
    auc = {k: s.mean(1) for k, s in steps.items()}
    drops = {k: [biggest_drop(s) for s in v] for k, v in steps.items()}

    grid = {lr: {w: {"curve": [r1(v) for v in steps[w, lr].mean(0)], "auc": r1(auc[w, lr].mean()),
                     "drops": sum(d[0] > DROP for d in drops[w, lr])} for w in WAYS} for lr in LRS}

    seeds, kl = {}, {}
    for w in ("free", "clip"):
        k = (w, "0.001")
        seeds[w] = [{"steps": [r1(v) for v in s], "auc": r1(a), "drop": [r1(d[0]), d[1], d[2]] if d[0] > DROP else None}
                    for s, a, d in zip(steps[k], auc[k], drops[k])]
        kls = np.array([r["kl"] for r in runs[k]])
        before = [bool((kls[i, d[1] - 1:d[2] - 1] > 0.1).any()) for i, d in enumerate(drops[k]) if d[0] > DROP]
        kl[w] = {"max_median": round(float(np.median(kls.max(1))), 3), "max": round(float(kls.max()), 2),
                 "rounds_over_01": int((kls > 0.1).sum()), "rounds": int(kls.size),
                 "drops_with_kl_over_01": int(sum(before)), "drops": len(before)}

    boot = np.random.default_rng(0).integers(0, 20, (10_000, 20))
    pairs = {}
    for (a, la), (b, lb) in ((("free", "0.003"), ("once", "0.003")), (("clip", "0.003"), ("once", "0.003")),
                             (("clip", "0.0003"), ("once", "0.0003")), (("clip", "0.001"), ("once", "0.001")),
                             (("clip", "0.001"), ("free", "0.001")), (("clip", "0.001"), ("once", "0.003")),
                             (("clip", "0.0003"), ("once", "0.003"))):
        d = auc[a, la] - auc[b, lb]
        pairs[f"{a}{la}-{b}{lb}"] = {"mean": r1(d.mean()), "ci": [r1(c) for c in np.percentile(d[boot].mean(1), [2.5, 97.5])],
                                     "wins": int((d > 0).sum())}

    data = {"lrs": LRS, "ways": WAYS, "grid": grid, "seeds": seeds, "kl": kl, "pairs": pairs}
    (out / "ppo.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(json.dumps({"grid": {lr: {w: {k: v for k, v in g.items() if k != "curve"} for w, g in row.items()} for lr, row in grid.items()},
                      "kl": kl, "pairs": pairs,
                      "drops_1e-3": {w: [(i, d[1], d[2], round(d[0])) for i, d in enumerate(drops[w, "0.001"]) if d[0] > DROP] for w in ("free", "clip")}},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
