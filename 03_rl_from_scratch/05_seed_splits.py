#!/usr/bin/env python3
"""How easy is it to manufacture a "significant" difference from one program?

Runs one program (full PPO on Pendulum-v1, time limit bootstrapped) on seeds 0-9, then compares every
way to split the ten final scores into two groups of five: C(10, 5) / 2 = 126 splits, Welch t-test each.
There is no real difference to find, so anything "significant" comes from choosing the groups after
seeing the scores. The first five seeds of the original setup must reproduce runs/04_details_and_seeds.

Writes runs/05_seed_splits/results.json and figures/seed_splits.png.
"""
from __future__ import annotations

import importlib.util
import json
import multiprocessing as mp
import os
import sys
from itertools import combinations
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "05_seed_splits" / "results.json"


def job(args):
    seed, fixed = args
    spec = importlib.util.spec_from_file_location("details04", ROOT / "04_details_and_seeds.py")
    m4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m4)
    run = m4.run_pendulum_ppo(seed, bootstrap_timeout=fixed)
    return seed, fixed, run["final_10_mean"], run["mean_return"]


def analyse(scores: list[float]) -> dict:
    x = np.array(scores)
    splits = []
    for a in combinations(range(10), 5):
        if 0 not in a:  # each split once
            continue
        b = [i for i in range(10) if i not in a]
        t, p = stats.ttest_ind(x[list(a)], x[b], equal_var=False)
        splits.append({"group": list(a), "diff": float(abs(x[list(a)].mean() - x[b].mean())), "t": float(abs(t)), "p": float(p)})
    assert len(splits) == 126
    order = np.argsort(x)
    best, worst = sorted(order[5:].tolist()), sorted(order[:5].tolist())
    top = min(splits, key=lambda s: s["p"])
    chosen = next(s for s in splits if s["group"] in (best, worst))
    return {
        "scores": x.tolist(), "mean": float(x.mean()), "std": float(x.std()),
        "best_seeds": best, "worst_seeds": worst,
        "best_mean": float(x[best].mean()), "worst_mean": float(x[worst].mean()),
        "best_vs_worst": chosen, "best_vs_worst_is_smallest_p": chosen is top,
        "significant_splits": sum(s["p"] < 0.05 for s in splits),
        "median_p": float(np.median([s["p"] for s in splits])),
        "first_five_vs_last_five": next(s for s in splits if s["group"] == [0, 1, 2, 3, 4]),
        "splits": splits,
    }


def simulate(n: int = 20_000) -> dict:
    """Ten draws from one normal distribution, so no difference exists: how often is each comparison p < 0.05?"""
    x = np.random.default_rng(0).standard_normal((n, 10))
    ranked = np.sort(x, axis=1)
    return {
        "n": n,
        "groups_fixed_in_advance": float((stats.ttest_ind(x[:, :5], x[:, 5:], axis=1, equal_var=False).pvalue < 0.05).mean()),
        "best_five_vs_worst_five": float((stats.ttest_ind(ranked[:, 5:], ranked[:, :5], axis=1, equal_var=False).pvalue < 0.05).mean()),
    }


def plot(res: dict) -> None:
    import matplotlib.pyplot as plt
    from plot_results import BG, GRID, MINT, MUTED, RED, TEXT
    from render_exp01_story import clean, finish

    x = np.array(res["scores"])
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.8, 10.2), facecolor=BG)
    fig.subplots_adjust(left=0.06, right=0.95, top=0.80, bottom=0.14, hspace=0.95)
    fig.text(0.04, 0.95, "同一份代码，换种子跑 10 次", color=TEXT, fontsize=30, va="center")
    for a in (ax, bx):
        clean(a, 23)
        a.grid(False)
        a.set_yticks([])
        a.axhline(0, color=GRID, linewidth=2, zorder=0)
        a.set_ylim(-1, 1)
    for seeds, color, name in ((res["worst_seeds"], RED, "最差 5 次"), (res["best_seeds"], MINT, "最好 5 次")):
        ax.scatter(x[seeds], np.zeros(5), s=420, color=color, edgecolor=BG, linewidth=2.5, zorder=3)
        m = x[seeds].mean()
        ax.plot([m, m], [-0.6, 0.6], color=color, linewidth=3)
        ax.text(m, 0.72, f"{name}\n平均 {m:.0f}", color=color, fontsize=24, ha="center", va="bottom", linespacing=1.35)
    pad = (x.max() - x.min()) * 0.08
    ax.set_xlim(x.min() - pad, x.max() + pad)
    ax.set_xticks([-300, -250, -200, -150])
    ax.set_xlabel("最后 10 轮平均分（越靠右越好）", color=MUTED, fontsize=23, labelpad=10)

    p = np.array([s["p"] for s in res["splits"]])
    jitter = np.random.default_rng(0).uniform(-0.42, 0.42, len(p))
    hit = p < 0.05
    bx.scatter(p[~hit], jitter[~hit], s=90, color=MUTED, alpha=0.55, linewidth=0)
    bx.scatter(p[hit], jitter[hit], s=190, color=RED, edgecolor=BG, linewidth=1.5, zorder=3)
    bx.axvline(0.05, color=TEXT, linewidth=2, linestyle=(0, (4, 3)))
    bx.set_xscale("log")
    lo = min(0.004, p.min() * 0.7)
    bx.set_xlim(lo, 1.15)
    bx.set_xticks([0.01, 0.05, 0.2, 1], ["0.01", "0.05", "0.2", "1"])
    bx.minorticks_off()
    bx.set_xlabel("p 值（越靠左，看起来越「显著」）", color=MUTED, fontsize=23, labelpad=10)
    bx.set_title(f"126 种分法，{int(hit.sum())} 种小于 0.05", color=TEXT, fontsize=26, loc="left", pad=16)
    finish(fig, "seed_splits.png")


def main() -> None:
    if "--plot" not in sys.argv:
        jobs = [(s, True) for s in range(10)] + [(s, False) for s in range(5)]
        with mp.get_context("spawn").Pool(7) as pool:
            res = pool.map(job, jobs, chunksize=1)
        old = json.loads((ROOT / "runs" / "04_details_and_seeds" / "results.json").read_text())["ablations"]["full_ppo"]["runs"]
        for seed, fixed, _, curve in res:
            if not fixed:
                assert curve == next(r for r in old if r["seed"] == seed)["mean_return"], seed
        out = analyse([f for _, fixed, f, _ in res if fixed])
        out["original_setup"] = {k: v for k, v in analyse([r["final_10_mean"] for r in sorted(old, key=lambda r: r["seed"])]).items() if k != "splits"}
        out["simulation"] = simulate()
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1))
    out = json.loads(OUT.read_text())
    for name, r in (("fixed", out), ("original", out["original_setup"])):
        print(name, {k: v for k, v in r.items() if k not in ("splits", "original_setup", "simulation")})
    print("simulation", out["simulation"])
    plot(out)


if __name__ == "__main__":
    main()
