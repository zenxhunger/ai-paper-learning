#!/usr/bin/env python3
"""Experiment 02 visuals for the Chinese article (both fixes on). Same colours and round markers throughout.

  exp02_replay.gif    the real 5 training episodes behind one curve point, point falls live
  exp02_ev.png        first attempt: critic scored by its own target vs. by rewards actually collected
  exp02_score.png     fixed setup, score curve (20 seeds) with the random-policy line
  exp02_gradient.png  what lambda trades off, measured on gradients

Needs runs/02_gae_a2c/{fixed,diagnostics}.json (02_gae_a2c.py --all, then 02_diagnostics.py).
"""
from __future__ import annotations

import importlib.util
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from PIL import Image

from plot_results import BG, CYAN, FIGS, GRID, MINT, MUTED, RED, ROOT, RUNS, TEXT
from render_exp01_story import clean, finish, save_gif

SEED = 0
MARKS = {10: "①", 40: "②", 200: "③", 400: "④"}
GROUPS = [(0.0, RED, "λ = 0", "只看一步"), (0.95, MINT, "λ = 0.95", "远处影响变小"), (1.0, CYAN, "λ = 1", "看到底")]
FIXED = dict(total_steps=400_000, extra_critic_steps=20, bootstrap_timeout=True)

_spec = importlib.util.spec_from_file_location("a2c02", ROOT / "02_gae_a2c.py")
m2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m2)


def draw_marks(ax, size=26):
    for r, m in MARKS.items():
        ax.axvline(r, color=MUTED, linewidth=1.2, linestyle=(0, (3, 4)), alpha=0.7, zorder=1)
        ax.text(r, 1.02, m, transform=ax.get_xaxis_transform(), color=TEXT, fontsize=size, ha="center", va="bottom")


def random_line(ax, y, x=396):
    ax.axhline(y, color=TEXT, linewidth=1.8, linestyle=(0, (5, 4)), zorder=2)
    ax.text(x, y - 18, f"随机乱动 {y:.0f}", color=TEXT, fontsize=18, va="top", ha="right")


def capture(fixed) -> list[dict]:
    out = []
    for lam, *_ in GROUPS:
        eps: dict = {}

        def rec(upd, params, obs_rms, scaler, theta, rew):
            if upd in MARKS:
                eps[upd] = (theta.copy(), np.cumsum(rew, 1))

        run = m2.run_single_seed(SEED, lam, recorder=rec, **FIXED)
        old = next(r for r in fixed[str(lam)] if r["seed"] == SEED)
        assert run["mean_return"] == old["mean_return"], lam
        for upd, (_, cum) in eps.items():
            assert np.isclose(cum[:, -1].mean(), old["mean_return"][upd - 1], atol=0.1), (lam, upd)
        out.append({"eps": eps, "curve": old["mean_return"]})
    return out


CELLS = [(-1.55, 1.5), (1.55, 1.5), (0, 0), (-1.55, -1.5), (1.55, -1.5)]


def draw_pendulums(ax, theta, color):
    ax.clear()
    ax.set_xlim(-2.75, 2.75)
    ax.set_ylim(-2.7, 2.7)
    ax.set_aspect("equal")
    ax.axis("off")
    for (cx, cy), th in zip(CELLS, theta):
        ax.add_patch(Circle((cx, cy), 1.0, facecolor="none", edgecolor=GRID, linewidth=1.6))
        ax.plot([cx, cx], [cy + 0.86, cy + 1.14], color=MUTED, linewidth=3)  # the goal: straight up
        up = np.cos(th) > np.cos(np.pi / 6)
        ax.plot([cx, cx - 0.92 * np.sin(th)], [cy, cy + 0.92 * np.cos(th)], color=color if up else TEXT,
                linewidth=8 if up else 5, solid_capstyle="round")
        ax.add_patch(Circle((cx, cy), 0.09, facecolor=MUTED, zorder=5))


def render_replay(data, rand) -> None:
    fig = plt.figure(figsize=(10.8, 11.4), dpi=80, facecolor=BG)
    cols = [fig.add_axes([0.015 + i * 0.33, 0.45, 0.31, 0.385]) for i in range(3)]
    ax = fig.add_axes([0.105, 0.075, 0.865, 0.255])
    head = fig.text(0.5, 0.962, "", color=TEXT, fontsize=30, ha="center", va="center")
    means = []
    for i, (_, color, name, rule) in enumerate(GROUPS):
        cx = 0.17 + i * 0.33
        fig.text(cx, 0.906, name, color=color, fontsize=27, ha="center", va="center")
        fig.text(cx, 0.868, rule, color=MUTED, fontsize=20, ha="center", va="center")
        means.append(fig.text(cx, 0.425, "", color=color, fontsize=23, ha="center", va="center"))
    frames, durations = [], []
    for upd, mark in MARKS.items():
        head.set_text(f"{mark} 第 {upd} 轮：每组从同样的 5 个开局出发")
        for t in [*range(0, 200, 4), 199]:
            ax.clear()
            clean(ax)
            ax.set_xlim(0, 412)
            ax.set_ylim(-1750, 60)
            ax.set_yticks([0, -500, -1000, -1500])
            ax.set_xticks([1, 100, 200, 300, 400])
            draw_marks(ax)
            random_line(ax, rand)
            ax.text(408, -1710, "策略更新轮数", color=MUTED, fontsize=18, ha="right")
            for j, (d, (_, color, *_r)) in enumerate(zip(data, GROUPS)):
                theta, cum = d["eps"][upd]
                score = cum[:, t].mean()
                past = np.array(d["curve"][: upd - 1])
                ax.plot(range(1, upd), past, color=color, linewidth=1.8, alpha=0.75)
                ax.scatter([upd], [score], s=330 - 100 * j, color=color, zorder=6 + j, edgecolor=BG, linewidth=2, clip_on=False)
                draw_pendulums(cols[j], theta[:, t], color)
                means[j].set_text(f"5 局平均 {score:.0f} 分")
            fig.canvas.draw()
            frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
            durations.append(100)
        durations[-1] = 3200
    plt.close(fig)
    save_gif(frames, durations, "exp02_replay.gif")


def plot_score(fixed, rand) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 6.6), facecolor=BG)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.75, bottom=0.12)
    clean(ax)
    # Each point is already a mean of 5 episodes with random starts; smooth 10 rounds to see the trend.
    kernel = np.ones(10) / 10
    for lam, color, *_ in GROUPS:
        ys = np.array([np.convolve(r["mean_return"], kernel, "valid") for r in fixed[str(lam)]])
        xs, m, s = np.arange(10, 401), ys.mean(0), ys.std(0)
        ax.plot(xs, m, color=color, linewidth=3.4, zorder=3)
        ax.fill_between(xs, m - s, m + s, color=color, alpha=0.13, linewidth=0)
    ax.set_xlim(0, 412)
    ax.set_ylim(-1700, -800)
    ax.set_yticks(range(-1600, -799, 200))
    ax.set_xticks([1, 100, 200, 300, 400])
    draw_marks(ax)
    random_line(ax, rand)
    fig.text(0.105, 0.945, "得分：有没有比随机乱动更好？", color=TEXT, fontsize=28, va="center")
    for i, (_, color, name, _r) in enumerate(GROUPS):
        fig.text(0.105 + 0.22 * i, 0.875, f"● {name}", color=color, fontsize=20, va="center")
    fig.text(0.97, 0.025, "策略更新轮数", color=MUTED, fontsize=18, ha="right")
    finish(fig, "exp02_score.png")


def hbars(ax, values, title, note, fmt="{:.2f}", lim=None):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(2.6, -0.6)
    lo, hi = lim
    ax.set_xlim(lo, hi)
    ax.axvline(0, color=MUTED, linewidth=1.4)
    for i, (v, (_, color, name, _r)) in enumerate(zip(values, GROUPS)):
        ax.barh(i, v, color=color, height=0.56)
        pad = (hi - lo) * 0.012
        ax.text(v + pad if v >= 0 else v - pad, i, fmt.format(v), color=color, fontsize=22, va="center", ha="left" if v >= 0 else "right")
        ax.text(-0.02, i, name, transform=ax.get_yaxis_transform(), color=color, fontsize=20, va="center", ha="right")
    ax.set_title(title, color=TEXT, fontsize=23, loc="left", pad=38)
    ax.text(0, 1.04, note, transform=ax.transAxes, color=MUTED, fontsize=18, va="bottom")


def plot_gradient(diag) -> None:
    g = diag["gradient"]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 12.0), facecolor=BG)
    fig.subplots_adjust(left=0.19, right=0.88, top=0.86, bottom=0.05, hspace=0.6)
    fig.text(0.04, 0.965, "同一批数据，只换 λ，更新方向有什么不同？", color=TEXT, fontsize=27, va="center")
    fig.text(0.96, 0.885, "平均", color=MUTED, fontsize=18, ha="right", va="center")
    rng = np.random.default_rng(0)
    panels = (
        ("agreement", "稳不稳定？", "换一批 5 局，方向还像不像"),
        ("alignment", "准不准？", "400 批取平均后，离参考方向有多近"),
        ("single", "合起来：单次更新有多接近参考方向？", "每次只用 5 局，训练时就是这样"),
    )
    for ax, (key, title, note) in zip(axes, panels):
        clean(ax, 18)
        ax.grid(False)
        ax.set_xlim(-1, 1)
        ax.set_ylim(2.55, -0.55)
        ax.set_yticks([])
        ax.set_xticks([-1, 0, 1], ["-1 相反", "0 无关", "1 相同"])
        ax.axvline(0, color=MUTED, linewidth=1.6)
        for i, (lam, color, name, _r) in enumerate(GROUPS):
            v = np.array([x[str(lam)][key] for x in g])
            ax.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=60, color=color, alpha=0.4, linewidth=0)
            ax.plot([v.mean()] * 2, [i - 0.36, i + 0.36], color=TEXT, linewidth=4, solid_capstyle="round", zorder=5)
            ax.text(-0.03, i, name, transform=ax.get_yaxis_transform(), color=color, fontsize=20, va="center", ha="right")
            ax.text(1.12, i, f"{v.mean():.2f}", transform=ax.get_yaxis_transform(), color=color, fontsize=22, va="center", ha="right")
        ax.set_title(title, color=TEXT, fontsize=23, loc="left", pad=36)
        ax.text(0, 1.04, note, transform=ax.transAxes, color=MUTED, fontsize=18, va="bottom")
    finish(fig, "exp02_gradient.png")


def plot_ev(diag) -> None:
    a = diag["ablation"]["80k (first attempt)"]
    print("EV first attempt", {l: (np.mean(x["self_ev"]), np.mean(x["real_ev_cut_at_200"]), x["real_ev_cut_at_200"]) for l, x in a.items()})
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 8.0), facecolor=BG)
    fig.subplots_adjust(left=0.19, right=0.95, top=0.80, bottom=0.03, hspace=0.62)
    fig.text(0.19, 0.945, "同一个 Critic，换一份标准答案", color=TEXT, fontsize=28, va="center", ha="left")
    own = [np.mean(a[str(l)]["self_ev"]) for l, *_ in GROUPS]
    real = [np.mean(a[str(l)]["real_ev_cut_at_200"]) for l, *_ in GROUPS]
    lim = (1.22 * min(real), 1.35)
    hbars(axes[0], own, "和训练目标比", "λ 越小，目标里 Critic 自己的估计越多", lim=lim)
    hbars(axes[1], real, "和实际拿到的回报比", "三组用同一种标准，不含 Critic 的估计", lim=lim)
    finish(fig, "exp02_ev.png")


def main() -> None:
    fixed = json.loads((RUNS / "02_gae_a2c" / "fixed.json").read_text())
    diag = json.loads((RUNS / "02_gae_a2c" / "diagnostics.json").read_text())
    rand = diag["random"]["mean"]
    plot_score(fixed, rand)
    plot_gradient(diag)
    plot_ev(diag)
    if "--stills" in sys.argv:
        return
    data = capture(fixed)
    for upd, mark in MARKS.items():
        for (_, _, name, _), d in zip(GROUPS, data):
            th, cum = d["eps"][upd]
            up = np.cos(th) > np.cos(np.pi / 6)
            print(mark, upd, name, "score", round(d["curve"][upd - 1]), "per ep", cum[:, -1].round().astype(int).tolist(),
                  "upright %", (100 * up.mean(1)).round().astype(int).tolist())
    render_replay(data, rand)


if __name__ == "__main__":
    main()
