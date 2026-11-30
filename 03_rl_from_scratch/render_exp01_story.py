#!/usr/bin/env python3
"""Experiment 01 visuals for the Chinese article. All share colours and round markers 1-4.

  exp01_closeup.gif   one real episode (seed 4, round 60, yellow, episode 2), every step, true state and score
  exp01_outcomes.png  how late-training episodes ended, 5 vs. 20 seeds
  exp01_replay.gif    the real 5 training episodes behind one curve point (seed 4), point rises live
  exp01_score.png     5-seed score curve
  exp01_weights.png   one real off-track episode, weighted three ways
  exp01_gradient.png  grad norm, and grad norm / RMS weight

Needs runs/01_reinforce/{results,diagnostics}.json (01_reinforce.py --all, then 01_diagnostics.py).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

from plot_results import BG, FIGS, GOLD, GRID, MINT, MUTED, RED, ROOT, RUNS, TEXT

plt.rcParams.update({"font.sans-serif": ["Hiragino Sans GB", "DejaVu Sans"], "font.family": "sans-serif", "font.weight": 300, "axes.unicode_minus": False})

SEED = 4
MARKS = {10: "①", 60: "②", 100: "③", 120: "④"}
GROUPS = [
    ("gamma1.0_no_baseline", 1.0, False, RED, "红车", "不打折"),
    ("gamma0.99_no_baseline", 0.99, False, GOLD, "黄车", "打折"),
    ("gamma0.99_with_baseline", 0.99, True, MINT, "绿车", "打折 + 减基线"),
]
DEAD = "#6B7079"

_spec = importlib.util.spec_from_file_location("reinforce01", ROOT / "01_reinforce.py")
m1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m1)


def capture(ref: dict) -> list[dict]:
    """Retrain seed 4, keep the episodes of the marked rounds, and check against results.json."""
    out = []
    for key, gamma, baseline, *_ in GROUPS:
        eps: dict = {}

        def rec(upd, prev, new, weights, episodes):
            if upd in MARKS:
                eps[upd] = episodes

        run = m1.run_single_seed(SEED, gamma, baseline, recorder=rec)
        old = next(r for r in ref[key]["runs"] if r["seed"] == SEED)
        assert run["mean_return"] == old["mean_return"], key
        for upd, e in eps.items():
            assert np.isclose(np.mean([len(s) - 1 for s, _ in e]), old["mean_return"][upd - 1])
        out.append({"eps": eps, "curve": old["mean_return"]})
    return out


def clean(ax, size=20):
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED, labelsize=size, length=0, pad=8)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)


def draw_marks(ax, size=26):
    for r, m in MARKS.items():
        ax.axvline(r, color=MUTED, linewidth=1.2, linestyle=(0, (3, 4)), alpha=0.7, zorder=1)
        ax.text(r, 1.02, m, transform=ax.get_xaxis_transform(), color=TEXT, fontsize=size, ha="center", va="bottom")


def save_gif(frames: list[Image.Image], durations: list[int], name: str) -> None:
    # One palette for all frames: no colour flicker, much smaller file.
    ends = [i for i, d in enumerate(durations) if d > 1000]
    sample = Image.new("RGB", (frames[0].width, frames[0].height * len(ends)))
    for k, i in enumerate(ends):
        sample.paste(frames[i], (0, k * frames[0].height))
    pal = sample.quantize(63, dither=Image.Dither.NONE)
    idx = [np.asarray(f.quantize(palette=pal, dither=Image.Dither.NONE)) for f in frames]
    # Store only the pixels that changed; the rest are transparent (index 63) over the previous frame.
    q = []
    for k, cur in enumerate(idx):
        im = Image.fromarray(cur if k == 0 else np.where(cur == idx[k - 1], 63, cur).astype(np.uint8), "P")
        im.putpalette(pal.getpalette()[: 63 * 3] + [0, 0, 0])
        q.append(im)
    out = FIGS / name
    # sharp (used by the site build) refuses animations above 268 Mpx in total.
    assert len(q) * frames[0].width * frames[0].height < 250_000_000
    q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=False, disposal=1, transparency=63)
    print(f"{out.name}: {len(q)} frames, {sum(durations) / 1000:.0f}s, {out.stat().st_size / 1e6:.1f} MB")


# --------------------------------------------------------------------------- replay

def draw_lanes(ax, episodes, t, color):
    ax.clear()
    ax.set_xlim(-2.95, 2.95)
    ax.set_ylim(-0.4, 8.6)
    ax.axis("off")
    for side in (-2.4, 2.4):
        ax.plot([side, side], [-0.2, 8.5], color=MUTED, linewidth=2, linestyle=(0, (2, 3)))
    for i, (states, terminated) in enumerate(episodes):
        n, y = len(states) - 1, 6.9 - i * 1.72
        ended = t >= n
        x, th = float(states[min(t, n), 0]), float(states[min(t, n), 2])
        lost = ended and terminated
        ax.plot([-2.4, 2.4], [y, y], color=GRID, linewidth=2)
        ax.add_patch(Rectangle((x - 0.3, y), 0.6, 0.32, facecolor=DEAD if lost else color, zorder=3))
        ax.plot([x, x + 1.0 * np.sin(th)], [y + 0.32, y + 0.32 + 1.0 * np.cos(th)], color=DEAD if lost else TEXT, linewidth=5, solid_capstyle="round", zorder=4)
        if ended:
            why = "撑满" if not terminated else ("出轨" if abs(states[-1, 0]) > 2.4 else "杆倒")
            tx, ha = (-0.42, "right") if x > 0 else (0.42, "left")
            ax.text(x + tx, y + 0.62, f"{n} {why}", color=TEXT if lost else color, fontsize=17, ha=ha, va="center", zorder=5)


def render_replay(data: list[dict]) -> None:
    fig = plt.figure(figsize=(10.8, 11.4), dpi=80, facecolor=BG)
    lanes = [fig.add_axes([0.015 + i * 0.33, 0.44, 0.31, 0.40]) for i in range(3)]
    ax = fig.add_axes([0.085, 0.075, 0.885, 0.255])
    head = fig.text(0.5, 0.962, "", color=TEXT, fontsize=30, ha="center", va="center")
    means = []
    for i, (*_, color, car, rule) in enumerate(GROUPS):
        cx = 0.17 + i * 0.33
        fig.text(cx, 0.906, car, color=color, fontsize=27, ha="center", va="center")
        fig.text(cx, 0.868, rule, color=MUTED, fontsize=20, ha="center", va="center")
        means.append(fig.text(cx, 0.422, "", color=color, fontsize=23, ha="center", va="center"))

    frames, durations = [], []

    def shot(ms):
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        durations.append(ms)

    for upd, mark in MARKS.items():
        batch = [d["eps"][upd] for d in data]
        longest = max(len(s) - 1 for b in batch for s, _ in b)
        head.set_text(f"{mark} 第 {upd} 轮：每辆车从同样的 5 个开局出发")
        stride = 2 if longest < 100 else 8
        for t in [*range(0, longest, stride), longest]:
            ax.clear()
            clean(ax)
            ax.set_xlim(0, 124)
            ax.set_ylim(0, 545)
            ax.set_yticks([0, 250, 500])
            ax.set_xticks([1, 30, 60, 90, 120])
            draw_marks(ax)
            ax.text(123, 25, "策略更新轮数", color=MUTED, fontsize=18, ha="right")
            for j, (d, (*_, color, _car, _rule)) in enumerate(zip(data, GROUPS)):
                score = np.mean([min(t, len(s) - 1) for s, _ in d["eps"][upd]])
                past = d["curve"][: upd - 1]
                ax.plot(range(1, upd), past, color=color, linewidth=2.6, alpha=0.9)
                # The live point is a round wider than its neighbour when two cars tie.
                ax.scatter([upd], [score], s=330 - 100 * j, color=color, zorder=6 + j, edgecolor=BG, linewidth=2, clip_on=False)
                draw_lanes(lanes[j], d["eps"][upd], t, color)
                means[j].set_text(f"5 局平均 {score:.0f} 步")
            shot(80)
        durations[-1] = 3200
    plt.close(fig)

    save_gif(frames, durations, "exp01_replay.gif")


# --------------------------------------------------------------------------- close-up of one episode

def closeup_episode(data):
    """Seed 4, round 60, yellow car, episode 2. states[t] is the state after t steps, so score == t."""
    states, terminated = data[1]["eps"][60][1]
    assert len(states) == 163 and terminated and states[-1, 0] < -2.4
    assert np.abs(states[:-1, 0]).max() < 2.4 and np.degrees(np.abs(states[:, 2])).max() < 12
    return states


def render_closeup(data) -> None:
    states = closeup_episode(data)
    deg = np.degrees(states[:, 2])
    print("closeup", "max |angle|", np.abs(deg).max().round(2), [(t, round(float(states[t, 0]), 3), round(float(deg[t]), 2)) for t in (0, 50, 100, 161, 162)])
    fig = plt.figure(figsize=(10.8, 11.8), dpi=80, facecolor=BG)
    scene = fig.add_axes([0.03, 0.50, 0.94, 0.30])
    ax_x = fig.add_axes([0.17, 0.275, 0.79, 0.125])
    ax_a = fig.add_axes([0.17, 0.055, 0.79, 0.125])
    fig.text(0.5, 0.965, "种子 4 · 第 60 轮 · 黄车第 2 局", color=GOLD, fontsize=31, ha="center", va="center")
    head = fig.text(0.5, 0.91, "", color=TEXT, fontsize=34, ha="center", va="center")
    read = fig.text(0.5, 0.855, "", color=TEXT, fontsize=27, ha="center", va="center")

    frames, durations = [], []
    for t in range(163):
        x, th = float(states[t, 0]), float(states[t, 2])
        done = t == 162
        scene.clear()
        scene.axis("off")
        scene.set_xlim(-2.95, 2.95)
        scene.set_ylim(-0.42, 1.5)
        scene.set_aspect("equal", anchor="C")
        for side in (-2.4, 2.4):
            hit = done and side < 0
            scene.plot([side] * 2, [-0.1, 1.45], color=RED if hit else MUTED, linewidth=5 if hit else 3, linestyle="-" if hit else (0, (2, 2)))
            scene.text(side, -0.38, f"边界 {side:g}", color=RED if hit else MUTED, fontsize=24, ha="center", va="bottom")
        scene.plot([-2.95, 2.95], [0, 0], color=GRID, linewidth=4)
        scene.plot([0, 0], [-0.07, 0.07], color=MUTED, linewidth=3)
        scene.add_patch(Rectangle((x - 0.25, 0), 0.5, 0.24, facecolor=GOLD, zorder=3))
        scene.plot([x, x + np.sin(th)], [0.24, 0.24 + np.cos(th)], color=TEXT, linewidth=9, solid_capstyle="round", zorder=4)
        head.set_text(f"第 {t} 步　得分 {t}" + ("　出轨，结束" if done else ""))
        head.set_color(RED if done else TEXT)
        read.set_text(f"车的位置 {x:.2f}　杆子偏 {abs(deg[t]):.1f}°")
        for ax, ys, lim, limit, title, ticks, labels in (
            (ax_x, states[:, 0], (-3.0, 0.6), [-2.4], "车的位置" + ("：越过边界" if done else "（边界 ±2.4）"), [0, -2.4], ["0", "-2.4"]),
            (ax_a, deg, (-15, 15), [-12, 12], "杆子角度" + ("：没到 12°，杆子没倒" if done else "（超过 12° 算倒下）"), [-12, 0, 12], ["-12°", "0°", "12°"]),
        ):
            ax.clear()
            clean(ax, 23)
            ax.grid(False)
            ax.set_xlim(0, 166)
            ax.set_ylim(*lim)
            ax.set_yticks(ticks, labels)
            ax.set_xticks([])
            ax.axhline(0, color=GRID, linewidth=1.5)
            for v in limit:
                ax.axhline(v, color=MUTED, linewidth=2.5, linestyle=(0, (3, 3)))
            ax.plot(range(t + 1), ys[: t + 1], color=GOLD, linewidth=5)
            ax.scatter([t], [ys[t]], s=190, color=RED if done and ax is ax_x else TEXT, zorder=5, clip_on=False)
            ax.set_title(title, color=TEXT, fontsize=26, loc="left", pad=12)
        ax_a.set_xticks([0, 50, 100, 162])
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        durations.append(80)
    durations[0], durations[-1] = 1200, 5000
    plt.close(fig)
    save_gif(frames, durations, "exp01_closeup.gif")


# --------------------------------------------------------------------------- still figures

def plot_outcomes(diag) -> None:
    kinds = [("full", "撑满 500 步", "#4B5563"), ("pole", "杆子倒下", "#9AA0A6"), ("track", "开出轨道", "#E07A3F")]
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 9.6), facecolor=BG)
    fig.subplots_adjust(left=0.15, right=0.96, top=0.75, bottom=0.03, hspace=0.42)
    fig.text(0.04, 0.95, "第 61–120 轮，每局怎么结束？", color=TEXT, fontsize=30, va="center")
    for i, (_, label, color) in enumerate(kinds):
        fig.text(0.04 + 0.32 * i, 0.875, f"■ {label}", color=color if i else "#8B95A5", fontsize=25, va="center")
    for ax, n, note in zip(axes, (5, 20), ("5 个种子：每辆车 1,500 局", "20 个种子：每辆车 6,000 局")):
        clean(ax)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 100)
        ax.set_ylim(2.5, -0.5)
        ax.set_title(note, color=TEXT, fontsize=27, loc="left", pad=14)
        for row, (key, _, _, color, car, _) in enumerate(GROUPS):
            left = 0.0
            for kind, _, face in kinds:
                v = 100 * diag["groups"][key][f"{n}_seeds"]["outcomes_late"].get(kind, 0)
                ax.barh(row, v, left=left, color=face, height=0.68, edgecolor=BG, linewidth=3)
                if v >= 5:
                    ax.text(left + v / 2, row, f"{v:.0f}%", color="#FFFFFF" if kind == "full" else BG, fontsize=24 if v >= 8 else 19, ha="center", va="center")
                left += v
            ax.text(-2, row, car, color=color, fontsize=26, ha="right", va="center")
    finish(fig, "exp01_outcomes.png")


def band(ax, ys, color, label):
    xs, m, s = np.arange(1, 121), np.mean(ys, 0), np.std(ys, 0)
    ax.plot(xs, m, color=color, linewidth=3.4, label=label, zorder=3)
    ax.fill_between(xs, m - s, m + s, color=color, alpha=0.13, linewidth=0)
    return m


def finish(fig, name):
    fig.savefig(FIGS / name, dpi=150, facecolor=BG)
    plt.close(fig)
    print(name)


def legend(fig, y):
    for i, (*_, color, car, rule) in enumerate(GROUPS):
        fig.text(0.085 + [0, 0.29, 0.54][i], y, f"● {car}：{rule}", color=color, fontsize=23, va="center")


def plot_score(ref):
    fig, ax = plt.subplots(figsize=(10.8, 8.4), facecolor=BG)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.77, bottom=0.14)
    clean(ax, 24)
    for key, _, _, color, car, _ in GROUPS:
        band(ax, [r["mean_return"] for r in ref[key]["runs"]], color, car)
    ax.set_xlim(0, 124)
    ax.set_ylim(0, 560)
    ax.set_yticks(range(0, 501, 100))
    ax.set_xticks([1, 30, 60, 90, 120])
    draw_marks(ax)
    fig.text(0.085, 0.945, "得分：一局平均撑了多少步？", color=TEXT, fontsize=28, va="center")
    legend(fig, 0.875)
    fig.text(0.97, 0.02, "策略更新轮数", color=MUTED, fontsize=23, ha="right")
    finish(fig, "exp01_score.png")


def weights_example(data):
    """Yellow car, round 60, episode 2: a real 162-step run that left the track."""
    eps = data[1]["eps"][60]
    lens = [len(s) - 1 for s, _ in eps]
    states, terminated = eps[1]
    assert lens[1] == 162 and terminated and abs(states[-1, 0]) > 2.4
    r99 = [m1.discounted_returns([1.0] * n, 0.99) for n in lens]
    base = float(np.concatenate(r99).mean())
    r1 = m1.discounted_returns([1.0] * 162, 1.0)
    flip = int(np.argmax(r99[1] - base < 0)) + 1
    print(f"weights: lens={lens} baseline={base:.1f} first/last red={r1[0]:.0f}/{r1[-1]:.0f} "
          f"yellow={r99[1][0]:.1f}/{r99[1][-1]:.1f} green={r99[1][0] - base:.1f}/{r99[1][-1] - base:.1f} first negative step={flip} "
          f"x there={states[flip - 1, 0]:.2f}, steps negative={162 - flip + 1}; first-step weights gamma=.99: {[round(float(r[0]), 1) for r in r99]}")
    return states, r1, r99[1], base, flip


def plot_weights(data):
    states, r1, r99, base, flip = weights_example(data)
    xs = np.arange(1, 163)
    fig, (a0, ax) = plt.subplots(2, 1, figsize=(10.8, 10.4), facecolor=BG, sharex=True, height_ratios=[1, 2.1])
    fig.subplots_adjust(left=0.12, right=0.97, top=0.86, bottom=0.095, hspace=0.3)
    clean(a0, 24)
    clean(ax, 24)
    a0.plot(xs, states[:162, 0], color=TEXT, linewidth=3.4)
    a0.axhline(-2.4, color=MUTED, linewidth=2, linestyle=(0, (2, 3)))
    a0.text(2, -2.28, "左侧边界", color=MUTED, fontsize=23, va="bottom")
    a0.set_ylim(-2.7, 0.6)
    a0.set_yticks([0, -2.4], ["轨道\n中央", "出轨"])
    a0.set_title("推车之前，车在哪里", color=TEXT, fontsize=26, loc="left", pad=10)
    for w, color in ((r1, RED), (r99, GOLD), (r99 - base, MINT)):
        ax.plot(xs, w, color=color, linewidth=3.8, zorder=3)
    ax.axhline(0, color=TEXT, linewidth=1.6)
    ax.axhspan(-95, 0, color=MINT, alpha=0.08, linewidth=0)
    for a in (a0, ax):
        a.axvline(flip, color=MINT, linewidth=1.6, linestyle=(0, (3, 4)))
    ax.set_xlim(0, 166)
    ax.set_ylim(-95, 175)
    ax.set_yticks([-50, 0, 50, 100, 150])
    ax.set_xticks([1, 40, 80, 120, 162])
    ax.text(60, 124, "红：不打折，从 162 到 1", color=RED, fontsize=24)
    ax.text(3, 30, "黄：打折，全是正数", color=GOLD, fontsize=24)
    ax.text(flip + 3, -84, f"绿：第 {flip} 个起变成负数", color=MINT, fontsize=24)
    ax.set_title("每个动作拿到的权重", color=TEXT, fontsize=26, loc="left", pad=10)
    fig.text(0.04, 0.955, "还是这一局：三种算法怎么给权重？", color=TEXT, fontsize=28, va="center")
    fig.text(0.97, 0.02, "这一局的第几个动作", color=MUTED, fontsize=23, ha="right")
    finish(fig, "exp01_weights.png")


def plot_gradient(ref, diag):
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 10.6), facecolor=BG)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.81, bottom=0.075, hspace=0.52)
    for key, _, _, color, car, _ in GROUPS:
        g = np.array([r["grad_norm"] for r in ref[key]["runs"]])
        w = np.array(diag["groups"][key]["rms_w"])
        # Medians, not mean +/- std: on a log axis the lower band would be distorted.
        for ax, ys in zip(axes, (g, g / w)):
            ax.plot(range(1, 121), np.median(ys, 0), color=color, linewidth=3.2, label=car)
    for ax, title in zip(axes, ("上：梯度有多大？三条线拉开了", "下：除以权重大小以后，三条线叠到了一起")):
        clean(ax)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(0, 124)
        ax.set_xticks([1, 30, 60, 90, 120])
        draw_marks(ax)
        ax.set_title(title, color=TEXT, fontsize=22, loc="left", pad=46)
    # Same number of decades on both axes, so the vertical gaps can be compared by eye.
    axes[0].set_ylim(0.3, 60)
    axes[0].set_yticks([1, 3, 10, 30])
    axes[1].set_ylim(0.005, 1)
    axes[1].set_yticks([0.01, 0.03, 0.1, 0.3, 1])
    fig.text(0.105, 0.965, "梯度：这一轮算出的更新信号有多大？", color=TEXT, fontsize=28, va="center")
    legend(fig, 0.922)
    fig.text(0.97, 0.018, "策略更新轮数", color=MUTED, fontsize=18, ha="right")
    finish(fig, "exp01_gradient.png")


def main() -> None:
    ref = json.loads((RUNS / "01_reinforce" / "results.json").read_text())
    diag = json.loads((RUNS / "01_reinforce" / "diagnostics.json").read_text())
    data = capture(ref)
    for upd, mark in MARKS.items():
        print(mark, upd, [[len(s) - 1 for s, _ in d["eps"][upd]] for d in data], [d["curve"][upd - 1] for d in data])
    plot_score(ref)
    plot_outcomes(diag)
    render_closeup(data)
    plot_weights(data)
    plot_gradient(ref, diag)
    render_replay(data)


if __name__ == "__main__":
    main()
