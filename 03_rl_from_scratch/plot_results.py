#!/usr/bin/env python3
"""Plot all 4 RL-A experiment figures from runs/*/results.json.

Palette matches our paper-video-style dark minimal theme:
  bg=#1B1C20, text=#E4E4E4, gold=#C9B16B, cyan=#62B6DB, red=#C7656E, mint=#7DD6B4.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
FIGS = ROOT / "figures"

BG = "#1B1C20"
PANEL = "#22242A"
TEXT = "#E4E4E4"
MUTED = "#9AA0A6"
GRID = "#323640"
GOLD = "#C9B16B"
CYAN = "#62B6DB"
RED = "#C7656E"
MINT = "#7DD6B4"


def style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=10)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)


def plot_mean_std(ax, xs, ys_list, label: str, color: str, ls: str = "-") -> None:
    arr = np.asarray(ys_list, dtype=np.float64)
    mean = np.mean(arr, axis=0)
    std = np.std(arr, axis=0)
    ax.plot(xs, mean, label=label, color=color, linewidth=2.2, linestyle=ls)
    ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.18, linewidth=0)


def make_fig1_reinforce() -> None:
    data = json.loads((RUNS / "01_reinforce" / "results.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=BG)
    specs = [
        ("gamma1.0_no_baseline", "γ=1.0, No Baseline", RED),
        ("gamma0.99_no_baseline", "γ=0.99, No Baseline", GOLD),
        ("gamma0.99_with_baseline", "γ=0.99, + Mean Baseline", MINT),
    ]
    for key, label, col in specs:
        runs = data[key]["runs"]
        xs = runs[0]["updates"]
        plot_mean_std(ax1, xs, [r["mean_return"] for r in runs], label, col)
        plot_mean_std(ax2, xs, [r["grad_norm"] for r in runs], label, col)

    style_ax(ax1, "01 · CartPole-v1 Return (5 seeds)", "Policy Update", "Batch Mean Return")
    style_ax(ax2, "01 · Gradient Norm Noise (Log Scale)", "Policy Update", "Global Grad L2 Norm")
    ax2.set_yscale("log")
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9, frameon=True)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9, frameon=True)
    fig.suptitle("Module 01 (Pure JAX): REINFORCE — Discount & Baseline Variance Reduction", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "01_reinforce.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_fig2_gae() -> None:
    data = json.loads((RUNS / "02_gae_a2c" / "results.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=BG)
    specs = [
        ("gae_lambda_0.00", "λ=0.00 (1-step TD: low var, high bias)", RED),
        ("gae_lambda_0.95", "λ=0.95 (GAE sweet spot)", MINT),
        ("gae_lambda_1.00", "λ=1.00 (Monte Carlo: unbiased, noisy)", CYAN),
    ]
    for key, label, col in specs:
        runs = data[key]["runs"]
        xs = np.asarray(runs[0]["steps"]) / 1000.0
        plot_mean_std(ax1, xs, [r["mean_return"] for r in runs], label, col)
        plot_mean_std(ax2, xs, [r["explained_variance"] for r in runs], label, col)

    style_ax(ax1, "02 · Pendulum-v1 Return (5 seeds)", "Env Steps (k)", "Episode Return (higher = better)")
    style_ax(ax2, "02 · Critic Explained Variance (EV)", "Env Steps (k)", "Explained Variance (1.0 = ideal)")
    ax2.set_ylim(-0.5, 1.05)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=9)
    fig.suptitle("Module 02 (Pure JAX): Actor-Critic + GAE λ Tradeoff", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "02_gae_a2c.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_fig3_ppo() -> None:
    data = json.loads((RUNS / "03_ppo_clip" / "results.json").read_text())
    cr_path = RUNS / "04_details_and_seeds" / "results.json"
    cleanrl = json.loads(cr_path.read_text())["cleanrl_cartpole"] if cr_path.exists() else None

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), facecolor=BG)
    specs = [
        ("no_clip", "No Clip (K=10 epochs)", RED, "-"),
        ("clip_0.1", "PPO Clip ε=0.1", CYAN, "-"),
        ("clip_0.2", "PPO Clip ε=0.2 (JAX)", MINT, "-"),
        ("clip_0.5", "PPO Clip ε=0.5", GOLD, "-"),
    ]
    for key, label, col, ls in specs:
        if key not in data:
            continue
        runs = data[key]["runs"]
        xs = np.asarray(runs[0]["steps"]) / 1000.0
        plot_mean_std(ax1, xs, [r["mean_return"] for r in runs], label, col, ls)
        plot_mean_std(ax2, xs, [r["approx_kl"] for r in runs], label, col, ls)
        plot_mean_std(ax3, xs, [np.asarray(r["clipfrac"]) * 100.0 for r in runs], label, col, ls)

    # Overlay CleanRL PyTorch reference if Module 04 has already run
    if cleanrl is not None:
        cr_xs = np.asarray(cleanrl["runs"][0]["steps"]) / 1000.0
        plot_mean_std(ax1, cr_xs, [r["mean_return"] for r in cleanrl["runs"]], "CleanRL PyTorch ε=0.2", "#FFFFFF", "--")

    style_ax(ax1, "03 · CartPole-v1 Return & CleanRL Check", "Env Steps (k)", "Episode Return (max 500)")
    style_ax(ax2, "03 · Policy Drift (Approx KL)", "Env Steps (k)", "Approx KL Divergence")
    ax2.set_yscale("symlog", linthresh=0.01)
    style_ax(ax3, "03 · Clip Fraction (Safety Fence Hit %)", "Env Steps (k)", "Clipped Samples (%)")
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5, loc="lower right")
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)
    ax3.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)
    fig.suptitle("Module 03 (Pure JAX vs PyTorch): PPO Clip Safety Rope & Diagnostics", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "03_ppo_clip.png", dpi=180, facecolor=BG)
    plt.close(fig)


def make_fig4_details_seeds() -> None:
    data = json.loads((RUNS / "04_details_and_seeds" / "results.json").read_text())
    ab = data["ablations"]
    sa = data["seed_analysis"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.7), facecolor=BG)
    specs = [
        ("full_ppo", "Full PPO (all details on)", MINT),
        ("default_init", "No Orthogonal 0.01 Init", GOLD),
        ("no_grad_clip_advnorm", "No Grad Clip & Adv Norm", CYAN),
        ("no_obs_rew_norm", "No Obs & Reward Norm", RED),
    ]
    for key, label, col in specs:
        runs = ab[key]["runs"][:5]
        xs = np.asarray(runs[0]["steps"]) / 1000.0
        plot_mean_std(ax1, xs, [r["mean_return"] for r in runs], label, col)

    # Panel 2: 10-seed fork (top-5 vs bottom-5 of IDENTICAL algorithm & hyperparams)
    runs_10 = sorted(ab["full_ppo"]["runs"], key=lambda r: r["final_10_mean"])
    xs10 = np.asarray(runs_10[0]["steps"]) / 1000.0
    plot_mean_std(ax2, xs10, [r["mean_return"] for r in runs_10[5:]], f"Best 5 seeds (mean={sa['top5_mean']:.0f})", MINT)
    plot_mean_std(ax2, xs10, [r["mean_return"] for r in runs_10[:5]], f"Worst 5 seeds (mean={sa['bottom5_mean']:.0f})", RED)
    for r in runs_10:
        ax2.plot(xs10, r["mean_return"], color=MUTED, alpha=0.22, linewidth=0.9)

    style_ax(ax1, "04A · PPO Details Ablation on Pendulum-v1 (5 seeds)", "Env Steps (k)", "Episode Return")
    style_ax(
        ax2,
        f"04B · Same PPO, 10 Random Seeds (top5 vs bot5 p={sa['cherry_pick_p']:.4f})",
        "Env Steps (k)",
        "Episode Return",
    )
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.8)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8.8)
    fig.suptitle("Module 04 (Pure JAX): Implementation Details & Random Seed Variance", color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS / "04_details_and_seeds.png", dpi=180, facecolor=BG)
    plt.close(fig)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Plot RL-A experiment figures")
    parser.add_argument("--only", choices=["01", "02", "03", "04", "all"], default="all")
    args = parser.parse_args()

    FIGS.mkdir(parents=True, exist_ok=True)
    builders = {
        "01": make_fig1_reinforce,
        "02": make_fig2_gae,
        "03": make_fig3_ppo,
        "04": make_fig4_details_seeds,
    }
    targets = list(builders.keys()) if args.only == "all" else [args.only]
    for k in targets:
        builders[k]()
    print("Generated figures:", [f"figures/{k}_*.png" for k in targets], "in", FIGS)


if __name__ == "__main__":
    main()
