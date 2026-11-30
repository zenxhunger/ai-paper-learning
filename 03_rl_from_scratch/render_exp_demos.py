#!/usr/bin/env python3
"""Render one side-by-side real-physics GIF per experiment (01, 02, 03, 04)
showing how the actual trained policies behave in CartPole-v1 / Pendulum-v1.
"""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import time

import gymnasium as gym
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
from PIL import Image

from jax_rl_core import (
    RewardScaler,
    RunningMeanStd,
    compute_gae,
    init_adam,
    init_mlp,
    mlp_forward_np,
    to_numpy_tree,
)

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "figures"

BG = "#1B1C20"
PANEL = "#22242A"
TEXT = "#E4E4E4"
GRID = "#323640"
GOLD = "#C9B16B"
CYAN = "#62B6DB"
RED = "#C7656E"
MINT = "#7DD6B4"


def _load(filename: str):
    spec = importlib.util.spec_from_file_location(filename[:-3], ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Generic CartPole & Pendulum multi-panel GIF renderers
# ---------------------------------------------------------------------------

def render_cartpole_panels(
    policies: list[tuple[str, str, list]],
    suptitle: str,
    out_path: Path,
    n_frames: int = 160,
    eval_seed: int = 101,
) -> list[float]:
    """policies: list of (label, color, actor_np_layers)."""
    trajs = []
    full_scores = []
    for label, color, actor in policies:
        env = gym.make("CartPole-v1")
        obs, _ = env.reset(seed=eval_seed)
        score, falls, first_ep = 0.0, 0, None
        states = []
        for _ in range(n_frames):
            states.append((float(obs[0]), float(obs[2]), score, falls))
            act = int(np.argmax(mlp_forward_np(actor, np.asarray(obs, dtype=np.float32))))
            obs, r, term, trunc, _ = env.step(act)
            score += float(r)
            if term or trunc:
                if first_ep is None:
                    first_ep = score
                falls += 1
                score = 0.0
                obs, _ = env.reset(seed=eval_seed + falls)
        # Full deterministic episode score
        obs, _ = env.reset(seed=eval_seed)
        tot, done = 0.0, False
        while not done:
            act = int(np.argmax(mlp_forward_np(actor, np.asarray(obs, dtype=np.float32))))
            obs, r, term, trunc, _ = env.step(act)
            tot += float(r)
            done = term or trunc
        env.close()
        trajs.append((label, color, states, tot))
        full_scores.append(tot)

    k = len(trajs)
    fig, axes = plt.subplots(1, k, figsize=(3.9 * k, 3.2), dpi=95, facecolor=BG)
    if k == 1:
        axes = [axes]
    pil_frames = []
    for idx in range(0, n_frames, 2):
        for ax, (label, color, states, tot) in zip(axes, trajs):
            x, th, sc, fl = states[idx]
            ax.clear()
            ax.set_facecolor(PANEL)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-0.35, 1.55)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ("top", "right", "left", "bottom"):
                ax.spines[sp].set_color(GRID)
            ax.axhline(0.0, color=GRID, linewidth=1.4)
            ax.add_patch(FancyBboxPatch((x - 0.32, 0.0), 0.64, 0.22, boxstyle="round,pad=0.02", facecolor=color, edgecolor="none"))
            px, py = x + 1.05 * np.sin(th), 0.22 + 1.05 * np.cos(th)
            ax.plot([x, px], [0.22, py], color=GOLD, linewidth=5.0, solid_capstyle="round")
            ax.add_patch(Circle((x, 0.22), 0.055, facecolor=TEXT, zorder=5))
            ax.set_title(label, color=color, fontsize=10, fontweight="bold", pad=6)
            sub = f"Score: {int(sc):3d} (falls:{fl})" if fl > 0 else f"Score: {int(sc):3d} / 500"
            ax.text(0.03, 0.89, sub, transform=ax.transAxes, color=TEXT, fontsize=8.8, family="monospace")
        fig.suptitle(suptitle, color=TEXT, fontsize=11, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig)

    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=45, loop=0, optimize=True)
    return full_scores


def render_pendulum_panels(
    policies: list[tuple[str, str, list, RunningMeanStd | None]],
    suptitle: str,
    out_path: Path,
    eval_seed: int = 7,
) -> list[float]:
    trajs = []
    totals = []
    for label, color, actor, rms in policies:
        env = gym.make("Pendulum-v1")
        obs, _ = env.reset(seed=eval_seed)
        score = 0.0
        states = []
        for _ in range(200):
            states.append((float(env.unwrapped.state[0]), score))
            in_obs = rms.normalize(obs) if rms is not None else obs.astype(np.float32)
            act = np.clip(mlp_forward_np(actor, in_obs), -2.0, 2.0)
            obs, r, *_ = env.step(act)
            score += float(r)
        env.close()
        trajs.append((label, color, states))
        totals.append(score)

    k = len(trajs)
    fig, axes = plt.subplots(1, k, figsize=(3.8 * k, 3.5), dpi=95, facecolor=BG)
    if k == 1:
        axes = [axes]
    pil_frames = []
    for idx in range(0, 200, 2):
        for ax, (label, color, states) in zip(axes, trajs):
            th, sc = states[idx]
            ax.clear()
            ax.set_facecolor(PANEL)
            ax.set_xlim(-1.45, 1.45)
            ax.set_ylim(-1.35, 1.45)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ("top", "right", "left", "bottom"):
                ax.spines[sp].set_color(GRID)
            ax.plot([0, 0], [0, 1.15], color=GRID, linestyle="--", linewidth=1.2)
            ax.add_patch(Circle((0, 1.05), 0.06, facecolor="none", edgecolor=MINT, linewidth=1.1, alpha=0.6))
            px, py = -np.sin(th), np.cos(th)
            ax.plot([0, px], [0, py], color=color, linewidth=6.0, solid_capstyle="round")
            ax.add_patch(Circle((0, 0), 0.085, facecolor=TEXT, zorder=5))
            ax.add_patch(Circle((px, py), 0.085, facecolor=GOLD, zorder=5))
            ax.set_title(label, color=color, fontsize=10, fontweight="bold", pad=6)
            ax.text(0.04, 0.90, f"Step {idx:3d}  Score:{sc:6.0f}", transform=ax.transAxes, color=TEXT, fontsize=8.5, family="monospace")
        fig.suptitle(suptitle, color=TEXT, fontsize=11, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig)

    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=45, loop=0, optimize=True)
    return totals


# ---------------------------------------------------------------------------
# Fast trainers returning final policy params for each experiment
# ---------------------------------------------------------------------------

def train_exp01(gamma: float, use_baseline: bool, seed: int = 4):
    m1 = _load("01_reinforce.py")
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = init_mlp(init_key, [4, 64, 64, 2], orthogonal=True, out_scale=0.01)
    opt_state = init_adam(params)
    rng = np.random.default_rng(seed)
    for upd in range(120):
        np_p = to_numpy_tree(params)
        b_obs, b_act, b_ret = [], [], []
        for ep in range(5):
            obs, _ = env.reset(seed=seed * 10000 + upd * 5 + ep)
            eo, ea, er, done = [], [], [], False
            while not done:
                logits = mlp_forward_np(np_p, np.asarray(obs, dtype=np.float32))
                probs = np.exp(logits - np.max(logits)); probs /= probs.sum()
                act = int(rng.choice(2, p=probs))
                next_obs, rew, term, trunc, _ = env.step(act)
                done = term or trunc
                eo.append(obs); ea.append(act); er.append(float(rew)); obs = next_obs
            b_obs.append(np.asarray(eo, dtype=np.float32))
            b_act.append(np.asarray(ea, dtype=np.int32))
            b_ret.append(m1.discounted_returns(er, gamma))
        raw_obs = np.concatenate(b_obs, 0); raw_act = np.concatenate(b_act, 0); ret_arr = np.concatenate(b_ret, 0)
        w = ret_arr - float(np.mean(ret_arr)) if use_baseline else ret_arr
        n = raw_obs.shape[0]; max_len = 2500
        po = np.zeros((max_len, 4), np.float32); pa = np.zeros((max_len,), np.int32)
        pw = np.zeros((max_len,), np.float32); pm = np.zeros((max_len,), np.float32)
        po[:n] = raw_obs; pa[:n] = raw_act; pw[:n] = w; pm[:n] = 1.0
        params, opt_state, _, _ = m1.reinforce_step(params, opt_state, jnp.asarray(po), jnp.asarray(pa), jnp.asarray(pw), jnp.asarray(pm), 3e-3)
    env.close()
    return to_numpy_tree(params)


def train_exp02(gae_lambda: float, seed: int = 0):
    m2 = _load("02_gae_a2c.py")
    env = gym.make("Pendulum-v1")
    obs_rms = RunningMeanStd((3,)); rew_scaler = RewardScaler(0.99)
    key = jax.random.PRNGKey(seed); key, ik = jax.random.split(key)
    params = m2.init_continuous_ac(ik, 3, 1); opt_state = init_adam(params)
    obs, _ = env.reset(seed=seed); obs_rms.update(obs); rng = np.random.default_rng(seed)
    for upd in range(1, 81):
        np_p = to_numpy_tree(params); std_np = np.exp(np_p["log_std"])
        bo = np.zeros((1000, 3), np.float32); ba = np.zeros((1000, 1), np.float32)
        br = np.zeros((1000,), np.float32); bd = np.zeros((1000,), np.float32); bv = np.zeros((1000,), np.float32)
        for t in range(1000):
            no = obs_rms.normalize(obs)
            m = mlp_forward_np(np_p["actor"], no)
            a = (m + std_np * rng.standard_normal(m.shape)).astype(np.float32)
            v = float(mlp_forward_np(np_p["critic"], no)[0])
            nobs, rew, term, trunc, _ = env.step(np.clip(a, -2.0, 2.0)); done = term or trunc
            bo[t], ba[t], br[t], bd[t], bv[t] = no, a, rew_scaler.scale(float(rew), done), float(done), v
            obs = env.reset(seed=seed * 10000 + upd * 1000 + t)[0] if done else nobs
            obs_rms.update(obs)
        nv = jnp.asarray(float(mlp_forward_np(np_p["critic"], obs_rms.normalize(obs))[0]), np.float32)
        adv, ret = compute_gae(jnp.asarray(br), jnp.asarray(bv), jnp.asarray(bd), nv, 0.99, gae_lambda)
        params, opt_state, _, _ = m2.a2c_update(params, opt_state, jnp.asarray(bo), jnp.asarray(ba), adv, ret, 3e-3 * (1 - (upd - 1) / 80))
    env.close()
    return to_numpy_tree(params)["actor"], obs_rms


def train_exp03(use_clip: bool, clip_eps: float, seed: int = 1):
    m3 = _load("03_ppo_clip.py")
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed); key, ik = jax.random.split(key)
    params = m3.init_discrete_ac(ik, 4, 2, orthogonal=True); opt_state = init_adam(params)
    obs, _ = env.reset(seed=seed); rng_env = np.random.default_rng(seed)
    num_updates = 50_000 // 512
    for upd in range(1, num_updates + 1):
        np_p = to_numpy_tree(params)
        bo = np.zeros((512, 4), np.float32); ba = np.zeros((512,), np.int32)
        bl = np.zeros((512,), np.float32); br = np.zeros((512,), np.float32)
        bd = np.zeros((512,), np.float32); bv = np.zeros((512,), np.float32)
        for t in range(512):
            of = np.asarray(obs, np.float32)
            lg = mlp_forward_np(np_p["actor"], of)
            lse = np.log(np.sum(np.exp(lg - np.max(lg)))) + np.max(lg)
            lp = lg - lse
            a = int(rng_env.choice(2, p=np.exp(lp)))
            v = float(mlp_forward_np(np_p["critic"], of)[0])
            nobs, rew, term, trunc, _ = env.step(a); done = term or trunc
            bo[t], ba[t], bl[t], br[t], bd[t], bv[t] = of, a, float(lp[a]), float(rew), float(done), v
            obs = env.reset(seed=seed * 10000 + upd * 512 + t)[0] if done else nobs
        nv = jnp.asarray(float(mlp_forward_np(np_p["critic"], np.asarray(obs, np.float32))[0]), np.float32)
        adv, ret = compute_gae(jnp.asarray(br), jnp.asarray(bv), jnp.asarray(bd), nv, 0.99, 0.95)
        cur_lr = 1e-3 * (1 - (upd - 1) / num_updates)
        rng = np.random.default_rng(seed * 1000 + upd)
        for _ in range(10):
            inds = rng.permutation(512)
            for s in range(0, 512, 128):
                mb = inds[s : s + 128]
                params, opt_state, *_ = m3.ppo_minibatch_step(
                    params, opt_state, jnp.asarray(bo[mb]), jnp.asarray(ba[mb]), jnp.asarray(bl[mb]),
                    adv[mb], ret[mb], cur_lr, clip_eps, use_clip=use_clip, adv_norm=True, max_grad_norm=0.5,
                )
    env.close()
    return to_numpy_tree(params)["actor"]


def train_exp04(use_obs_rew_norm: bool, seed: int = 0):
    m4 = _load("04_details_and_seeds.py")
    env = gym.make("Pendulum-v1")
    obs_rms = RunningMeanStd((3,)); rew_scaler = RewardScaler(0.99)
    key = jax.random.PRNGKey(seed); key, ik = jax.random.split(key)
    params = m4.init_cont_ppo(ik, 3, 1, orthogonal=True); opt_state = init_adam(params)
    obs, _ = env.reset(seed=seed); obs_rms.update(obs); rng_env = np.random.default_rng(seed)
    num_updates = 80_000 // 1024
    for upd in range(1, num_updates + 1):
        np_p = to_numpy_tree(params); ls = np_p["log_std"]; std = np.exp(ls)
        bo = np.zeros((1024, 3), np.float32); ba = np.zeros((1024, 1), np.float32)
        bl = np.zeros((1024,), np.float32); br = np.zeros((1024,), np.float32)
        bd = np.zeros((1024,), np.float32); bv = np.zeros((1024,), np.float32)
        for t in range(1024):
            io_ = obs_rms.normalize(obs) if use_obs_rew_norm else obs.astype(np.float32)
            m = mlp_forward_np(np_p["actor"], io_)
            a = (m + std * rng_env.standard_normal(m.shape)).astype(np.float32)
            lp = float(np.sum(-0.5 * (((a - m) / std) ** 2 + 2 * ls + np.log(2 * np.pi))))
            v = float(mlp_forward_np(np_p["critic"], io_)[0])
            nobs, rew, term, trunc, _ = env.step(np.clip(a, -2.0, 2.0)); done = term or trunc
            bo[t], ba[t], bl[t] = io_, a, lp
            br[t] = rew_scaler.scale(float(rew), done) if use_obs_rew_norm else float(rew)
            bd[t], bv[t] = float(done), v
            obs = env.reset(seed=seed * 10000 + upd * 1024 + t)[0] if done else nobs
            obs_rms.update(obs)
        ni = obs_rms.normalize(obs) if use_obs_rew_norm else obs.astype(np.float32)
        nv = jnp.asarray(float(mlp_forward_np(np_p["critic"], ni)[0]), np.float32)
        adv, ret = compute_gae(jnp.asarray(br), jnp.asarray(bv), jnp.asarray(bd), nv, 0.99, 0.95)
        cur_lr = 1e-3 * (1 - (upd - 1) / num_updates)
        rng = np.random.default_rng(seed * 1000 + upd)
        for _ in range(10):
            inds = rng.permutation(1024)
            for s in range(0, 1024, 128):
                mb = inds[s : s + 128]
                params, opt_state, *_ = m4.ppo_cont_step(
                    params, opt_state, jnp.asarray(bo[mb]), jnp.asarray(ba[mb]), jnp.asarray(bl[mb]),
                    adv[mb], ret[mb], cur_lr, 0.2, adv_norm=True, max_grad_norm=0.5,
                )
    env.close()
    return to_numpy_tree(params)["actor"], (obs_rms if use_obs_rew_norm else None)


def main() -> None:
    t0 = time.time()
    FIGS.mkdir(parents=True, exist_ok=True)

    # Exp 01: 3-panel CartPole (seed 4 shows the clearest contrast!)
    p1a = train_exp01(1.0, False, seed=4)
    p1b = train_exp01(0.99, False, seed=4)
    p1c = train_exp01(0.99, True, seed=4)
    s1 = render_cartpole_panels(
        [("γ=1.0, No Baseline", RED, p1a), ("γ=0.99, No Baseline", GOLD, p1b), ("γ=0.99, + Baseline", MINT, p1c)],
        "Exp 01 · REINFORCE Final Policies (CartPole-v1, seed 4)",
        FIGS / "demo_exp01_reinforce.gif",
    )
    print(f"Exp 01 GIF ({(FIGS / 'demo_exp01_reinforce.gif').stat().st_size/1024:.0f} KB) | scores={s1}")

    # Exp 02: 3-panel Pendulum
    p2a, r2a = train_exp02(0.0, seed=0)
    p2b, r2b = train_exp02(0.95, seed=0)
    p2c, r2c = train_exp02(1.0, seed=0)
    s2 = render_pendulum_panels(
        [("λ=0.00 (1-step TD)", RED, p2a, r2a), ("λ=0.95 (GAE)", MINT, p2b, r2b), ("λ=1.00 (MC)", CYAN, p2c, r2c)],
        "Exp 02 · 1-Epoch A2C + GAE Policies (Pendulum-v1, 80k steps)",
        FIGS / "demo_exp02_gae.gif",
    )
    print(f"Exp 02 GIF ({(FIGS / 'demo_exp02_gae.gif').stat().st_size/1024:.0f} KB) | scores={[round(x) for x in s2]}")

    # Exp 03: 2-panel CartPole (No Clip vs Clip 0.1)
    p3a = train_exp03(False, 0.0, seed=1)
    p3b = train_exp03(True, 0.1, seed=1)
    s3 = render_cartpole_panels(
        [("No Clip (K=10 epochs)", RED, p3a), ("PPO Clip ε=0.1", MINT, p3b)],
        "Exp 03 · PPO Clip vs No-Clip Final Policies (CartPole-v1, seed 1)",
        FIGS / "demo_exp03_ppo_clip.gif",
    )
    print(f"Exp 03 GIF ({(FIGS / 'demo_exp03_ppo_clip.gif').stat().st_size/1024:.0f} KB) | scores={s3}")

    # Exp 04: 2-panel Pendulum (No Obs/Rew Norm vs Full PPO)
    p4a, r4a = train_exp04(False, seed=0)
    p4b, r4b = train_exp04(True, seed=0)
    s4 = render_pendulum_panels(
        [("No Obs & Reward Norm", RED, p4a, r4a), ("Full PPO (All Details On)", MINT, p4b, r4b)],
        "Exp 04 · Implementation Details Ablation (Pendulum-v1, 80k steps)",
        FIGS / "demo_exp04_details.gif",
    )
    print(f"Exp 04 GIF ({(FIGS / 'demo_exp04_details.gif').stat().st_size/1024:.0f} KB) | scores={[round(x) for x in s4]}")
    print(f"All 4 experiment GIFs done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
