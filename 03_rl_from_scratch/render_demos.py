#!/usr/bin/env python3
"""Render side-by-side (Random vs Trained Pure-JAX PPO) dark-theme GIF demos
for CartPole-v1 and Pendulum-v1 using real physics states from gymnasium.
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
    mlp_forward_np,
    to_numpy_tree,
)

ROOT = Path(__file__).resolve().parent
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


def _load_mod(filename: str):
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), ROOT / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. Train & Record CartPole-v1 (Pure JAX PPO)
# ---------------------------------------------------------------------------

def train_cartpole_ppo(seed: int = 0, total_steps: int = 50_000):
    m3 = _load_mod("03_ppo_clip.py")
    env = gym.make("CartPole-v1")
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = m3.init_discrete_ac(init_key, 4, 2, orthogonal=True)
    opt_state = init_adam(params)
    obs, _ = env.reset(seed=seed)
    rng_env = np.random.default_rng(seed)

    rollout_len = 512
    num_updates = total_steps // rollout_len
    mb_size = rollout_len // 4

    for upd in range(1, num_updates + 1):
        np_p = to_numpy_tree(params)
        b_obs = np.zeros((rollout_len, 4), dtype=np.float32)
        b_act = np.zeros((rollout_len,), dtype=np.int32)
        b_logp = np.zeros((rollout_len,), dtype=np.float32)
        b_rew = np.zeros((rollout_len,), dtype=np.float32)
        b_done = np.zeros((rollout_len,), dtype=np.float32)
        b_val = np.zeros((rollout_len,), dtype=np.float32)
        for t in range(rollout_len):
            obs_f = np.asarray(obs, dtype=np.float32)
            logits = mlp_forward_np(np_p["actor"], obs_f)
            lse = np.log(np.sum(np.exp(logits - np.max(logits)))) + np.max(logits)
            log_probs = logits - lse
            act = int(rng_env.choice(2, p=np.exp(log_probs)))
            val = float(mlp_forward_np(np_p["critic"], obs_f)[0])
            next_obs, rew, term, trunc, _ = env.step(act)
            done = term or trunc
            b_obs[t], b_act[t], b_logp[t] = obs_f, act, float(log_probs[act])
            b_rew[t], b_done[t], b_val[t] = float(rew), float(done), val
            obs = env.reset(seed=seed * 10000 + upd * rollout_len + t)[0] if done else next_obs
        next_val = jnp.asarray(float(mlp_forward_np(np_p["critic"], np.asarray(obs, dtype=np.float32))[0]), dtype=jnp.float32)
        adv, ret = compute_gae(jnp.asarray(b_rew), jnp.asarray(b_val), jnp.asarray(b_done), next_val, 0.99, 0.95)
        cur_lr = 1e-3 * (1.0 - (upd - 1) / num_updates)
        rng = np.random.default_rng(seed * 1000 + upd)
        for _ in range(10):
            inds = rng.permutation(rollout_len)
            for s in range(0, rollout_len, mb_size):
                mb = inds[s : s + mb_size]
                params, opt_state, *_ = m3.ppo_minibatch_step(
                    params, opt_state,
                    jnp.asarray(b_obs[mb]), jnp.asarray(b_act[mb]), jnp.asarray(b_logp[mb]),
                    adv[mb], ret[mb], cur_lr, 0.1, use_clip=True, adv_norm=True, max_grad_norm=0.5,
                )
    env.close()
    return to_numpy_tree(params)


def record_cartpole_gif(np_params, out_path: Path, n_frames: int = 160) -> tuple[float, float]:
    env_rand = gym.make("CartPole-v1")
    env_ppo = gym.make("CartPole-v1")
    rng = np.random.default_rng(42)

    o_r, _ = env_rand.reset(seed=101)
    o_p, _ = env_ppo.reset(seed=101)
    score_r, score_p = 0.0, 0.0
    last_rand_ep = 0.0
    falls_r = 0

    states_r, states_p = [], []
    for f in range(n_frames):
        states_r.append((float(o_r[0]), float(o_r[2]), score_r, falls_r))
        states_p.append((float(o_p[0]), float(o_p[2]), score_p))

        a_r = int(rng.integers(0, 2))
        o_r, r_r, term_r, trunc_r, _ = env_rand.step(a_r)
        score_r += float(r_r)
        if term_r or trunc_r:
            last_rand_ep = score_r
            falls_r += 1
            score_r = 0.0
            o_r, _ = env_rand.reset(seed=101 + falls_r)

        logits = mlp_forward_np(np_params["actor"], np.asarray(o_p, dtype=np.float32))
        a_p = int(np.argmax(logits))
        o_p, r_p, term_p, trunc_p, _ = env_ppo.step(a_p)
        score_p += float(r_p)
        if term_p or trunc_p:
            break

    # Also verify full episode score of trained PPO
    o_eval, _ = env_ppo.reset(seed=101)
    full_ppo_score = 0.0
    done = False
    while not done:
        a_p = int(np.argmax(mlp_forward_np(np_params["actor"], np.asarray(o_eval, dtype=np.float32))))
        o_eval, r_p, term_p, trunc_p, _ = env_ppo.step(a_p)
        full_ppo_score += float(r_p)
        done = term_p or trunc_p
    env_rand.close()
    env_ppo.close()

    pil_frames = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.3), dpi=100, facecolor=BG)
    for idx in range(0, len(states_p), 2):
        xr, tr, sr, fr = states_r[idx]
        xp, tp, sp = states_p[idx]
        for ax, x, th, title, color, subtitle in [
            (ax1, xr, tr, "Before Training · Random", RED, f"Score: {int(sr):3d}  (falls: {fr})"),
            (ax2, xp, tp, "After JAX PPO · Trained", MINT, f"Score: {int(sp):3d} / 500"),
        ]:
            ax.clear()
            ax.set_facecolor(PANEL)
            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-0.35, 1.55)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_name in ("top", "right", "left", "bottom"):
                ax.spines[sp_name].set_color(GRID)
            ax.axhline(0.0, color=GRID, linewidth=1.5)
            cart = FancyBboxPatch((x - 0.32, 0.0), 0.64, 0.22, boxstyle="round,pad=0.02", facecolor=color, edgecolor="none")
            ax.add_patch(cart)
            pole_len = 1.05
            px = x + pole_len * np.sin(th)
            py = 0.22 + pole_len * np.cos(th)
            ax.plot([x, px], [0.22, py], color=GOLD, linewidth=5.5, solid_capstyle="round")
            ax.add_patch(Circle((x, 0.22), 0.055, facecolor=TEXT, zorder=5))
            ax.set_title(title, color=color, fontsize=10.5, fontweight="bold", pad=6)
            ax.text(0.03, 0.90, subtitle, transform=ax.transAxes, color=TEXT, fontsize=9.5, family="monospace")
        fig.suptitle("CartPole-v1 · Real Physics Rollout (Random vs Pure-JAX PPO)", color=TEXT, fontsize=11, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig)

    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=45,
        loop=0,
        optimize=True,
    )
    return last_rand_ep, full_ppo_score


# ---------------------------------------------------------------------------
# 2. Train & Record Pendulum-v1 (Pure JAX PPO, 240k steps to fully swing up!)
# ---------------------------------------------------------------------------

def train_pendulum_ppo(seed: int = 0, total_steps: int = 160_000):
    m4 = _load_mod("04_details_and_seeds.py")
    env = gym.make("Pendulum-v1")
    gamma = 0.9
    obs_rms = RunningMeanStd(shape=(3,))
    rew_scaler = RewardScaler(gamma=gamma)
    key = jax.random.PRNGKey(seed)
    key, init_key = jax.random.split(key)
    params = m4.init_cont_ppo(init_key, 3, 1, orthogonal=True)
    opt_state = init_adam(params)

    obs, _ = env.reset(seed=seed)
    obs_rms.update(obs)
    rng_env = np.random.default_rng(seed)

    rollout_len = 1024
    num_updates = total_steps // rollout_len
    mb_size = rollout_len // 16

    for upd in range(1, num_updates + 1):
        np_p = to_numpy_tree(params)
        log_std_np = np_p["log_std"]
        std_np = np.exp(log_std_np)
        b_obs = np.zeros((rollout_len, 3), dtype=np.float32)
        b_act = np.zeros((rollout_len, 1), dtype=np.float32)
        b_logp = np.zeros((rollout_len,), dtype=np.float32)
        b_rew = np.zeros((rollout_len,), dtype=np.float32)
        b_done = np.zeros((rollout_len,), dtype=np.float32)
        b_val = np.zeros((rollout_len,), dtype=np.float32)
        for t in range(rollout_len):
            in_obs = obs_rms.normalize(obs)
            mean_np = mlp_forward_np(np_p["actor"], in_obs)
            act_np = (mean_np + std_np * rng_env.standard_normal(mean_np.shape)).astype(np.float32)
            logp = float(np.sum(-0.5 * (((act_np - mean_np) / std_np) ** 2 + 2.0 * log_std_np + np.log(2.0 * np.pi))))
            val = float(mlp_forward_np(np_p["critic"], in_obs)[0])
            next_obs, rew, term, trunc, _ = env.step(np.clip(act_np, -2.0, 2.0))
            done = term or trunc
            b_obs[t], b_act[t], b_logp[t] = in_obs, act_np, logp
            b_rew[t], b_done[t], b_val[t] = rew_scaler.scale(float(rew), done), float(done), val
            obs = env.reset(seed=seed * 10000 + upd * rollout_len + t)[0] if done else next_obs
            obs_rms.update(obs)
        next_val = jnp.asarray(float(mlp_forward_np(np_p["critic"], obs_rms.normalize(obs))[0]), dtype=jnp.float32)
        adv, ret = compute_gae(jnp.asarray(b_rew), jnp.asarray(b_val), jnp.asarray(b_done), next_val, gamma, 0.95)
        cur_lr = 1e-3 * (1.0 - (upd - 1) / num_updates)
        rng = np.random.default_rng(seed * 1000 + upd)
        for _ in range(10):
            inds = rng.permutation(rollout_len)
            for s in range(0, rollout_len, mb_size):
                mb = inds[s : s + mb_size]
                params, opt_state, *_ = m4.ppo_cont_step(
                    params, opt_state,
                    jnp.asarray(b_obs[mb]), jnp.asarray(b_act[mb]), jnp.asarray(b_logp[mb]),
                    adv[mb], ret[mb], cur_lr, 0.2, adv_norm=True, max_grad_norm=0.5,
                )
    env.close()
    return to_numpy_tree(params), obs_rms


def record_pendulum_gif(np_params, obs_rms: RunningMeanStd, out_path: Path) -> tuple[float, float]:
    env_rand = gym.make("Pendulum-v1")
    env_ppo = gym.make("Pendulum-v1")
    rng = np.random.default_rng(7)

    o_r, _ = env_rand.reset(seed=7)
    o_p, _ = env_ppo.reset(seed=7)
    score_r, score_p = 0.0, 0.0
    states_r, states_p = [], []

    for _ in range(200):
        th_r = float(env_rand.unwrapped.state[0])
        th_p = float(env_ppo.unwrapped.state[0])
        states_r.append((th_r, score_r))
        states_p.append((th_p, score_p))

        a_r = rng.uniform(-2.0, 2.0, size=(1,)).astype(np.float32)
        o_r, r_r, *_ = env_rand.step(a_r)
        score_r += float(r_r)

        in_obs = obs_rms.normalize(o_p)
        a_p = np.clip(mlp_forward_np(np_params["actor"], in_obs), -2.0, 2.0)
        o_p, r_p, *_ = env_ppo.step(a_p)
        score_p += float(r_p)

    env_rand.close()
    env_ppo.close()

    pil_frames = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.6), dpi=100, facecolor=BG)
    for idx in range(0, 200, 2):
        thr, sr = states_r[idx]
        thp, sp = states_p[idx]
        for ax, th, title, color, sc in [
            (ax1, thr, "Before Training · Random", RED, sr),
            (ax2, thp, "After JAX PPO · Trained", MINT, sp),
        ]:
            ax.clear()
            ax.set_facecolor(PANEL)
            ax.set_xlim(-1.45, 1.45)
            ax.set_ylim(-1.35, 1.45)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_name in ("top", "right", "left", "bottom"):
                ax.spines[sp_name].set_color(GRID)
            # Upright target marker at 12 o'clock
            ax.plot([0, 0], [0, 1.15], color=GRID, linestyle="--", linewidth=1.2)
            ax.add_patch(Circle((0, 1.05), 0.06, facecolor="none", edgecolor=MINT, linewidth=1.2, alpha=0.6))
            # Pendulum arm (theta=0 is upright)
            px = -np.sin(th)
            py = np.cos(th)
            ax.plot([0, px], [0, py], color=color, linewidth=6.5, solid_capstyle="round")
            ax.add_patch(Circle((0, 0), 0.09, facecolor=TEXT, zorder=5))
            ax.add_patch(Circle((px, py), 0.09, facecolor=GOLD, zorder=5))
            ax.set_title(title, color=color, fontsize=10.5, fontweight="bold", pad=6)
            ax.text(0.04, 0.90, f"Step {idx:3d}/200  Score: {sc:6.0f}", transform=ax.transAxes, color=TEXT, fontsize=9, family="monospace")
        fig.suptitle("Pendulum-v1 · Real Physics Rollout (Random vs Pure-JAX PPO)", color=TEXT, fontsize=11, fontweight="bold", y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=BG)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))
    plt.close(fig)

    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=45,
        loop=0,
        optimize=True,
    )
    return score_r, score_p


def main() -> None:
    t0 = time.time()
    FIGS.mkdir(parents=True, exist_ok=True)

    print("Training CartPole-v1 PPO (50k steps)...")
    cp_params = train_cartpole_ppo(seed=0, total_steps=50_000)
    r_cp, p_cp = record_cartpole_gif(cp_params, FIGS / "demo_cartpole.gif")
    print(f"CartPole GIF saved ({(FIGS / 'demo_cartpole.gif').stat().st_size / 1024:.0f} KB) | random={r_cp:.0f}, PPO={p_cp:.0f}")

    print("Training Pendulum-v1 PPO (240k steps)...")
    pd_params, pd_rms = train_pendulum_ppo(seed=0, total_steps=240_000)
    r_pd, p_pd = record_pendulum_gif(pd_params, pd_rms, FIGS / "demo_pendulum.gif")
    print(f"Pendulum GIF saved ({(FIGS / 'demo_pendulum.gif').stat().st_size / 1024:.0f} KB) | random={r_pd:.0f}, PPO={p_pd:.0f}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
