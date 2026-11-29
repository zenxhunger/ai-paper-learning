"""Minimal pure-JAX building blocks for RL from scratch.

Designed to make every JAX concept legible:
- Explicit PRNGKey splitting (no hidden global RNG state)
- PyTree parameter dicts & functional Adam + global grad-norm clipping
- Orthogonal initialization (scale=sqrt(2) hidden, 0.01 policy head, 1.0 value head)
- GAE via `jax.lax.scan(..., reverse=True)` under `@jax.jit`
- Running mean/std observation & reward scaling + explained variance diagnostics
"""
from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# 1. Pure-JAX initialization & MLP (PyTree of dicts, zero framework magic)
# ---------------------------------------------------------------------------

def orthogonal_init(key: jax.Array, shape: tuple[int, int], scale: float = 1.0) -> jax.Array:
    """Orthogonal matrix initialization (PPO 37 Details #2)."""
    rows, cols = shape
    flat_shape = (rows, cols)
    a = jax.random.normal(key, flat_shape)
    if rows < cols:
        a = a.T
    q, r = jnp.linalg.qr(a)
    d = jnp.diag(r)
    q = q * jnp.sign(d)
    if rows < cols:
        q = q.T
    return (scale * q).astype(jnp.float32)


def lecun_init(key: jax.Array, shape: tuple[int, int]) -> jax.Array:
    """Standard fan-in normal init (used in ablation vs orthogonal 0.01 init)."""
    fan_in = shape[0]
    return (jax.random.normal(key, shape) * jnp.sqrt(1.0 / fan_in)).astype(jnp.float32)


def init_mlp(
    key: jax.Array,
    dims: list[int],
    orthogonal: bool = True,
    hidden_scale: float = float(np.sqrt(2.0)),
    out_scale: float = 0.01,
) -> list[dict[str, jax.Array]]:
    layers = []
    keys = jax.random.split(key, len(dims) - 1)
    for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        is_last = i == len(dims) - 2
        if orthogonal:
            w = orthogonal_init(keys[i], (d_in, d_out), scale=out_scale if is_last else hidden_scale)
        else:
            w = lecun_init(keys[i], (d_in, d_out))
        b = jnp.zeros((d_out,), dtype=jnp.float32)
        layers.append({"w": w, "b": b})
    return layers


def mlp_forward(layers: list[dict[str, jax.Array]], x: jax.Array) -> jax.Array:
    h = x
    for layer in layers[:-1]:
        h = jnp.tanh(h @ layer["w"] + layer["b"])
    last = layers[-1]
    return h @ last["w"] + last["b"]


def to_numpy_tree(params: Any) -> Any:
    """Snapshot JAX PyTree to NumPy once per rollout to avoid per-step JAX dispatch overhead."""
    return jax.tree_util.tree_map(lambda a: np.asarray(a, dtype=np.float32), params)


def mlp_forward_np(layers: list[dict[str, np.ndarray]], x: np.ndarray) -> np.ndarray:
    """Fast single-step NumPy inference for Python env loops (50x faster than scalar JAX dispatch)."""
    h = x
    for layer in layers[:-1]:
        h = np.tanh(h @ layer["w"] + layer["b"])
    last = layers[-1]
    return h @ last["w"] + last["b"]


# ---------------------------------------------------------------------------
# 2. Functional Adam + Global Gradient Norm Clipping (pure JAX PyTrees)
# ---------------------------------------------------------------------------

def init_adam(params: Any) -> dict[str, Any]:
    return {
        "m": jax.tree_util.tree_map(jnp.zeros_like, params),
        "v": jax.tree_util.tree_map(jnp.zeros_like, params),
        "step": jnp.array(0, dtype=jnp.int32),
    }


def global_grad_norm(grads: Any) -> jax.Array:
    leaves = jax.tree_util.tree_leaves(grads)
    return jnp.sqrt(sum(jnp.sum(g * g) for g in leaves) + 1e-12)


def adam_update(
    params: Any,
    grads: Any,
    opt_state: dict[str, Any],
    lr: float | jax.Array,
    max_grad_norm: float = 0.5,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-5,
) -> tuple[Any, dict[str, Any], jax.Array]:
    """Single Adam step with optional global gradient norm clipping."""
    gnorm = global_grad_norm(grads)
    if max_grad_norm > 0.0:
        clip_coef = jnp.minimum(1.0, max_grad_norm / (gnorm + 1e-6))
        grads = jax.tree_util.tree_map(lambda g: g * clip_coef, grads)

    step = opt_state["step"] + 1
    m = jax.tree_util.tree_map(lambda m_, g: b1 * m_ + (1.0 - b1) * g, opt_state["m"], grads)
    v = jax.tree_util.tree_map(lambda v_, g: b2 * v_ + (1.0 - b2) * (g * g), opt_state["v"], grads)

    m_hat = jax.tree_util.tree_map(lambda m_: m_ / (1.0 - b1**step), m)
    v_hat = jax.tree_util.tree_map(lambda v_: v_ / (1.0 - b2**step), v)

    new_params = jax.tree_util.tree_map(
        lambda p, mh, vh: p - lr * mh / (jnp.sqrt(vh) + eps),
        params,
        m_hat,
        v_hat,
    )
    return new_params, {"m": m, "v": v, "step": step}, gnorm


# ---------------------------------------------------------------------------
# 3. GAE via `jax.lax.scan` (Schulman et al., 2015)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnums=())
def compute_gae(
    rewards: jax.Array,
    values: jax.Array,
    dones: jax.Array,
    next_value: jax.Array,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute Generalized Advantage Estimation in reverse time with `lax.scan`."""
    next_values = jnp.concatenate([values[1:], jnp.array([next_value], dtype=jnp.float32)])
    non_terminal = 1.0 - dones
    deltas = rewards + gamma * next_values * non_terminal - values

    def scan_body(gae_next, xs):
        delta_t, nt_t = xs
        gae_t = delta_t + gamma * gae_lambda * nt_t * gae_next
        return gae_t, gae_t

    _, advantages = jax.lax.scan(
        scan_body,
        jnp.array(0.0, dtype=jnp.float32),
        (deltas, non_terminal),
        reverse=True,
    )
    returns = advantages + values
    return advantages, returns


# ---------------------------------------------------------------------------
# 4. Running Normalization & Diagnostics (PPO 37 Details)
# ---------------------------------------------------------------------------

class RunningMeanStd:
    """Welford online mean/variance for observation or return normalization."""

    def __init__(self, shape: tuple[int, ...] = ()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == len(self.mean.shape):
            x = x[None, ...]
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = m2 / tot_count
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        norm = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(norm, -clip, clip).astype(np.float32)


class RewardScaler:
    """Scale rewards by running std of discounted returns (CleanRL / OpenAI Baselines)."""

    def __init__(self, gamma: float = 0.99, clip: float = 10.0):
        self.gamma = gamma
        self.clip = clip
        self.ret = 0.0
        self.rms = RunningMeanStd(shape=())

    def scale(self, reward: float, done: bool) -> float:
        self.ret = self.ret * self.gamma + reward
        self.rms.update(np.array([self.ret], dtype=np.float64))
        scaled = float(np.clip(reward / np.sqrt(self.rms.var + 1e-8), -self.clip, self.clip))
        if done:
            self.ret = 0.0
        return scaled


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """1.0 = perfect value prediction, 0.0 = constant mean, <0 = worse than mean."""
    var_y = float(np.var(y_true))
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / var_y)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
