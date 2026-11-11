"""Static matplotlib figures (PNG) for simulations, training curves and policy comparisons.

Conventions (applied to every figure):

* colour follows the policy: each policy name maps to a fixed slot of a CVD-validated categorical
  palette (validated adjacent-pair CVD dE >= 9.1, normal-vision dE >= 19.6 on the light surface);
  three light slots are below 3:1 contrast, so every figure also carries a legend and a per-policy
  marker shape, and every figure has a CSV "table view" written next to it by the calling script;
* one y-axis per panel (no dual axes); thin 2 px lines; solid hairline grids;
* plotted states come from the *full simulator state* (analysis only). Where the agent's noisy
  observations differ from the true state, they are overlaid as faint dots and labelled "observed".
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from oncorl.envs.ahn_chemo import DEATH_THRESHOLD_FRACTION  # noqa: E402
from oncorl.evaluation.metrics import bootstrap_mean_ci  # noqa: E402
from oncorl.evaluation.rollout import EpisodeRecord  # noqa: E402

# ---- design tokens (light theme) -------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SLOTS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")

#: Fixed policy -> palette slot assignment ("colour follows the entity" across all figures).
_FIXED_SLOTS = {
    "td3": 0,
    "td3_best": 0,
    "no_treatment": 1,
    "constant_0.25": 2,
    "constant_0.5": 3,
    "max_dose": 4,
    "random_uniform": 5,
    "tumor_feedback": 6,
    "td3_last": 7,
}


def policy_style(name: str) -> tuple[str, str]:
    """(colour, marker) for a policy; unknown names take a deterministic slot from their characters."""
    slot = _FIXED_SLOTS.get(name)
    if slot is None and name.startswith("td3"):  # e.g. "td3_best · seed 3"
        slot = _FIXED_SLOTS["td3_last"] if name.startswith("td3_last") else _FIXED_SLOTS["td3"]
    if slot is None:
        slot = sum(map(ord, name)) % len(SLOTS)
    return SLOTS[slot], MARKERS[slot]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "semibold",
            "axes.titlecolor": INK,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "mathtext.default": "regular",
        }
    )


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _legend_handles(names: Sequence[str], suffix: Mapping[str, str] | None = None) -> list[Line2D]:
    handles = []
    for n in names:
        color, marker = policy_style(n)
        label = n + (suffix.get(n, "") if suffix else "")
        handles.append(Line2D([0], [0], color=color, marker=marker, markersize=5, lw=1.6, label=label))
    return handles


def _draw_order(names: Sequence[str]) -> list[str]:
    """Baselines first, TD3 last, so the learned policy is never hidden under an identical baseline line."""
    return [n for n in names if not n.startswith("td3")] + [n for n in names if n.startswith("td3")]


def _line_kwargs(name: str, n_points: int, index: int, n_series: int) -> dict:
    """Colour plus sparse, staggered markers (secondary encoding that survives overlapping lines)."""
    color, marker = policy_style(name)
    spacing = max(n_points // 6, 1)
    offset = int(spacing * (index + 0.5) / max(n_series, 1)) % spacing
    return {
        "color": color,
        "marker": marker,
        "markevery": (offset, spacing),
        "ms": 5,
        "mec": SURFACE,
        "mew": 0.8,
        "zorder": 3 if name.startswith("td3") else 2,
    }


# ---- single patient ---------------------------------------------------------------------------
def plot_episode_panels(
    records: Mapping[str, EpisodeRecord], path: str | Path, title: str, show_observations: bool = True
) -> Path:
    """One patient (same seed) under several policies: states, doses, cumulative dose and reward."""
    _apply_style()
    fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharex=True)
    ax = dict(zip(["N", "T", "I", "B", "dose", "cumdose", "reward", "cumreward"], axes.ravel()))
    suffix = {}
    order = _draw_order(list(records))
    for idx, name in enumerate(order):
        rec = records[name]
        color, marker = policy_style(name)
        t = rec.times_days
        kw = _line_kwargs(name, len(t), idx, len(order))
        n, tum, imm, drug = (rec.states[:, k] for k in range(4))
        ax["N"].plot(t, n / n[0], **kw)
        ax["T"].plot(t, np.maximum(tum, 1e-12), **kw)
        ax["I"].plot(t, imm, **kw)
        ax["B"].plot(t, drug, **kw)
        dose = rec.actions[:, 0]
        ax["dose"].step(t[:-1], dose, where="post", **kw)
        ax["cumdose"].plot(t, np.concatenate([[0.0], np.cumsum(dose) * rec.step_days]), **kw)
        shown = rec.rewards.copy()
        if rec.terminated:
            shown[-1] = np.nan  # the -100 death penalty is marked separately below (off-scale)
        ax["reward"].plot(t[1:], shown, lw=1.0, **kw)
        ax["cumreward"].plot(t, np.concatenate([[0.0], np.cumsum(rec.rewards)]), **kw)
        if show_observations and not np.allclose(rec.observations, rec.states[:, 1:], rtol=1e-5, atol=1e-7):
            for key, col in (("T", 0), ("I", 1), ("B", 2)):
                vals = rec.observations[:, col] if key != "T" else np.maximum(rec.observations[:, 0], 1e-12)
                ax[key].plot(t, vals, ls="none", marker=".", ms=2, color=color, alpha=0.25, zorder=1)
        if rec.terminated:
            suffix[name] = f"  (died, day {t[-1]:.1f})"
            for key, y in (("N", n[-1] / n[0]), ("cumreward", np.sum(rec.rewards))):
                ax[key].plot([t[-1]], [y], marker=marker, ms=8, color=color, mec=SURFACE, mew=1.5, ls="none",
                             zorder=4)
    lo, hi = ax["reward"].get_ylim()
    for name, rec in records.items():
        if rec.terminated:
            color, marker = policy_style(name)
            ax["reward"].plot([rec.times_days[-1]], [lo], marker="v", ms=8, color=color, mec=SURFACE, mew=1.2,
                              ls="none", clip_on=False, zorder=4)
    if any(r.terminated for r in records.values()):
        ax["reward"].annotate("triangle on the axis: death step, r = −100 (off-scale)", (0.99, 0.02),
                              xycoords="axes fraction", ha="right", va="bottom", color=INK_2, fontsize=8)
    ax["reward"].set_ylim(lo, hi)
    ax["N"].axhline(DEATH_THRESHOLD_FRACTION, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax["N"].annotate(
        r"death threshold $0.7\,N_0$", (0.99, DEATH_THRESHOLD_FRACTION), xycoords=("axes fraction", "data"),
        ha="right", va="bottom", color=INK_2, fontsize=8,
    )
    ax["T"].set_yscale("log")
    labels = {
        "N": ("Normal cells $N/N_0$ (hidden from agent)", "$N/N_0$"),
        "T": ("Tumour cells T (log scale; values below $10^{-12}$ drawn at the floor)", "T"),
        "I": ("Immune cells I", "I"),
        "B": ("Drug concentration B", "B"),
        "dose": ("Dose rate u (action)", "u"),
        "cumdose": ("Cumulative administered dose Σu·Δt", "dose · day"),
        "reward": ("Reward per step", "r"),
        "cumreward": ("Cumulative reward (return so far)", "Σ r"),
    }
    for key, (ttl, ylab) in labels.items():
        ax[key].set_title(ttl, loc="left")
        ax[key].set_ylabel(ylab)
    for a in axes[-1]:
        a.set_xlabel("Day")
    handles = _legend_handles(list(records), suffix)
    if show_observations:
        handles.append(Line2D([0], [0], ls="none", marker=".", color=MUTED, label="observed by agent (if noisy)"))
    fig.legend(handles=handles, loc="upper center", ncol=min(4, len(handles)), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.04, color=INK, fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path)


# ---- populations of patients ------------------------------------------------------------------
def _stack_alive(records: Sequence[EpisodeRecord], fn) -> np.ndarray:
    """(n_episodes, max_len+1) array of fn(record) values, NaN after an episode ends."""
    max_len = max(r.length for r in records)
    out = np.full((len(records), max_len + 1), np.nan)
    for i, r in enumerate(records):
        v = fn(r)
        out[i, : len(v)] = v
    return out


def _band(ax, t, arr, kw: dict, log=False, min_alive=3):
    """Median line (with ``kw`` line style) and a 10%-opacity inter-quartile band over alive patients."""
    alive = np.sum(~np.isnan(arr), axis=0)
    ok = alive >= min_alive
    # Columns where every patient has already died are all-NaN; they are masked below, so silence
    # numpy's "All-NaN slice" RuntimeWarning for them.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(arr, axis=0)
        q25, q75 = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
    med, q25, q75 = (np.where(ok, x, np.nan) for x in (med, q25, q75))
    if log:
        med, q25, q75 = (np.maximum(x, 1e-12) for x in (med, q25, q75))
    ax.plot(t[: len(med)], med, **kw)
    ax.fill_between(t[: len(med)], q25, q75, color=kw["color"], alpha=0.10, lw=0, zorder=1)


def plot_population_panels(
    records_by_policy: Mapping[str, Sequence[EpisodeRecord]], path: str | Path, title: str
) -> Path:
    """Survival curve plus median and inter-quartile band (over patients still alive) of key signals."""
    _apply_style()
    fig, axes = plt.subplots(4, 2, figsize=(11, 11), sharex=True)
    ax = dict(zip(["surv", "N", "T", "I", "B", "dose", "cumdose", "cumreward"], axes.ravel()))
    order = _draw_order(list(records_by_policy))
    for idx, name in enumerate(order):
        recs = records_by_policy[name]
        dt = recs[0].step_days
        max_len = max(r.length for r in recs)
        t = np.arange(max_len + 1) * dt
        kw = _line_kwargs(name, len(t), idx, len(order))
        lengths = np.array([r.length for r in recs])
        died = np.array([r.terminated for r in recs])
        steps = np.arange(max_len + 1)
        alive_frac = [np.mean(~(died & (lengths <= s))) for s in steps]
        ax["surv"].step(t, alive_frac, where="post", **kw)
        _band(ax["N"], t, _stack_alive(recs, lambda r: r.states[:, 0] / r.states[0, 0]), kw)
        _band(ax["T"], t, _stack_alive(recs, lambda r: r.states[:, 1]), kw, log=True)
        _band(ax["I"], t, _stack_alive(recs, lambda r: r.states[:, 2]), kw)
        _band(ax["B"], t, _stack_alive(recs, lambda r: r.states[:, 3]), kw)
        _band(ax["dose"], t, _stack_alive(recs, lambda r: np.append(r.actions[:, 0], np.nan)), kw)
        _band(
            ax["cumdose"], t,
            _stack_alive(recs, lambda r: np.concatenate([[0.0], np.cumsum(r.actions[:, 0]) * r.step_days])), kw,
        )
        _band(ax["cumreward"], t, _stack_alive(recs, lambda r: np.concatenate([[0.0], np.cumsum(r.rewards)])), kw)
    ax["N"].axhline(DEATH_THRESHOLD_FRACTION, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax["T"].set_yscale("log")
    ax["surv"].set_ylim(-0.02, 1.02)
    n_pat = len(next(iter(records_by_policy.values())))
    labels = {
        "surv": (f"Fraction alive (not terminated), n = {n_pat} patients", "fraction"),
        "N": ("Normal cells $N/N_0$ — median, IQR (alive patients)", "$N/N_0$"),
        "T": ("Tumour cells T — median, IQR (alive patients)", "T"),
        "I": ("Immune cells I — median, IQR (alive patients)", "I"),
        "B": ("Drug concentration B — median, IQR (alive patients)", "B"),
        "dose": ("Dose rate u — median, IQR (alive patients)", "u"),
        "cumdose": ("Cumulative dose Σu·Δt — median, IQR (alive)", "dose · day"),
        "cumreward": ("Cumulative reward — median, IQR (alive)", "Σ r"),
    }
    for key, (ttl, ylab) in labels.items():
        ax[key].set_title(ttl, loc="left")
        ax[key].set_ylabel(ylab)
    for a in axes[-1]:
        a.set_xlabel("Day")
    handles = _legend_handles(list(records_by_policy))
    fig.legend(handles=handles, loc="upper center", ncol=min(4, len(handles)), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=1.04, color=INK, fontsize=11, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, path)


# ---- distributions of per-episode metrics -----------------------------------------------------
def plot_metric_strips(
    df: pd.DataFrame,
    metrics: Sequence[tuple[str, str]],
    path: str | Path,
    title: str,
    order: Sequence[str] | None = None,
    policy_col: str = "policy",
    n_boot: int = 2000,
    note: str = "dots: episodes · bar: mean · line: bootstrap 95% CI of the mean",
) -> Path:
    """Per-policy distributions: one dot per row of ``df`` (jittered) plus the mean with a bootstrap 95% CI."""
    _apply_style()
    order = list(order) if order is not None else list(dict.fromkeys(df[policy_col]))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.6 * len(metrics), 0.45 * len(order) + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for a, (col, label) in zip(axes, metrics):
        for yi, name in enumerate(order):
            color, marker = policy_style(name)
            v = df.loc[df[policy_col] == name, col].to_numpy(dtype=float)
            v = v[~np.isnan(v)]
            if v.size == 0:
                continue
            jitter = rng.uniform(-0.18, 0.18, size=v.size)
            few = v.size <= 10  # e.g. one dot per training seed: draw them larger and opaque
            a.plot(v, yi + jitter, ls="none", marker=marker, ms=6 if few else 3.5, color=color,
                   alpha=0.9 if few else 0.35, mew=0)
            lo, hi = bootstrap_mean_ci(v, n_boot=n_boot)
            if np.isfinite(lo):
                a.plot([lo, hi], [yi, yi], color=INK, lw=1.4)
            a.plot([v.mean()], [yi], marker="|", ms=14, mew=2.2, color=INK, ls="none")
        a.set_title(label, loc="left")
        a.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels(order)
    axes[0].invert_yaxis()
    fig.suptitle(f"{title}\n({note})",
                 color=INK, fontsize=10.5, fontweight="semibold", y=1.02)
    fig.tight_layout()
    return _save(fig, path)


# ---- training ---------------------------------------------------------------------------------
def plot_learning_curves(
    eval_logs: Mapping[int, pd.DataFrame],
    train_logs: Mapping[int, pd.DataFrame],
    path: str | Path,
    title: str,
    references: Mapping[str, float] | None = None,
    smooth_episodes: int = 5,
) -> Path:
    """Validation return (deterministic policy) and training-episode return vs environment steps."""
    _apply_style()
    color, _ = policy_style("td3")
    fig, (ax_v, ax_t) = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    # validation curves
    steps = None
    curves = []
    for _seed, df in sorted(eval_logs.items()):
        ax_v.plot(df["step"], df["val_return_mean"], color=color, lw=0.9, alpha=0.35)
        curves.append(df["val_return_mean"].to_numpy())
        steps = df["step"].to_numpy()
    if curves and all(len(c) == len(curves[0]) for c in curves):
        arr = np.vstack(curves)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0, ddof=1) if len(curves) > 1 else np.zeros(arr.shape[1])
        ax_v.plot(steps, mean, color=color, lw=2.0)
        ax_v.fill_between(steps, mean - std, mean + std, color=color, alpha=0.10, lw=0)
    if references:
        for name, value in references.items():
            rc, _ = policy_style(name)
            ax_v.axhline(value, color=rc, lw=1.1, ls=(0, (4, 3)))
    ax_v.set_title(f"Validation return (deterministic actor), {len(eval_logs)} seeds", loc="left")
    ax_v.set_xlabel("Environment steps")
    ax_v.set_ylabel("Undiscounted return")
    # training curves
    for _seed, df in sorted(train_logs.items()):
        if df.empty:
            continue
        smoothed = df["return"].rolling(smooth_episodes, min_periods=1).mean()
        ax_t.plot(df["end_step"], smoothed, color=color, lw=1.0, alpha=0.6)
    ax_t.set_title(f"Training-episode return (with exploration; rolling mean of {smooth_episodes})", loc="left")
    ax_t.set_xlabel("Environment steps")
    handles = [
        Line2D([0], [0], color=color, lw=2.0, label="TD3 mean over seeds (band: ±1 std)"),
        Line2D([0], [0], color=color, lw=0.9, alpha=0.35, label="TD3 individual seeds"),
    ]
    for name in references or {}:
        rc, _ = policy_style(name)
        handles.append(Line2D([0], [0], color=rc, lw=1.1, ls=(0, (4, 3)), label=f"{name} (same validation patients)"))
    fig.legend(handles=handles, loc="upper center", ncol=min(4, len(handles)), bbox_to_anchor=(0.5, 1.08))
    fig.suptitle(title, y=1.15, color=INK, fontsize=11, fontweight="semibold")
    fig.tight_layout()
    return _save(fig, path)


def plot_dose_schedules(
    records_by_policy: Mapping[str, Sequence[EpisodeRecord]], path: str | Path, title: str, max_patients: int = 20
) -> Path:
    """Small multiples: dose schedule u(t) of each policy for up to ``max_patients`` test patients."""
    _apply_style()
    names = list(records_by_policy)
    ncol = min(3, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.6 * nrow), sharex=True, sharey=True, squeeze=False)
    for a, name in zip(axes.ravel(), names):
        color, _ = policy_style(name)
        recs = list(records_by_policy[name])[:max_patients]
        for r in recs:
            a.step(r.times_days[:-1], r.actions[:, 0], where="post", color=color, lw=0.8, alpha=0.35)
        died = sum(r.terminated for r in recs)
        a.set_title(f"{name}  ({len(recs)} patients, {died} died)", loc="left", fontsize=9)
        a.set_ylim(-0.03, 1.03)
    for a in axes.ravel()[len(names):]:
        a.set_visible(False)
    for a in axes[-1]:
        a.set_xlabel("Day")
    for a in axes[:, 0]:
        a.set_ylabel("dose rate u")
    fig.suptitle(title, color=INK, fontsize=11, fontweight="semibold", y=1.01)
    fig.tight_layout()
    return _save(fig, path)
