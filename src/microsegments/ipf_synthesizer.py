"""Vectorized N-dimensional log-domain IPF (multi-way raking) with Empirical-Bayes shrinkage.

Reconstructs finely subdivided micro-segment joint weight tensors from arbitrary 1D/2D/3D
public aggregate marginals (e.g., Census ACS, FRED JOLTS/Indeed, BLS, empirical signaling
surveys), protects ultra-thin cells via Dirichlet prior shrinkage, and samples deterministic
stratified micro-agent populations carrying explicit within-segment YMMV taste shocks.

Disclaimer — YMMV (Your Mileage May Vary): Micro-segment and population matching equilibria model statistical distributions calibrated to public aggregate datasets, not individual outcomes. Real-world hiring and partner search depend heavily on unobserved individual attributes, offline networks, timing, and idiosyncratic human chemistry — YMMV. Independent computational economics and market-design research; zero private user data.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class MarginalConstraint:
    """One aggregate marginal table constraining a subset of tensor axes."""

    axes: tuple[int, ...]
    target: np.ndarray
    name: str = ""

    def __post_init__(self) -> None:
        if len(self.axes) == 0:
            raise ValueError("MarginalConstraint.axes cannot be empty")
        if len(set(self.axes)) != len(self.axes):
            raise ValueError(f"Duplicate axes in MarginalConstraint: {self.axes}")
        arr = np.asarray(self.target, dtype=np.float64)
        if arr.ndim != len(self.axes):
            raise ValueError(
                f"Marginal '{self.name}': target ndim {arr.ndim} != len(axes) {len(self.axes)}"
            )
        if np.any(~np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"Marginal '{self.name}': target must be finite and non-negative")


@dataclass(frozen=True)
class IPFResult:
    """Output of N-dimensional log-domain Iterative Proportional Fitting."""

    weights: np.ndarray
    iterations: int
    converged: bool
    max_marginal_l1_error: float
    marginal_l1_errors: dict[str, float]
    total_mass: float


def fit_ipf(
    shape: tuple[int, ...],
    constraints: Sequence[MarginalConstraint],
    *,
    prior: np.ndarray | None = None,
    prior_strength: float = 1e-3,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> IPFResult:
    """Fit a joint non-negative weight tensor via log-domain IPF + Empirical-Bayes smoothing.

    Parameters
    ----------
    shape:
        Full N-dimensional micro-segment tensor shape.
    constraints:
        Sequence of 1D/2D/3D aggregate marginal constraints. All targets are normalized
        to the mean total mass so minor rounding differences across agencies never break raking.
    prior:
        Optional prior joint tensor matching `shape`. Defaults to uniform.
    prior_strength:
        Empirical-Bayes Dirichlet pseudo-count mass (fraction of average cell weight)
        added before raking so ultra-thin micro-segments do not collapse to hard zeros
        unless a marginal explicitly pins an entire slice to zero.
    max_iter:
        Maximum IPF sweeps across all constraints.
    tol:
        Convergence tolerance on maximum normalized L1 marginal error.
    """
    if len(shape) == 0 or any(d <= 0 for d in shape):
        raise ValueError(f"Invalid tensor shape: {shape}")
    if len(constraints) == 0:
        raise ValueError("At least one MarginalConstraint is required")

    ndim = len(shape)
    totals = []
    norm_constraints: list[tuple[tuple[int, ...], np.ndarray, str, tuple[int, ...], tuple[int, ...]]] = []

    for idx, c in enumerate(constraints):
        for ax, dim in zip(c.axes, c.target.shape):
            if ax < 0 or ax >= ndim:
                raise ValueError(f"Axis {ax} out of bounds for ndim={ndim}")
            if dim != shape[ax]:
                raise ValueError(
                    f"Marginal '{c.name or idx}' axis {ax} size {dim} != shape[{ax}]={shape[ax]}"
                )
        t = np.asarray(c.target, dtype=np.float64)
        tot = float(t.sum())
        if tot <= 0.0:
            raise ValueError(f"Marginal '{c.name or idx}' has zero total mass")
        totals.append(tot)

    total_mass = float(np.mean(totals))
    all_axes = set(range(ndim))

    for idx, c in enumerate(constraints):
        t = np.asarray(c.target, dtype=np.float64)
        t_scaled = t * (total_mass / float(t.sum()))
        sum_axes = tuple(sorted(all_axes - set(c.axes)))
        # Build broadcast shape aligning target axes with full tensor axes
        bcast = [1] * ndim
        for ax, dim in zip(c.axes, t_scaled.shape):
            bcast[ax] = dim
        label = c.name or f"m{idx}_axes{c.axes}"
        norm_constraints.append((c.axes, t_scaled, label, sum_axes, tuple(bcast)))

    if prior is None:
        base = np.ones(shape, dtype=np.float64)
    else:
        base = np.asarray(prior, dtype=np.float64).copy()
        if base.shape != shape:
            raise ValueError(f"Prior shape {base.shape} != target shape {shape}")
        if np.any(~np.isfinite(base)) or np.any(base < 0.0):
            raise ValueError("Prior must be finite and non-negative")

    # Empirical-Bayes Dirichlet shrinkage against zero-cell collapse
    mean_cell = total_mass / float(np.prod(shape))
    if prior_strength > 0.0:
        base_sum = float(base.sum())
        if base_sum <= 0.0:
            base = np.full(shape, mean_cell, dtype=np.float64)
        else:
            base = base * (total_mass / base_sum) + (prior_strength * mean_cell)
    else:
        base_sum = float(base.sum())
        if base_sum <= 0.0:
            raise ValueError("Prior has zero mass and prior_strength == 0")
        base = base * (total_mass / base_sum)

    # Pre-identify structural zeros forced by explicit zero entries in constraints
    active_mask = base > 0.0
    for axes, t_scaled, _label, _sum_axes, bcast in norm_constraints:
        # Target order may differ from sorted axes; transpose target if needed
        order = np.argsort(axes)
        t_aligned = np.transpose(t_scaled, order).reshape(bcast)
        active_mask &= t_aligned > 0.0

    # Work in log domain on active cells to avoid overflow/underflow in deep tensors
    log_w = np.full(shape, -np.inf, dtype=np.float64)
    log_w[active_mask] = np.log(np.maximum(base[active_mask], 1e-300))

    eps_floor = 1e-300
    aligned_targets: list[tuple[tuple[int, ...], np.ndarray, str, tuple[int, ...], tuple[int, ...]]] = []
    for axes, t_scaled, label, sum_axes, bcast in norm_constraints:
        order = np.argsort(axes)
        t_aligned = np.transpose(t_scaled, order)
        aligned_targets.append((tuple(sorted(axes)), t_aligned, label, sum_axes, bcast))

    def _compute_errors(w: np.ndarray) -> tuple[dict[str, float], float]:
        errs: dict[str, float] = {}
        max_err = 0.0
        for _s_axes, t_aligned, label, sum_axes, _bcast in aligned_targets:
            cur = w.sum(axis=sum_axes) if sum_axes else w
            err = float(np.abs(cur - t_aligned).sum() / total_mass)
            errs[label] = err
            if err > max_err:
                max_err = err
        return errs, max_err

    # Track stabilized weights
    w = np.zeros(shape, dtype=np.float64)
    w[active_mask] = np.exp(log_w[active_mask])

    converged = False
    iters = 0
    errors, max_err = _compute_errors(w)

    for it in range(1, max_iter + 1):
        iters = it
        for _s_axes, t_aligned, _label, sum_axes, bcast in aligned_targets:
            cur = w.sum(axis=sum_axes) if sum_axes else w
            ratio = np.zeros_like(t_aligned, dtype=np.float64)
            nz = (t_aligned > 0.0) & (cur > eps_floor)
            ratio[nz] = t_aligned[nz] / cur[nz]
            log_ratio = np.full_like(t_aligned, -np.inf, dtype=np.float64)
            log_ratio[nz] = np.log(ratio[nz])
            log_w_update = np.broadcast_to(log_ratio.reshape(bcast), shape)
            # Only update active cells where both current mass and target are positive
            upd_mask = active_mask & np.isfinite(log_w_update)
            log_w[upd_mask] = log_w[upd_mask] + log_w_update[upd_mask]
            # Cells with zero target in this marginal become exact zero
            zero_mask = active_mask & ~np.isfinite(log_w_update)
            if np.any(zero_mask):
                log_w[zero_mask] = -np.inf
                active_mask[zero_mask] = False
            w.fill(0.0)
            if np.any(active_mask):
                max_lw = float(log_w[active_mask].max())
                # Rescale in log space before exp only if extreme to prevent overflow
                if max_lw > 600.0 or max_lw < -600.0:
                    w_raw = np.exp(log_w[active_mask] - max_lw)
                    scale = total_mass / float(w_raw.sum())
                    w[active_mask] = w_raw * scale
                    log_w[active_mask] = np.log(np.maximum(w[active_mask], eps_floor))
                else:
                    w[active_mask] = np.exp(log_w[active_mask])

        errors, max_err = _compute_errors(w)
        if max_err <= tol:
            converged = True
            break

    # Final exact mass normalization
    final_sum = float(w.sum())
    if final_sum > 0.0:
        w = w * (total_mass / final_sum)
    errors, max_err = _compute_errors(w)

    return IPFResult(
        weights=w,
        iterations=iters,
        converged=converged,
        max_marginal_l1_error=max_err,
        marginal_l1_errors=errors,
        total_mass=total_mass,
    )


def summarize_ymmv_quantiles(values: np.ndarray) -> dict[str, float]:
    """Compute P10/P25/P50/P75/P90 and IQR dispersion stats characterizing YMMV spread."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"p10": 0.0, "p25": 0.0, "p50": 0.0, "p75": 0.0, "p90": 0.0, "iqr": 0.0, "mean": 0.0, "n": 0.0}
    p10, p25, p50, p75, p90 = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "iqr": float(p75 - p25),
        "mean": float(arr.mean()),
        "n": float(arr.size),
    }


def synthesize_micro_population(
    weights: np.ndarray,
    n_agents: int,
    *,
    seed: int = 20261225,
    beta_a: float = 2.0,
    beta_b: float = 2.0,
    sigma_ymmv: float = 0.35,
    sponsorship_axis_values: np.ndarray | None = None,
    wtp_log_mu: float = 2.5,
    wtp_log_sigma: float = 0.8,
) -> dict[str, np.ndarray]:
    """Deterministically sample a stratified micro-agent population from IPF cell weights.

    Returns dictionary of 1D NumPy arrays of length `n_agents`:
      - `agent_id` (int64)
      - `segment_id` (int64, flat index into `weights`)
      - `vertical_score` (float64 in (0, 1))
      - `ymmv_shock` (float64 ~ N(0, sigma_ymmv))
      - `ymmv_idiosyncratic_seed` (uint64, reproducible per-agent seed)
      - `sponsorship_flag` (uint8)
      - `willingness_to_pay` (float64 >= 0)
    """
    if n_agents <= 0:
        raise ValueError("n_agents must be positive")
    flat_w = np.asarray(weights, dtype=np.float64).ravel()
    total = float(flat_w.sum())
    if total <= 0.0 or not np.all(np.isfinite(flat_w)) or np.any(flat_w < 0.0):
        raise ValueError("weights must be finite, non-negative, and sum to > 0")

    rng = np.random.default_rng(seed)
    probs = flat_w / total

    # Systematic / largest-remainder stratified allocation plus multinomial residual
    exact_counts = probs * n_agents
    base_counts = np.floor(exact_counts).astype(np.int64)
    remainder = int(n_agents - base_counts.sum())
    if remainder > 0:
        frac = exact_counts - base_counts
        frac_sum = float(frac.sum())
        if frac_sum > 0.0:
            extra_idx = rng.choice(flat_w.size, size=remainder, replace=False, p=frac / frac_sum)
            base_counts[extra_idx] += 1
        else:
            extra_idx = rng.choice(flat_w.size, size=remainder, replace=True, p=probs)
            np.add.at(base_counts, extra_idx, 1)

    seg_ids = np.repeat(np.arange(flat_w.size, dtype=np.int64), base_counts)
    # Shuffle deterministically so downstream slices remain unbiased
    perm = rng.permutation(n_agents)
    seg_ids = seg_ids[perm]

    vertical_score = rng.beta(beta_a, beta_b, size=n_agents)
    ymmv_shock = rng.normal(0.0, sigma_ymmv, size=n_agents)
    ymmv_seeds = rng.integers(0, np.iinfo(np.uint64).max, size=n_agents, dtype=np.uint64)
    wtp = rng.lognormal(mean=wtp_log_mu, sigma=wtp_log_sigma, size=n_agents)

    if sponsorship_axis_values is not None:
        s_arr = np.asarray(sponsorship_axis_values, dtype=np.uint8).ravel()
        if s_arr.size != flat_w.size:
            raise ValueError("sponsorship_axis_values size must match weights.size")
        sponsorship_flag = s_arr[seg_ids]
    else:
        sponsorship_flag = np.zeros(n_agents, dtype=np.uint8)

    return {
        "agent_id": np.arange(n_agents, dtype=np.int64),
        "segment_id": seg_ids,
        "vertical_score": vertical_score,
        "ymmv_shock": ymmv_shock,
        "ymmv_idiosyncratic_seed": ymmv_seeds,
        "sponsorship_flag": sponsorship_flag,
        "willingness_to_pay": wtp,
    }
