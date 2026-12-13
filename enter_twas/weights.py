"""Stage 1: Outlier-Resistant Huber-Voronoi Cis-eQTL Weights & L1000 Reversal (v2.0.0).

Upgrades for v2.0.0 (sections 6-8):
  - WeightFitResult carries explicit `method` (WeightMethod), `strength_metric`
    (StrengthMetric), Kish effective sample size `n_eff_voronoi` for spatial
    Voronoi weights, and out-of-sample predictive R^2 `cv_pred_r2 = 1 - SSE/SST`
    alongside `cv_pearson_r2` and `cv_spearman_signed_r2`.
  - Preserves all v1.1.0-v1.8.0 invariants: unpenalized intercept, IRLS MAD scale,
    grouped K-fold CV, O(p^3) precision-matrix DENTIST filter, reachable [0.5, 1.5]
    S2O penalty factors, and dual L1000 sign conventions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.spatial import Voronoi, cKDTree
from scipy.stats import pearsonr, spearmanr

from .types import (
    DocumentaryRubric,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    StrengthMetric,
    WeightMethod,
    is_missing,
)


def robust_mad_scale(x: np.ndarray) -> MaybeFloat:
    """Consistent MAD scale estimator (1.4826 * median|x - med|); returns MissingSentinel if empty."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return MissingSentinel(MissingReason.INVALID_INPUT, "empty array for MAD scale")
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        sd = float(np.std(arr))
        if sd <= 1e-12:
            return MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero dispersion in MAD scale")
        return sd
    return scale


def _clip_polygon_to_box(poly: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping to axis-aligned bounding box."""
    def _clip_edge(pts: np.ndarray, inside_fn, intersect_fn) -> np.ndarray:
        if len(pts) == 0:
            return pts
        out = []
        n = len(pts)
        for i in range(n):
            a, b = pts[i], pts[(i + 1) % n]
            a_in, b_in = inside_fn(a), inside_fn(b)
            if a_in and b_in:
                out.append(b)
            elif a_in and not b_in:
                out.append(intersect_fn(a, b))
            elif not a_in and b_in:
                out.append(intersect_fn(a, b))
                out.append(b)
        return np.asarray(out, dtype=float) if out else np.empty((0, 2), dtype=float)

    pts = np.asarray(poly, dtype=float)
    pts = _clip_edge(pts, lambda p: p[0] >= xmin, lambda a, b: np.array([xmin, a[1] + (b[1] - a[1]) * (xmin - a[0]) / (b[0] - a[0])]))
    pts = _clip_edge(pts, lambda p: p[0] <= xmax, lambda a, b: np.array([xmax, a[1] + (b[1] - a[1]) * (xmax - a[0]) / (b[0] - a[0])]))
    pts = _clip_edge(pts, lambda p: p[1] >= ymin, lambda a, b: np.array([a[0] + (b[0] - a[0]) * (ymin - a[1]) / (b[1] - a[1]), ymin]))
    pts = _clip_edge(pts, lambda p: p[1] <= ymax, lambda a, b: np.array([a[0] + (b[0] - a[0]) * (ymax - a[1]) / (b[1] - a[1]), ymax]))
    return pts


def _poly_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def clipped_voronoi_weights(
    coords: np.ndarray,
    sections: Optional[Sequence[Any]] = None,
    cap_quantile: float = 0.90,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """O(n log n) cKDTree + bounding-box-clipped inverse-density Voronoi weights (S10)."""
    arr = np.asarray(coords, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, d = arr.shape
    if n == 0:
        raise ValueError("coords must be non-empty.")
    if n <= 3:
        return np.ones(n, dtype=float), {"method": "uniform_small_n", "percolation_flag": False, "n": n, "n_eff_voronoi": float(n)}

    if sections is not None:
        sec_arr = np.asarray(list(sections))
        weights = np.ones(n, dtype=float)
        perc_flags = []
        for sec in np.unique(sec_arr):
            mask = sec_arr == sec
            w_sub, info_sub = clipped_voronoi_weights(arr[mask], sections=None, cap_quantile=cap_quantile)
            weights[mask] = w_sub
            perc_flags.append(bool(info_sub.get("percolation_flag", False)))
        weights = weights / max(float(np.mean(weights)), 1e-12)
        n_eff = float((np.sum(weights) ** 2) / max(float(np.sum(weights ** 2)), 1e-12))
        return weights, {
            "method": "per_section_clipped_voronoi",
            "percolation_flag": any(perc_flags),
            "n": n,
            "n_eff_voronoi": n_eff,
        }

    tree = cKDTree(arr)
    dists, _ = tree.query(arr, k=min(2, n))
    nn_dists = dists[:, 1] if dists.ndim == 2 and dists.shape[1] > 1 else np.ones(n, dtype=float)
    med_nn = float(np.median(nn_dists[nn_dists > 0])) if np.any(nn_dists > 0) else 1.0
    max_nn = float(np.max(nn_dists))
    percolation_flag = bool(max_nn > 5.0 * max(med_nn, 1e-9))

    if d == 1:
        order = np.argsort(arr[:, 0])
        xs = arr[order, 0]
        widths = np.zeros(n, dtype=float)
        if n > 1:
            mids = 0.5 * (xs[:-1] + xs[1:])
            widths[1:-1] = mids[1:] - mids[:-1]
            widths[0] = max(mids[0] - xs[0], 0.0) * 2.0
            widths[-1] = max(xs[-1] - mids[-1], 0.0) * 2.0
        cap = float(np.quantile(widths[widths > 0], cap_quantile)) if np.any(widths > 0) else 1.0
        widths = np.clip(widths, 1e-6 * max(cap, 1.0), max(cap, 1e-6))
        inv_w = np.empty(n, dtype=float)
        inv_w[order] = widths / float(np.mean(widths))
        n_eff = float((np.sum(inv_w) ** 2) / max(float(np.sum(inv_w ** 2)), 1e-12))
        return inv_w, {"method": "1d_clipped_voronoi", "percolation_flag": percolation_flag, "n": n, "n_eff_voronoi": n_eff}

    if d == 2:
        rng = np.random.default_rng(2026)
        pts = arr.copy()
        if np.any(nn_dists < 1e-12):
            pts = pts + rng.normal(0.0, 1e-7 * max(med_nn, 1.0), size=pts.shape)
        xmin, ymin = np.min(pts, axis=0) - 0.5 * med_nn
        xmax, ymax = np.max(pts, axis=0) + 0.5 * med_nn
        span_x = max(xmax - xmin, 1.0)
        span_y = max(ymax - ymin, 1.0)
        ghosts = np.array([
            [xmin - 3 * span_x, ymin - 3 * span_y],
            [xmax + 3 * span_x, ymin - 3 * span_y],
            [xmin - 3 * span_x, ymax + 3 * span_y],
            [xmax + 3 * span_x, ymax + 3 * span_y],
        ])
        vor = Voronoi(np.vstack([pts, ghosts]))
        areas = np.zeros(n, dtype=float)
        for i in range(n):
            reg = vor.regions[vor.point_region[i]]
            if not reg or -1 in reg:
                areas[i] = np.nan
            else:
                clipped = _clip_polygon_to_box(vor.vertices[reg], xmin, xmax, ymin, ymax)
                areas[i] = _poly_area(clipped)
        finite_areas = areas[np.isfinite(areas) & (areas > 0)]
        med_area = float(np.median(finite_areas)) if finite_areas.size > 0 else 1.0
        cap = float(np.quantile(finite_areas, cap_quantile)) if finite_areas.size > 0 else med_area
        areas = np.where(np.isfinite(areas) & (areas > 0), areas, med_area)
        areas = np.clip(areas, 1e-6 * max(cap, 1.0), max(cap, 1e-6))
        w = areas / float(np.mean(areas))
        n_eff = float((np.sum(w) ** 2) / max(float(np.sum(w ** 2)), 1e-12))
        return w, {"method": "2d_clipped_voronoi", "percolation_flag": percolation_flag, "n": n, "n_eff_voronoi": n_eff}

    k_use = min(6, n)
    d_k, _ = tree.query(arr, k=k_use)
    radii = np.mean(d_k[:, 1:], axis=1)
    cap = float(np.quantile(radii, cap_quantile))
    radii = np.clip(radii, 1e-6 * max(cap, 1.0), max(cap, 1e-6))
    w = radii / float(np.mean(radii))
    n_eff = float((np.sum(w) ** 2) / max(float(np.sum(w ** 2)), 1e-12))
    return w, {"method": f"{d}d_ckdtree_density", "percolation_flag": percolation_flag, "n": n, "n_eff_voronoi": n_eff}


voronoi_spatial_weights = clipped_voronoi_weights


def _s2o_penalty_factors(
    s2o_priors: Optional[Sequence[Any]],
    p: int,
    missing_prior_factor: float = 1.0,
) -> Tuple[np.ndarray, int]:
    """PolyFun-style per-SNP penalty multipliers in [0.5, 1.5] around median |prior|."""
    if s2o_priors is None:
        return np.ones(p, dtype=float), 0
    if len(s2o_priors) != p:
        raise ValueError(f"s2o_priors length {len(s2o_priors)} != p={p}")
    vals = np.full(p, np.nan, dtype=float)
    n_missing = 0
    for i, v in enumerate(s2o_priors):
        if is_missing(v):
            n_missing += 1
        else:
            vals[i] = abs(float(v))
    valid = vals[np.isfinite(vals)]
    if valid.size == 0:
        return np.full(p, float(missing_prior_factor), dtype=float), n_missing
    med = float(np.median(valid))
    scale = max(med, float(np.mean(valid)), 1e-6)
    factors = np.full(p, float(missing_prior_factor), dtype=float)
    for i in range(p):
        if np.isfinite(vals[i]):
            ratio = vals[i] / scale
            fac = 1.5 - 1.0 * (ratio / (1.0 + ratio))
            factors[i] = float(np.clip(fac, 0.5, 1.5))
    return factors, n_missing


def _soft_threshold(v: np.ndarray, thresh: np.ndarray) -> np.ndarray:
    return np.sign(v) * np.maximum(np.abs(v) - thresh, 0.0)


@dataclass
class WeightFitResult:
    weights: Union[np.ndarray, MissingSentinel]
    intercept: MaybeFloat
    huber_delta: MaybeFloat
    n_iter: int
    kkt_residual: MaybeFloat
    outlier_fraction: MaybeFloat
    cv_pearson_r2: MaybeFloat
    cv_spearman_signed_r2: MaybeFloat
    cv_p: MaybeFloat
    f_stat: MaybeFloat
    passes_predictivity_gate: Union[bool, MissingSentinel]
    lasso_rate_bound: MaybeFloat
    percolation_flag: bool = False
    n_missing_priors: int = 0
    dentist_dropped_indices: List[int] = field(default_factory=list)
    method: WeightMethod = WeightMethod.HUBER_VORONOI_INDIVIDUAL
    strength_metric: StrengthMetric = StrengthMetric.CV_SIGNED_SPEARMAN_R2
    n_eff_voronoi: MaybeFloat = field(
        default_factory=lambda: MissingSentinel(MissingReason.NOT_EVALUATED, "sample weight diagnostics not evaluated")
    )
    cv_pred_r2: MaybeFloat = field(
        default_factory=lambda: MissingSentinel(MissingReason.NOT_EVALUATED, "CV predictive R^2 not evaluated")
    )
    rubric: DocumentaryRubric = field(
        default_factory=lambda: DocumentaryRubric(
            claim_scope="Cis-regulatory weight estimation (Stage 1)",
            assumptions="Donor-level independent samples (individual mode) or matched LD (summary mode)",
            failure_mode="Heavy-tailed outliers or unharmonized alleles",
            evidence_tier="STAGE_1_WEIGHTS",
        )
    )


@dataclass
class CutoffCertificate:
    status: str
    min_grex_corr: MaybeFloat
    stable: Union[bool, MissingSentinel]
    n_sweeps_fitted: int


class HuberVoronoiWeightFitter:
    """Proximal Huber + elastic-net FISTA cis-weight fitter (individual & summary modes)."""

    def __init__(
        self,
        lambda1: float = 0.02,
        lambda2: float = 0.05,
        huber_k: float = 1.345,
        max_iter: int = 400,
        tol: float = 1e-6,
        cv_folds: int = 5,
        cv_r2_min: float = 0.01,
        cv_p_max: float = 0.05,
    ) -> None:
        self.lambda1 = float(lambda1)
        self.lambda2 = float(lambda2)
        self.huber_k = float(huber_k)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.cv_folds = int(cv_folds)
        self.cv_r2_min = float(cv_r2_min)
        self.cv_p_max = float(cv_p_max)

    def _fit_huber_fista_core(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weights: np.ndarray,
        pen_factors: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, int, float, float]:
        """Proximal Huber + elastic-net FISTA with unpenalized intercept and IRLS residual scale."""
        n, p = X.shape
        sw = sample_weights / max(float(np.sum(sample_weights)), 1e-12)

        x_mean = np.sum(sw[:, None] * X, axis=0)
        Xc = X - x_mean[None, :]
        x_sd = np.sqrt(np.maximum(np.sum(sw[:, None] * (Xc ** 2), axis=0), 1e-12))
        Xs = Xc / x_sd[None, :]

        b0 = float(np.median(y))
        w = np.zeros(p, dtype=float)
        z = w.copy()
        b_z = b0
        t_k = 1.0

        r0 = y - b0
        s0 = robust_mad_scale(r0)
        scale = float(s0) if not is_missing(s0) else float(max(np.std(r0), 1e-3))
        delta = max(self.huber_k * scale, 1e-3)

        smax = float(np.linalg.norm(np.sqrt(sw)[:, None] * Xs, ord=2))
        L_lip = max(smax * smax + self.lambda2 * float(np.max(pen_factors)) + 1.0, 1e-3)
        step = 1.0 / L_lip

        l1_vec = self.lambda1 * pen_factors
        l2_vec = self.lambda2 * pen_factors
        n_iter = 0

        for it in range(1, self.max_iter + 1):
            n_iter = it
            resid = Xs @ z + b_z - y
            if it in (10, 30, 80):
                s_new = robust_mad_scale(resid)
                if not is_missing(s_new):
                    delta = max(self.huber_k * float(s_new), 1e-3)

            psi = np.clip(resid, -delta, delta)
            grad_w = Xs.T @ (sw * psi) + l2_vec * z
            grad_b = float(np.sum(sw * psi))

            w_next = _soft_threshold(z - step * grad_w, step * l1_vec)
            b_next = b_z - step * grad_b

            if float(np.dot(z - w_next, w_next - w)) > 0.0:
                t_next = 1.0
                z = w_next.copy()
                b_z = b_next
            else:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
                mom = (t_k - 1.0) / t_next
                z = w_next + mom * (w_next - w)
                b_z = b_next + mom * (b_next - b0)

            diff = float(np.linalg.norm(w_next - w)) + abs(b_next - b0)
            rel = diff / max(float(np.linalg.norm(w_next)) + abs(b_next), 1.0)
            w, b0, t_k = w_next, b_next, t_next
            if rel < self.tol:
                break

        final_resid = Xs @ w + b0 - y
        psi_f = np.clip(final_resid, -delta, delta)
        grad_f = Xs.T @ (sw * psi_f) + l2_vec * w
        kkt_w = np.where(np.abs(w) > 1e-10, np.abs(grad_f + l1_vec * np.sign(w)), np.maximum(np.abs(grad_f) - l1_vec, 0.0))
        kkt_res = float(np.max(kkt_w)) if p > 0 else 0.0
        outlier_frac = float(np.mean(np.abs(final_resid) > delta))

        w_orig = w / x_sd
        b_orig = b0 - float(np.dot(x_mean, w_orig))
        return w_orig, b_orig, delta, n_iter, kkt_res, outlier_frac

    def fit_individual(
        self,
        X: np.ndarray,
        y: np.ndarray,
        coords: Optional[np.ndarray] = None,
        sections: Optional[Sequence[Any]] = None,
        s2o_priors: Optional[Sequence[Any]] = None,
        group_ids: Optional[Sequence[Any]] = None,
        run_cv: bool = True,
    ) -> WeightFitResult:
        """Fit donor-level (or spatial M1) proximal Huber + elastic-net cis-weights."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        if X_arr.ndim != 2 or y_arr.ndim != 1 or X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError("X must be (n, p) and y must be (n,).")
        n, p = X_arr.shape
        fit_method = WeightMethod.HUBER_VORONOI_INDIVIDUAL if coords is not None else WeightMethod.ELASTIC_NET_INDIVIDUAL
        if n < 5 or p < 1:
            return WeightFitResult(
                weights=MissingSentinel(MissingReason.UNDERPOWERED_REFERENCE, f"n={n}, p={p} too small"),
                intercept=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                huber_delta=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                n_iter=0,
                kkt_residual=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                outlier_fraction=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                cv_pearson_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                cv_spearman_signed_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                f_stat=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                passes_predictivity_gate=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                lasso_rate_bound=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
                method=fit_method,
                strength_metric=StrengthMetric.CV_SIGNED_SPEARMAN_R2,
                n_eff_voronoi=MissingSentinel(MissingReason.UNDERPOWERED_REFERENCE, f"n={n} too small"),
                cv_pred_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "fit skipped"),
            )

        if coords is not None:
            sw, v_info = clipped_voronoi_weights(coords, sections=sections)
            perc_flag = bool(v_info.get("percolation_flag", False))
            n_eff_voronoi: MaybeFloat = float((np.sum(sw) ** 2) / max(float(np.sum(sw ** 2)), 1e-12))
        else:
            sw = np.ones(n, dtype=float)
            perc_flag = False
            n_eff_voronoi = float(n)

        pen_factors, n_miss_priors = _s2o_penalty_factors(s2o_priors, p)
        w, b0, delta, n_iter, kkt_res, out_frac = self._fit_huber_fista_core(X_arr, y_arr, sw, pen_factors)

        cv_pearson_r2: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "CV disabled")
        cv_spear_r2: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "CV disabled")
        cv_pred_r2: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "CV disabled")
        cv_p: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "CV disabled")
        f_stat: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "CV disabled")
        passes_gate: Union[bool, MissingSentinel] = MissingSentinel(MissingReason.NOT_EVALUATED, "CV disabled")

        if run_cv and n >= max(self.cv_folds * 2, 10):
            if group_ids is not None:
                g_arr = np.asarray(list(group_ids))
                uniq_g = np.unique(g_arr)
                n_folds = min(self.cv_folds, len(uniq_g))
                fold_ids = np.zeros(n, dtype=int)
                for idx_g, ug in enumerate(uniq_g):
                    fold_ids[g_arr == ug] = idx_g % n_folds
            else:
                n_folds = min(self.cv_folds, n // 2)
                fold_ids = np.arange(n) % n_folds

            if n_folds >= 2:
                preds = np.full(n, np.nan, dtype=float)
                for f in range(n_folds):
                    tr = fold_ids != f
                    va = fold_ids == f
                    if np.sum(tr) < 4 or np.sum(va) < 1:
                        continue
                    wf, bf, _, _, _, _ = self._fit_huber_fista_core(X_arr[tr], y_arr[tr], sw[tr], pen_factors)
                    preds[va] = X_arr[va] @ wf + bf

                valid_cv = np.isfinite(preds) & np.isfinite(y_arr)
                if np.sum(valid_cv) >= 5 and np.std(preds[valid_cv]) > 1e-12 and np.std(y_arr[valid_cv]) > 1e-12:
                    yv = y_arr[valid_cv]
                    pv = preds[valid_cv]
                    pr, _ = pearsonr(yv, pv)
                    sr, sp_val = spearmanr(yv, pv)
                    cv_pearson_r2 = float(np.sign(pr) * (pr ** 2))
                    cv_spear_r2 = float(np.sign(sr) * (sr ** 2))
                    sst = float(np.sum((yv - np.mean(yv)) ** 2))
                    if sst > 1e-12:
                        sse = float(np.sum((yv - pv) ** 2))
                        cv_pred_r2 = float(1.0 - sse / sst)
                    else:
                        cv_pred_r2 = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero y variance in CV")
                    cv_p = float(sp_val)
                    r2_pos = max(float(cv_spear_r2), 0.0)
                    k_active = max(int(np.sum(np.abs(w) > 1e-8)), 1)
                    dof2 = max(int(np.sum(valid_cv)) - k_active - 1, 1)
                    f_stat = float((r2_pos / max(1.0 - r2_pos, 1e-6)) * (dof2 / k_active))
                    passes_gate = bool((cv_spear_r2 >= self.cv_r2_min) and (cv_p <= self.cv_p_max))
                else:
                    cv_pearson_r2 = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero-variance CV predictions")
                    cv_spear_r2 = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero-variance CV predictions")
                    cv_pred_r2 = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero-variance CV predictions")
                    cv_p = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero-variance CV predictions")
                    f_stat = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero-variance CV predictions")
                    passes_gate = False

        s_active = max(int(np.sum(np.abs(w) > 1e-8)), 1)
        lasso_rate = float(np.sqrt(s_active * np.log(max(p, 2)) / max(n, 1)))

        return WeightFitResult(
            weights=w,
            intercept=b0,
            huber_delta=delta,
            n_iter=n_iter,
            kkt_residual=kkt_res,
            outlier_fraction=out_frac,
            cv_pearson_r2=cv_pearson_r2,
            cv_spearman_signed_r2=cv_spear_r2,
            cv_p=cv_p,
            f_stat=f_stat,
            passes_predictivity_gate=passes_gate,
            lasso_rate_bound=lasso_rate,
            percolation_flag=perc_flag,
            n_missing_priors=n_miss_priors,
            method=fit_method,
            strength_metric=StrengthMetric.CV_SIGNED_SPEARMAN_R2,
            n_eff_voronoi=n_eff_voronoi,
            cv_pred_r2=cv_pred_r2,
        )

    def fit_summary(
        self,
        z_eqtl: Sequence[Any],
        ld_ref: np.ndarray,
        s2o_priors: Optional[Sequence[Any]] = None,
        n_eqtl: int = 500,
        dentist_z_thresh: Optional[float] = None,
        dentist_ridge: float = 0.05,
    ) -> WeightFitResult:
        """Unclipped summary-level elastic-net FISTA with O(p^3) precision-matrix DENTIST filter."""
        p = len(z_eqtl)
        R = np.asarray(ld_ref, dtype=float)
        if R.shape != (p, p):
            raise ValueError(f"ld_ref shape {R.shape} != ({p}, {p})")

        obs_mask = np.array([not is_missing(v) for v in z_eqtl], dtype=bool)
        if not np.any(obs_mask):
            return WeightFitResult(
                weights=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "0 observed eQTL SNPs"),
                intercept=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                huber_delta=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                n_iter=0,
                kkt_residual=MissingSentinel(MissingReason.NOT_EVALUATED, "0 observed SNPs"),
                outlier_fraction=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_pearson_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_spearman_signed_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                f_stat=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                passes_predictivity_gate=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                lasso_rate_bound=MissingSentinel(MissingReason.NOT_EVALUATED, "0 observed SNPs"),
                method=WeightMethod.SUMMARY_FISTA,
                strength_metric=StrengthMetric.UNAVAILABLE,
                n_eff_voronoi=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_pred_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            )

        obs_idx = np.where(obs_mask)[0]
        z_obs = np.array([float(z_eqtl[i]) for i in obs_idx], dtype=float)
        R_obs = 0.5 * (R[np.ix_(obs_idx, obs_idx)] + R[np.ix_(obs_idx, obs_idx)].T)

        dropped_orig: List[int] = []
        if dentist_z_thresh is not None and len(z_obs) >= 4:
            keep_local = np.ones(len(z_obs), dtype=bool)
            for _ in range(min(5, len(z_obs) - 3)):
                kl_idx = np.where(keep_local)[0]
                Rk = R_obs[np.ix_(kl_idx, kl_idx)]
                zk = z_obs[kl_idx]
                Omega = np.linalg.inv(Rk + float(dentist_ridge) * np.eye(len(kl_idx)))
                diag_om = np.maximum(np.diag(Omega), 1e-12)
                t_stat = (Omega @ zk) / np.sqrt(diag_om)
                worst = int(np.argmax(np.abs(t_stat)))
                if abs(float(t_stat[worst])) > float(dentist_z_thresh):
                    orig_i = int(obs_idx[kl_idx[worst]])
                    dropped_orig.append(orig_i)
                    keep_local[kl_idx[worst]] = False
                else:
                    break
            obs_idx = obs_idx[keep_local]
            z_obs = z_obs[keep_local]
            R_obs = R_obs[np.ix_(keep_local, keep_local)]

        if len(obs_idx) == 0:
            return WeightFitResult(
                weights=MissingSentinel(MissingReason.WEIGHT_FIT_FAILED, "all SNPs dropped by DENTIST"),
                intercept=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                huber_delta=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                n_iter=0,
                kkt_residual=MissingSentinel(MissingReason.NOT_EVALUATED, "fit failed"),
                outlier_fraction=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_pearson_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_spearman_signed_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                f_stat=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                passes_predictivity_gate=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                lasso_rate_bound=MissingSentinel(MissingReason.NOT_EVALUATED, "fit failed"),
                dentist_dropped_indices=dropped_orig,
                method=WeightMethod.SUMMARY_FISTA,
                strength_metric=StrengthMetric.UNAVAILABLE,
                n_eff_voronoi=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
                cv_pred_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            )

        pen_all, n_miss_priors = _s2o_penalty_factors(s2o_priors, p)
        pen_obs = pen_all[obs_idx]
        eigs = np.linalg.eigvalsh(R_obs)
        ridge_floor = max(0.0, -float(eigs[0]) + 1e-3) + 1e-3
        R_reg = R_obs + ridge_floor * np.eye(len(obs_idx))

        r_marg = z_obs / np.sqrt(float(max(n_eqtl, 1)))
        l1_vec = (self.lambda1 / np.sqrt(float(max(n_eqtl, 1)))) * pen_obs
        l2_vec = self.lambda2 * pen_obs

        L_lip = max(float(np.max(eigs)) + ridge_floor + float(np.max(l2_vec)), 1e-3)
        step = 1.0 / L_lip

        w = np.zeros(len(obs_idx), dtype=float)
        z = w.copy()
        t_k = 1.0
        n_iter = 0
        for it in range(1, self.max_iter + 1):
            n_iter = it
            grad = R_reg @ z - r_marg + l2_vec * z
            w_next = _soft_threshold(z - step * grad, step * l1_vec)
            if float(np.dot(z - w_next, w_next - w)) > 0.0:
                t_next = 1.0
                z = w_next.copy()
            else:
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_k * t_k))
                z = w_next + ((t_k - 1.0) / t_next) * (w_next - w)
            if float(np.linalg.norm(w_next - w)) / max(float(np.linalg.norm(w_next)), 1.0) < self.tol:
                w = w_next
                break
            w, t_k = w_next, t_next

        grad_f = R_reg @ w - r_marg + l2_vec * w
        kkt = np.where(np.abs(w) > 1e-10, np.abs(grad_f + l1_vec * np.sign(w)), np.maximum(np.abs(grad_f) - l1_vec, 0.0))
        kkt_res = float(np.max(kkt)) if len(w) > 0 else 0.0

        w_full = np.zeros(p, dtype=float)
        w_full[obs_idx] = w
        s_active = max(int(np.sum(np.abs(w) > 1e-8)), 1)
        lasso_rate = float(np.sqrt(s_active * np.log(max(p, 2)) / max(n_eqtl, 1)))

        return WeightFitResult(
            weights=w_full,
            intercept=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            huber_delta=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode (unclipped)"),
            n_iter=n_iter,
            kkt_residual=kkt_res,
            outlier_fraction=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            cv_pearson_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            cv_spearman_signed_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            cv_p=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            f_stat=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            passes_predictivity_gate=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            lasso_rate_bound=lasso_rate,
            n_missing_priors=n_miss_priors,
            dentist_dropped_indices=dropped_orig,
            method=WeightMethod.SUMMARY_FISTA,
            strength_metric=StrengthMetric.UNAVAILABLE,
            n_eff_voronoi=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
            cv_pred_r2=MissingSentinel(MissingReason.NOT_EVALUATED, "summary mode"),
        )


def cutoff_residual_sweep_refit(
    fitter: HuberVoronoiWeightFitter,
    X: np.ndarray,
    y: np.ndarray,
    quantiles: Sequence[float] = (0.95, 0.90),
) -> CutoffCertificate:
    """Residual-cutoff sweep stability certificate; returns MissingSentinel if <2 fits succeed."""
    base = fitter.fit_individual(X, y, run_cv=False)
    if is_missing(base.weights):
        return CutoffCertificate(
            status="NOT_EVALUATED",
            min_grex_corr=MissingSentinel(MissingReason.NOT_EVALUATED, "base fit failed"),
            stable=MissingSentinel(MissingReason.NOT_EVALUATED, "base fit failed"),
            n_sweeps_fitted=0,
        )
    w0 = np.asarray(base.weights, dtype=float)
    b0 = float(base.intercept)
    preds0 = X @ w0 + b0
    res0 = np.abs(y - preds0)

    corrs: List[float] = []
    for q in quantiles:
        thr = float(np.quantile(res0, q))
        keep = res0 <= thr
        if int(np.sum(keep)) < 8:
            continue
        sub = fitter.fit_individual(X[keep], y[keep], run_cv=False)
        if is_missing(sub.weights):
            continue
        preds_q = X @ np.asarray(sub.weights, dtype=float) + float(sub.intercept)
        if np.std(preds0) > 1e-12 and np.std(preds_q) > 1e-12:
            corrs.append(float(pearsonr(preds0, preds_q)[0]))

    if len(corrs) < 2:
        return CutoffCertificate(
            status="NOT_EVALUATED",
            min_grex_corr=MissingSentinel(MissingReason.NOT_EVALUATED, "fewer than 2 valid cutoff sweeps"),
            stable=MissingSentinel(MissingReason.NOT_EVALUATED, "fewer than 2 valid cutoff sweeps"),
            n_sweeps_fitted=len(corrs),
        )
    min_c = float(min(corrs))
    return CutoffCertificate(
        status="EVALUATED",
        min_grex_corr=min_c,
        stable=bool(min_c >= 0.85),
        n_sweeps_fitted=len(corrs),
    )


def score_l1000_reversal(
    disease_z: Union[Dict[str, float], Sequence[float]],
    drug_z: Union[Dict[str, float], Sequence[float]],
    delta: float = 2.0,
    n_perm: int = 500,
    seed: int = 2026,
    sign_convention: str = "legacy_positive",
) -> Dict[str, Any]:
    """Gene-ID-matched Huber-clipped LINCS L1000 reversal score (aligned with cgr_enter, delta=2.0)."""
    if sign_convention not in ("legacy_positive", "adr003_negative"):
        raise ValueError(
            f"Unsupported sign_convention {sign_convention!r}; expected 'legacy_positive' or 'adr003_negative'."
        )
    if sign_convention == "adr003_negative":
        from ._compat import compute_l1000_adr003

        if isinstance(disease_z, dict) and isinstance(drug_z, dict):
            d_map = {str(k): float(v) for k, v in disease_z.items() if not is_missing(v) and np.isfinite(float(v)) and abs(float(v)) > 1e-12}
            p_map = {str(k): float(v) for k, v in drug_z.items() if not is_missing(v) and np.isfinite(float(v))}
        else:
            d_arr = np.asarray(list(disease_z), dtype=float)
            p_arr = np.asarray(list(drug_z), dtype=float)
            if d_arr.shape != p_arr.shape:
                raise ValueError(f"L1000 signature lengths mismatch: {d_arr.shape} vs {p_arr.shape}")
            d_map = {f"G{i}": float(v) for i, v in enumerate(d_arr) if np.isfinite(v) and abs(v) > 1e-12}
            p_map = {f"G{i}": float(v) for i, v in enumerate(p_arr) if np.isfinite(v)}
        if not d_map or not p_map:
            return {
                "reversal_score": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no shared L1000 genes"),
                "perm_p": MissingSentinel(MissingReason.NOT_EVALUATED, "no shared genes"),
                "n_shared": 0,
                "sign_convention": "adr003_negative",
            }
        out_adr = compute_l1000_adr003(d_map, p_map, delta=delta, n_perm=n_perm, seed=seed)
        score_val = (
            MissingSentinel(MissingReason.LOW_COVERAGE, "insufficient L1000 overlap")
            if out_adr["score"] is None
            else out_adr["score"]
        )
        p_val = (
            out_adr["p_gene_vif"]
            if out_adr["p_gene_vif"] is not None
            else MissingSentinel(MissingReason.NOT_EVALUATED, "no non-signature pool for gene VIF null")
        )
        return {
            "reversal_score": score_val,
            "perm_p": p_val,
            "n_shared": out_adr["n_shared"],
            "delta": out_adr["delta"],
            "sign_convention": "adr003_negative",
            "enter_core_result": out_adr["enter_core_result"],
        }
    if isinstance(disease_z, dict) and isinstance(drug_z, dict):
        shared = sorted(set(disease_z.keys()) & set(drug_z.keys()))
        if not shared:
            return {
                "reversal_score": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no shared L1000 genes"),
                "perm_p": MissingSentinel(MissingReason.NOT_EVALUATED, "no shared genes"),
                "n_shared": 0,
            }
        d_vec = np.array([float(disease_z[g]) for g in shared], dtype=float)
        p_vec = np.array([float(drug_z[g]) for g in shared], dtype=float)
    else:
        d_vec = np.asarray(list(disease_z), dtype=float)
        p_vec = np.asarray(list(drug_z), dtype=float)
        if d_vec.shape != p_vec.shape:
            raise ValueError(f"L1000 signature lengths mismatch: {d_vec.shape} vs {p_vec.shape}")

    valid = np.isfinite(d_vec) & np.isfinite(p_vec) & (np.abs(d_vec) > 1e-12)
    d_v = d_vec[valid]
    p_v = p_vec[valid]
    n_eff = int(d_v.size)
    if n_eff == 0:
        return {
            "reversal_score": MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no non-zero disease genes"),
            "perm_p": MissingSentinel(MissingReason.NOT_EVALUATED, "no non-zero genes"),
            "n_shared": 0,
        }

    d_clip = np.clip(d_v, -delta, delta)
    p_clip = np.clip(p_v, -delta, delta)
    denom = float(np.sum(np.abs(d_clip))) * delta
    score = float(-np.dot(d_clip, p_clip) / max(denom, 1e-12))

    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm_p = rng.permutation(p_clip)
        s_perm = float(-np.dot(d_clip, perm_p) / max(denom, 1e-12))
        if s_perm >= score:
            ge_count += 1
    perm_p = float((ge_count + 1) / (n_perm + 1))

    return {
        "reversal_score": score,
        "perm_p": perm_p,
        "n_shared": n_eff,
        "delta": float(delta),
    }
