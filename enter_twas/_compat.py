"""Dual-backend compatibility adapter for enter-twas v3.1.0.

When `enter-core>=2.1.0` is installed, all shared primitives delegate directly to `enter_core`.
When `enter-twas` is installed standalone (e.g., on clean CI runners before `enter-core` is
published to PyPI), exact numerically equivalent fallbacks are used with zero silent imputation.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

MIN_ENTER_CORE_VERSION: str = "2.1.0"
from scipy.stats import norm

def _parse_pep440_major_minor(ver: str) -> Tuple[int, int]:
    m = re.match(r"^\s*(\d+)\.(\d+)", str(ver))
    if not m:
        raise RuntimeError(f"Unparseable enter_core version string: {ver!r}")
    return int(m.group(1)), int(m.group(2))


try:
    import enter_core as _enter_core

    if hasattr(_enter_core, "__distribution__") and _enter_core.__distribution__ != "enter-core":
        raise RuntimeError(f"Unexpected enter_core distribution: {_enter_core.__distribution__!r}")
    if _parse_pep440_major_minor(str(_enter_core.__version__)) < (2, 1):
        raise RuntimeError(f"enter-twas 3.1.0 requires enter-core>=2.1.0, got {_enter_core.__version__}")
    if _enter_core.BAR_INCREMENT != 0:
        raise RuntimeError("Structural lock violation: enter_core.BAR_INCREMENT != 0")
    ENTER_CORE_WIRED: bool = True
    ENTER_CORE_VERSION: Optional[str] = str(_enter_core.__version__)
except ImportError:
    _enter_core = None  # type: ignore[assignment]
    ENTER_CORE_WIRED = False
    ENTER_CORE_VERSION = None


if ENTER_CORE_WIRED:
    from enter_core import (
        block_diagonal_r_paving,
        chebyshev_spectral_screen,
        cutoff_stability_certificate,
        finite_sample_op_bound,
        kl_chernoff_sequential_pvalue,
        moment_quotient_outlier_screen,
        relative_sign_cancellation_audit,
        seesaw_coloc_power_budget,
    )
    from enter_core.combine import acat as _ec_acat
    from enter_core.experimental import (
        cat0_excess_contraction,
        glassy_ld_jamming_diagnostic,
        holevo_coloc_capacity_diagnostic,
    )
    from enter_core.perturbation import score_l1000_reversal as _ec_score_l1000
    from enter_core.types import ExperimentalWarning, PValue as _ECPValue
else:
    class ExperimentalWarning(UserWarning):  # type: ignore[no-redef]
        """Issued by quarantined experimental diagnostics (ADR-005)."""

    @dataclass(frozen=True)
    class _StandaloneResult:
        value: Any
        flags: Tuple[Any, ...] = ()
        schema: str = "enter_twas/standalone@1"

    @dataclass(frozen=True)
    class _StandalonePValue:
        logp: float

        @property
        def p(self) -> float:
            return float(math.exp(max(self.logp, -745.0)))

    @dataclass(frozen=True)
    class _ChebyshevOut:
        n_dim: int
        degree: int
        passband: Tuple[float, float]
        max_gershgorin_upper: float
        min_gershgorin_lower: float
        chebyshev_indicator: float
        outside_passband: bool
        recommended_paving_lambda: float

    @dataclass(frozen=True)
    class _CutoffOut:
        top_k: int
        n_items: int
        kth_score: float
        k_plus_1_score: float
        boundary_gap: float
        perturbation_radius: float
        certified_stable: bool
        safety_margin: float

    @dataclass(frozen=True)
    class _SeesawOut:
        n_gwas: int
        n_eqtl: int
        r2_gwas: float
        r2_eqtl: float
        ncp_gwas: float
        ncp_eqtl: float
        bottleneck_arm: str
        min_ncp: float
        seesaw_adequate: bool

    @dataclass(frozen=True)
    class _BlockPavingOut:
        matrix: np.ndarray
        r_blocks: int
        off_block_frobenius_norm: float
        cond_before: float
        cond_after: float
        block_sizes: Tuple[int, ...]

    @dataclass(frozen=True)
    class _FiniteOpOut:
        op_bound: float
        dim_p: int
        n_samples: int
        delta: float
        subgaussian_c: float
        effective_rank: float

    @dataclass(frozen=True)
    class _RelCancelOut:
        net_sum: float
        l1_sum: float
        cancellation_ratio: float
        n_positive: int
        n_negative: int
        cancellation_flagged: bool

    @dataclass(frozen=True)
    class _MomentQuotOut:
        kurtosis_quotient: float
        normal_baseline: float
        outlier_indices: Tuple[int, ...]
        max_abs_std_resid: float
        outlier_flagged: bool

    @dataclass(frozen=True)
    class _SeqOut:
        pvalue: _StandalonePValue
        n_exceedances: int
        n_draws: int
        max_draws: int
        stopped_early: bool
        stop_reason: str
        kl_upper_tail_bound: float
        speedup_ratio: float

    def _kl_bern(p: float, q: float) -> float:
        p = min(max(p, 1e-15), 1.0 - 1e-15)
        q = min(max(q, 1e-15), 1.0 - 1e-15)
        return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))

    def chebyshev_spectral_screen(  # type: ignore[misc]
        ld_matrix: np.ndarray,
        *,
        lambda_min_target: float = 0.05,
        lambda_max_target: Optional[float] = None,
        degree: int = 8,
        n_probes: int = 16,
        seed: int = 0,
    ) -> _StandaloneResult:
        R = np.asarray(ld_matrix, dtype=float)
        R = 0.5 * (R + R.T)
        n = R.shape[0]
        diag = np.diag(R)
        off_abs = np.sum(np.abs(R), axis=1) - np.abs(diag)
        g_lo = float(np.min(diag - off_abs))
        g_hi = float(np.max(diag + off_abs))
        hi_target = float(lambda_max_target) if lambda_max_target is not None else max(g_hi, float(n))
        center = 0.5 * (hi_target + lambda_min_target)
        half_width = 0.5 * (hi_target - lambda_min_target)
        rng = np.random.default_rng(seed)
        probes = rng.choice([-1.0, 1.0], size=(n, max(1, n_probes)))
        probes /= np.linalg.norm(probes, axis=0, keepdims=True)
        T_prev = probes
        T_curr = (R @ probes - center * probes) / half_width
        for _ in range(2, degree + 1):
            T_next = 2.0 * ((R @ T_curr - center * T_curr) / half_width) - T_prev
            T_prev, T_curr = T_curr, T_next
        max_ratio = float(np.max(np.linalg.norm(T_curr, axis=0)))
        outside = max_ratio > 1.0 + 1e-6
        deficit = max(0.0, lambda_min_target - g_lo)
        rec_lam = 0.0 if not outside else min(0.5, max(0.02, deficit / (1.0 + deficit)))
        return _StandaloneResult(
            value=_ChebyshevOut(n, degree, (lambda_min_target, hi_target), g_hi, g_lo, max_ratio, outside, rec_lam)
        )

    def cutoff_stability_certificate(  # type: ignore[misc]
        scores: Sequence[float] | np.ndarray,
        *,
        top_k: int,
        perturbation_radius: float,
        higher_is_better: bool = True,
    ) -> _StandaloneResult:
        arr = np.asarray(scores, dtype=float)
        if top_k < 1 or top_k >= arr.size:
            raise ValueError(f"top_k must satisfy 1 <= top_k < len(scores), got top_k={top_k}, n={arr.size}.")
        ordered = np.sort(arr)[::-1] if higher_is_better else np.sort(arr)
        s_k = float(ordered[top_k - 1])
        s_k1 = float(ordered[top_k])
        gap = abs(s_k - s_k1)
        margin = gap - 2.0 * perturbation_radius
        return _StandaloneResult(
            value=_CutoffOut(top_k, int(arr.size), s_k, s_k1, gap, perturbation_radius, margin > 0.0, margin)
        )

    def seesaw_coloc_power_budget(  # type: ignore[misc]
        n_gwas: int,
        n_eqtl: int,
        r2_gwas: float,
        r2_eqtl: float,
        *,
        min_ncp_threshold: float = 16.0,
    ) -> _StandaloneResult:
        ncp_g = float(n_gwas) * r2_gwas
        ncp_e = float(n_eqtl) * r2_eqtl
        bottleneck = "GWAS" if ncp_g <= ncp_e else "EQTL"
        min_ncp = min(ncp_g, ncp_e)
        return _StandaloneResult(
            value=_SeesawOut(n_gwas, n_eqtl, r2_gwas, r2_eqtl, ncp_g, ncp_e, bottleneck, min_ncp, min_ncp >= min_ncp_threshold)
        )

    def block_diagonal_r_paving(  # type: ignore[misc]
        mat: np.ndarray, *, r_blocks: int = 2, lambda_pave: float = 0.02
    ) -> _StandaloneResult:
        A = 0.5 * (np.asarray(mat, dtype=float) + np.asarray(mat, dtype=float).T)
        n = A.shape[0]
        eb = np.linalg.eigvalsh(A)
        cb = float(eb[-1] / eb[0]) if eb[0] > 0.0 else float("inf")
        splits = np.array_split(np.arange(n), r_blocks)
        paved = np.zeros_like(A)
        sizes = []
        for idx in splits:
            if idx.size == 0:
                continue
            sizes.append(int(idx.size))
            sub = A[np.ix_(idx, idx)]
            if lambda_pave > 0.0:
                sub = (1.0 - lambda_pave) * sub + lambda_pave * np.eye(idx.size)
            paved[np.ix_(idx, idx)] = 0.5 * (sub + sub.T)
        ea = np.linalg.eigvalsh(paved)
        ca = float(ea[-1] / ea[0]) if ea[0] > 0.0 else float("inf")
        return _StandaloneResult(
            value=_BlockPavingOut(paved, len(sizes), float(np.linalg.norm(A - paved, ord="fro")), cb, ca, tuple(sizes))
        )

    def finite_sample_op_bound(  # type: ignore[misc]
        dim_p: int, n_samples: int, *, delta: float = 0.05, subgaussian_c: float = 1.0, effective_rank: Optional[float] = None
    ) -> _StandaloneResult:
        r_eff = float(dim_p) if effective_rank is None else float(effective_rank)
        u = (r_eff + math.log(2.0 / delta)) / float(n_samples)
        return _StandaloneResult(value=_FiniteOpOut(float(subgaussian_c * (math.sqrt(u) + u)), dim_p, n_samples, delta, subgaussian_c, r_eff))

    def relative_sign_cancellation_audit(  # type: ignore[misc]
        effects: Sequence[float] | np.ndarray,
        *,
        weights: Optional[Sequence[float] | np.ndarray] = None,
        cancellation_threshold: float = 0.50,
    ) -> _StandaloneResult:
        e = np.asarray(effects, dtype=float)
        w = np.ones(e.size, dtype=float) if weights is None else np.asarray(weights, dtype=float)
        net = float(np.sum(w * e))
        l1 = float(np.sum(w * np.abs(e)))
        ratio = 0.0 if l1 == 0.0 else max(0.0, min(1.0, 1.0 - abs(net) / l1))
        n_pos = int(np.sum(e > 0.0))
        n_neg = int(np.sum(e < 0.0))
        return _StandaloneResult(value=_RelCancelOut(net, l1, ratio, n_pos, n_neg, ratio >= cancellation_threshold and n_pos > 0 and n_neg > 0))

    def moment_quotient_outlier_screen(  # type: ignore[misc]
        betas: np.ndarray, variances: np.ndarray, *, quotient_threshold: float = 4.5, resid_z_threshold: float = 3.0
    ) -> _StandaloneResult:
        b = np.asarray(betas, dtype=float)
        v = np.asarray(variances, dtype=float)
        w = 1.0 / v
        mu = float(np.sum(w * b) / np.sum(w))
        sr = (b - mu) / np.sqrt(v)
        m2 = float(np.mean(sr ** 2))
        m4 = float(np.mean(sr ** 4))
        q42 = (m4 / (m2 * m2)) if m2 > 1e-18 else 0.0
        outs = tuple(int(i) for i in range(b.size) if abs(float(sr[i])) >= resid_z_threshold)
        return _StandaloneResult(value=_MomentQuotOut(q42, 3.0, outs, float(np.max(np.abs(sr))), (q42 > quotient_threshold) or (len(outs) > 0)))

    def kl_chernoff_sequential_pvalue(  # type: ignore[misc]
        stat_observed: float,
        draw_null_stat: Callable[[np.random.Generator], float],
        *,
        rng: np.random.Generator,
        alpha: float = 0.05,
        max_draws: int = 1000,
        min_draws: int = 50,
        batch_size: int = 25,
        futility_hits: int = 20,
        confidence_delta: float = 1e-3,
        two_sided: bool = False,
    ) -> _StandaloneResult:
        """Exact Besag-Clifford (1991) sequential Monte Carlo stopping with KL-Chernoff diagnostic."""
        obs_cmp = abs(stat_observed) if two_sided else stat_observed
        n_draws = 0
        n_exc = 0
        stopped = False
        reason = "MAX_DRAWS_REACHED"
        while n_draws < max_draws:
            v = float(draw_null_stat(rng))
            if not math.isfinite(v):
                continue
            n_draws += 1
            if (abs(v) if two_sided else v) >= obs_cmp:
                n_exc += 1
                if n_exc == futility_hits:
                    stopped = True
                    reason = "BESAG_CLIFFORD_FUTILITY"
                    break
        if stopped:
            p_est = min(1.0, max(1e-300, n_exc / max(1, n_draws)))
        else:
            p_est = min(1.0, max(1e-300, (n_exc + 1.0) / (n_draws + 1.0)))
        rate = n_exc / max(1, n_draws)
        kl_b = math.exp(-n_draws * _kl_bern(rate, alpha)) if (n_draws > 0 and rate > alpha) else 1.0
        return _StandaloneResult(
            value=_SeqOut(_StandalonePValue(math.log(p_est)), n_exc, n_draws, max_draws, stopped, reason, float(kl_b), max_draws / max(1, n_draws))
        )

    def glassy_ld_jamming_diagnostic(ld_matrix: np.ndarray) -> _StandaloneResult:  # type: ignore[misc]
        warnings.warn(
            "glassy_ld_jamming_diagnostic is EXPERIMENTAL (ADR-005) and must not gate decisions.",
            ExperimentalWarning,
            stacklevel=2,
        )
        R = np.asarray(ld_matrix, dtype=float)
        off = R - np.diag(np.diag(R))
        q_ea = float(np.mean(off ** 2)) if off.size > 0 else 0.0
        return _StandaloneResult(value={"edwards_anderson_q": q_ea, "experimental": True})

    def cat0_excess_contraction(dist_ab: float, dist_ac: float, dist_bc: float, dist_mid: float) -> _StandaloneResult:  # type: ignore[misc]
        warnings.warn(
            "cat0_excess_contraction is EXPERIMENTAL (ADR-005) and must not gate decisions.",
            ExperimentalWarning,
            stacklevel=2,
        )
        rhs = 0.5 * (dist_ac ** 2 + dist_bc ** 2) - 0.25 * (dist_ab ** 2)
        return _StandaloneResult(value={"excess_contraction": float(rhs - dist_mid ** 2), "experimental": True})

    def holevo_coloc_capacity_diagnostic(pp_h3: float, pp_h4: float) -> _StandaloneResult:  # type: ignore[misc]
        warnings.warn(
            "holevo_coloc_capacity_diagnostic is EXPERIMENTAL (ADR-005) and must not gate decisions.",
            ExperimentalWarning,
            stacklevel=2,
        )
        s = min(max(pp_h3 + pp_h4, 1e-12), 1.0)
        p = min(max(pp_h4 / s, 1e-12), 1.0 - 1e-12)
        h = -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
        return _StandaloneResult(value={"holevo_proxy_bits": float(1.0 - h), "experimental": True})


def compute_acat_pvalue(p_list: Sequence[float], w_arr: np.ndarray, p_max: float = 0.999) -> float:
    """Compute ACAT p-value via enter-core (when wired) or exact log-space standalone fallback."""
    if ENTER_CORE_WIRED:
        pvs = [_ECPValue.from_p(min(max(float(p), 1e-300), p_max)) for p in p_list]
        res = _ec_acat(pvs, weights=w_arr)
        return float(res.value.pvalue.p)

    p_arr = np.clip(np.asarray(p_list, dtype=float), 1e-300, p_max)
    w_norm = w_arr / float(np.sum(w_arr))
    tiny = p_arr < 1e-15
    terms = np.empty_like(p_arr)
    terms[tiny] = w_norm[tiny] / (math.pi * p_arr[tiny])
    terms[~tiny] = w_norm[~tiny] * np.tan((0.5 - p_arr[~tiny]) * math.pi)
    t_stat = float(np.sum(terms))
    if t_stat > 1e15:
        return float(max(1e-300, 1.0 / (math.pi * t_stat)))
    return float(min(1.0, max(1e-300, 0.5 - math.atan(t_stat) / math.pi)))


def compute_l1000_adr003(
    d_map: Mapping[str, float],
    p_map: Mapping[str, float],
    *,
    delta: float = 2.0,
    n_perm: int = 500,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute ADR-003 L1000 connectivity (negative = reversal) via enter-core or exact standalone."""
    if ENTER_CORE_WIRED:
        ec_res = _ec_score_l1000(
            d_map,
            p_map,
            delta=delta,
            min_n_obs=1,
            min_coverage=0.0,
            rng=np.random.default_rng(seed),
            n_gene_perm=n_perm,
        )
        ec_out = ec_res.value
        return {
            "score": None if ec_out.score.is_missing else ec_out.score.unwrap(),
            "p_gene_vif": None if ec_out.p_gene_vif_null is None else ec_out.p_gene_vif_null.p,
            "n_shared": ec_out.n_aligned,
            "delta": ec_out.delta,
            "enter_core_result": ec_res,
        }

    shared = sorted(set(d_map.keys()) & set(p_map.keys()))
    if not shared:
        return {"score": None, "p_gene_vif": None, "n_shared": 0, "delta": delta, "enter_core_result": None}
    x = np.clip(np.array([float(d_map[g]) for g in shared], dtype=float), -delta, delta)
    y = np.clip(np.array([float(p_map[g]) for g in shared], dtype=float), -delta, delta)
    obs = float(np.mean(x * y))

    non_sig = [float(v) for g, v in p_map.items() if g not in d_map and math.isfinite(float(v))]
    p_vif: Optional[float] = None
    if len(non_sig) >= len(shared):
        rng = np.random.default_rng(seed)
        pool = np.clip(np.asarray(non_sig, dtype=float), -delta, delta)
        draws = np.array([float(np.mean(x * pool[rng.choice(pool.size, size=len(shared), replace=False)])) for _ in range(n_perm)])
        mu = float(np.mean(draws))
        sd = math.sqrt(max(float(np.var(draws, ddof=1)), 1e-18))
        p_vif = float(norm.cdf((obs - mu) / sd))
    return {"score": obs, "p_gene_vif": p_vif, "n_shared": len(shared), "delta": delta, "enter_core_result": None}
