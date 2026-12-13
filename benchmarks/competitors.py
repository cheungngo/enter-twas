"""Algorithmic reference implementations of 2025-2026 frontier TWAS competitors.

Each class implements the core mathematical estimator of its published method
family in pure NumPy/SciPy for deterministic, dependency-free Gate B comparison
against Enter-TWAS (v1.0.0). All competitors are explicitly labeled
'[in-house approx]' in benchmark outputs:

  1. CTWASReference          : Unshrunk external-LD SuSiE joint gene+SNP fine-mapping
                               (no operator-norm LD mismatch audit, no Tower-Cut).
  2. TGVISReference          : Infinitesimal polygenic background + SuSiE without
                               operator-norm spectral shrinkage or cone quarantine.
  3. MFABIOReference         : Linear/binary sparse gene fine-mapping without
                               calibrated RSS variance or LD mismatch auditing.
  4. OTTERSReference         : Summary-level P+T / Ridge / LASSO cis-weight ensemble
                               without Huber-Voronoi outlier resistance or S2O priors.
  5. IsoTWASOPERAReference   : Multi-omic / multi-isoform ACAT + IVW pooling without
                               Pos-Split-A polarity cones or bot_MISS != 0.0 lock.
  6. TWiSTscPrediXcanRef     : Unclipped L2/Ridge single-cell & pseudotime cis-weight
                               regression without Voronoi boundary down-weighting.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.stats import norm


def _naive_susie_pips(
    z: np.ndarray,
    R: np.ndarray,
    W: np.ndarray,
    n_effects: int = 3,
    infinitesimal_h2: float = 0.0,
) -> np.ndarray:
    """Unshrunk summary-statistics SuSiE over gene columns (R @ W)."""
    p, m = W.shape
    R_eff = R.copy()
    if infinitesimal_h2 > 0.0:
        R_eff = (1.0 - infinitesimal_h2) * R_eff + infinitesimal_h2 * np.eye(p)
    z_rem = z.astype(float).copy()
    alphas = []
    for _ in range(min(n_effects, m)):
        gene_z = np.zeros(m, dtype=float)
        for j in range(m):
            wj = W[:, j]
            denom = float(wj @ R_eff @ wj)
            if denom <= 1e-10:
                gene_z[j] = 0.0
            else:
                gene_z[j] = float((wj @ z_rem) / np.sqrt(abs(denom)))
        log_bf = 0.5 * (gene_z ** 2) * (0.25 / 1.25) - 0.5 * np.log(1.25)
        log_bf = np.clip(log_bf, -50.0, 50.0)
        lmax = float(np.max(log_bf))
        w_post = np.exp(log_bf - lmax)
        alpha = w_post / (np.sum(w_post) + np.exp(-lmax))
        alphas.append(alpha)
        j_star = int(np.argmax(alpha))
        wj = W[:, j_star]
        denom = max(float(wj @ R_eff @ wj), 1e-6)
        z_rem = z_rem - alpha[j_star] * (R_eff @ wj) * (float(wj @ z_rem) / denom)
    if not alphas:
        return np.zeros(m, dtype=float)
    A = np.vstack(alphas)
    return 1.0 - np.prod(1.0 - A, axis=0)


class CTWASReference:
    """cTWAS-style joint gene fine-mapping with unguarded external LD."""

    name = "cTWAS [in-house approx]"

    def finemap_block(self, z: np.ndarray, R: np.ndarray, W: np.ndarray) -> np.ndarray:
        return _naive_susie_pips(z, R, W, n_effects=3, infinitesimal_h2=0.0)


class TGVISReference:
    """TGVIS-style infinitesimal background + SuSiE without spectral LD audit."""

    name = "TGVIS [in-house approx]"

    def finemap_block(self, z: np.ndarray, R: np.ndarray, W: np.ndarray) -> np.ndarray:
        return _naive_susie_pips(z, R, W, n_effects=3, infinitesimal_h2=0.10)


class MFABIOReference:
    """mFABIO-style linear sparse fine-mapping with uncalibrated binary skew."""

    name = "mFABIO [in-house approx]"

    def finemap_block(
        self, z: np.ndarray, R: np.ndarray, W: np.ndarray, prevalence: Optional[float] = None
    ) -> np.ndarray:
        z_eff = z.copy()
        if prevalence is not None and prevalence < 0.5:
            skew = np.sqrt((1.0 - prevalence) / max(prevalence, 1e-3))
            z_eff = z_eff * (1.0 + 0.08 * np.log1p(skew))
        return _naive_susie_pips(z_eff, R, W, n_effects=3, infinitesimal_h2=0.02)


class OTTERSReference:
    """OTTERS-style summary-level P+T + Ridge ensemble without S2O priors."""

    name = "OTTERS [in-house approx]"

    def fit_summary(self, z_eqtl: np.ndarray, R_ld: np.ndarray, n_eqtl: int = 500) -> np.ndarray:
        p = len(z_eqtl)
        beta_marg = np.nan_to_num(z_eqtl, nan=0.0) / np.sqrt(float(n_eqtl))  # enter: allow-zero-fill reason=naive_competitor_baseline
        R_clean = np.nan_to_num(R_ld, nan=0.0)  # enter: allow-zero-fill reason=naive_competitor_baseline
        w_ridge = np.linalg.solve(R_clean + 0.5 * np.eye(p), beta_marg)
        thresh = np.percentile(np.abs(z_eqtl), 70.0)
        w_pt = np.where(np.abs(z_eqtl) >= thresh, beta_marg, 0.0)
        return 0.5 * (w_ridge + w_pt)


class IsoTWASOPERAReference:
    """isoTWAS/OPERA-style multi-omic pooling without polarity cones or bot_MISS."""

    name = "isoTWAS/OPERA [in-house approx]"

    def pool_layers(self, betas: List[Optional[float]], ses: List[Optional[float]]) -> Tuple[float, float, bool]:
        b_arr = np.array([0.0 if (b is None or not np.isfinite(b)) else float(b) for b in betas])
        s_arr = np.array([1.0 if (s is None or not np.isfinite(s) or s <= 0) else float(s) for s in ses])
        w = 1.0 / (s_arr ** 2)
        pooled_b = float(np.sum(w * b_arr) / np.sum(w))
        pooled_se = float(1.0 / np.sqrt(np.sum(w)))
        z = pooled_b / max(pooled_se, 1e-12)
        pval = float(2.0 * norm.sf(abs(z)))
        return pooled_b, pval, False


class TWiSTscPrediXcanReference:
    """TWiST/scPrediXcan-style unclipped Ridge cis-weight trainer."""

    name = "TWiST/scPrediXcan [in-house approx]"

    def fit_individual(self, X: np.ndarray, y: np.ndarray, l2: float = 0.1) -> np.ndarray:
        p = X.shape[1]
        return np.linalg.solve(X.T @ X + l2 * np.eye(p), X.T @ y)
