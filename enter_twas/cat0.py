"""Stage 5: Deattenuated Cross-Ancestry Correlation (Primary), Signed 2-Ancestry Log-BM & Experimental CAT(0) (v1.1.0).

Upgrades for v1.1.0:
  - §4.5: Unclipped deattenuated correlation + block-jackknife 95% CI + MissingSentinel
          when signal-variance denominator <= 0 (never silent None or 0.0).
  - D3: Fixes sign-blind Log-Brunn-Minkowski bug via signed_log_bm_concordance so opposite
        profiles (u vs -u) yield maximum divergence (1.0) rather than 0.0.
  - D1: Detects degenerate distinct-orthant unit-vector wedges (all pairwise distances == 2.0,
        where kappa_anc trivially equals 2/3) and returns status='DEGENERATE_ORTHANT_WEDGE'
        with kappa_anc_mean=MissingSentinel(DEGENERATE_GEOMETRY).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

from .types import DocumentaryRubric, MaybeFloat, MissingReason, MissingSentinel


def deattenuated_corr(
    beta_a: np.ndarray,
    se_a: np.ndarray,
    beta_b: np.ndarray,
    se_b: np.ndarray,
    block_ids: Optional[Sequence[Any]] = None,
    n_jackknife_blocks: int = 10,
) -> Dict[str, Any]:
    """Measurement-error-corrected cross-ancestry effect correlation (unclipped) with
    block-jackknife 95% CI and jointly significant sign test."""
    ba = np.asarray(beta_a, dtype=float)
    sa = np.asarray(se_a, dtype=float)
    bb = np.asarray(beta_b, dtype=float)
    sb = np.asarray(se_b, dtype=float)
    n = ba.size
    if n < 3 or sa.size != n or bb.size != n or sb.size != n:
        na = MissingSentinel(MissingReason.INVALID_INPUT, "deattenuated_corr requires >= 3 matched genes")
        return {
            "r_deattenuated": na,
            "r_deattenuated_ci95": None,
            "r_raw": na,
            "sign_concordance": na,
            "sign_p": na,
            "n_joint_sig": 0,
            "n_genes": int(n),
        }

    def _compute_r(xa: np.ndarray, s_a: np.ndarray, xb: np.ndarray, s_b: np.ndarray) -> MaybeFloat:
        if xa.size < 3:
            return MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "fewer than 3 genes in jackknife fold")
        va = float(np.var(xa, ddof=1) - np.mean(s_a ** 2))
        vb = float(np.var(xb, ddof=1) - np.mean(s_b ** 2))
        if va <= 1e-12 or vb <= 1e-12:
            return MissingSentinel(
                MissingReason.DEGENERATE_GEOMETRY,
                f"non-positive deattenuated variance (va={va:.3e}, vb={vb:.3e})",
            )
        cov_ab = float(np.cov(xa, xb, ddof=1)[0, 1])
        return float(cov_ab / np.sqrt(va * vb))

    r_raw: MaybeFloat
    if float(np.std(ba)) > 1e-12 and float(np.std(bb)) > 1e-12:
        r_raw = float(np.corrcoef(ba, bb)[0, 1])
    else:
        r_raw = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero variance in raw betas")

    r_deatt = _compute_r(ba, sa, bb, sb)

    # Block-jackknife 95% CI for r_deattenuated
    ci95: Optional[Tuple[float, float]] = None
    if not isinstance(r_deatt, MissingSentinel) and n >= 6:
        if block_ids is not None and len(block_ids) == n:
            uniq = list(dict.fromkeys(block_ids))
            groups = [np.array([i for i, b in enumerate(block_ids) if b == u], dtype=int) for u in uniq]
        else:
            k_blk = min(max(n_jackknife_blocks, 3), n // 2)
            groups = [arr for arr in np.array_split(np.arange(n), k_blk) if arr.size > 0]

        jk_vals: List[float] = []
        for g_idx in groups:
            mask = np.ones(n, dtype=bool)
            mask[g_idx] = False
            if int(np.sum(mask)) >= 3:
                rj = _compute_r(ba[mask], sa[mask], bb[mask], sb[mask])
                if not isinstance(rj, MissingSentinel) and np.isfinite(rj):
                    jk_vals.append(float(rj))
        if len(jk_vals) >= 3:
            m_jk = len(jk_vals)
            arr_jk = np.asarray(jk_vals, dtype=float)
            mean_jk = float(np.mean(arr_jk))
            se_jk = float(np.sqrt(((m_jk - 1.0) / m_jk) * np.sum((arr_jk - mean_jk) ** 2)))
            ci95 = (float(r_deatt - 1.96 * se_jk), float(r_deatt + 1.96 * se_jk))

    # Sign test on genes with |Z| >= 1.96 in both ancestries
    za = np.abs(ba / np.maximum(sa, 1e-12))
    zb = np.abs(bb / np.maximum(sb, 1e-12))
    sig_mask = (za >= 1.96) & (zb >= 1.96)
    n_sig = int(np.sum(sig_mask))
    sign_conc: MaybeFloat
    sign_p: MaybeFloat
    if n_sig >= 1:
        n_conc = int(np.sum(np.sign(ba[sig_mask]) == np.sign(bb[sig_mask])))
        sign_conc = float(n_conc / n_sig)
        sign_p = float(binomtest(n_conc, n_sig, p=0.5, alternative="greater").pvalue)
    else:
        sign_conc = MissingSentinel(MissingReason.NOT_EVALUATED, "no jointly significant genes (|Z|>=1.96)")
        sign_p = MissingSentinel(MissingReason.NOT_EVALUATED, "no jointly significant genes (|Z|>=1.96)")

    return {
        "r_deattenuated": r_deatt,
        "r_deattenuated_ci95": ci95,
        "r_raw": r_raw,
        "sign_concordance": sign_conc,
        "sign_p": sign_p,
        "n_joint_sig": n_sig,
        "n_genes": int(n),
    }


def signed_log_bm_concordance(
    prof_a: np.ndarray,
    prof_b: np.ndarray,
) -> Dict[str, Any]:
    """D3 fix: Sign-sensitive 2-ancestry geometric-mean concordance & directional ballisticity.

    Unlike the v1.0.0 sign-blind L2 norm (which mapped u and -u to 0.0 contraction),
    signed_overlap = sum(sign(ua_i * ub_i) * sqrt(|ua_i * ub_i|)) in [-1, 1]:
      - Identical unit vectors: signed_overlap = +1.0, log_bm_contraction = 0.0
      - Orthogonal unit vectors: signed_overlap = 0.0, log_bm_contraction = 1.0
      - Opposite unit vectors (u vs -u): signed_overlap = -1.0, log_bm_contraction = 1.0
    """
    a = np.asarray(prof_a, dtype=float)
    b = np.asarray(prof_b, dtype=float)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12 or a.size != b.size:
        na_s = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "zero-norm or mismatched ancestry profile")
        return {
            "log_bm_contraction": na_s,
            "signed_overlap": na_s,
            "ballistic_alignment": na_s,
            "cosine_similarity": na_s,
        }
    ua, ub = a / na, b / nb
    # L1-normalize |a|, |b| so sum(sqrt(p_i * q_i)) is a true Bhattacharyya coefficient in [-1, 1]
    pa = np.abs(a) / float(np.sum(np.abs(a)))
    pb = np.abs(b) / float(np.sum(np.abs(b)))
    prod_sign = np.sign(a) * np.sign(b)
    signed_overlap = float(np.sum(prod_sign * np.sqrt(pa * pb)))
    signed_overlap = float(np.clip(signed_overlap, -1.0, 1.0))
    # Contraction = 0 for identical, 1 for orthogonal or opposite
    contraction = float(np.clip(1.0 - max(0.0, signed_overlap), 0.0, 1.0))
    cos_sim = float(np.clip(np.dot(ua, ub), -1.0, 1.0))

    energy = np.abs(ua) + np.abs(ub)
    top_mask = energy >= float(np.median(energy))
    ballistic = float(np.mean(np.sign(ua[top_mask]) == np.sign(ub[top_mask]))) if np.any(top_mask) else 0.0
    return {
        "log_bm_contraction": contraction,
        "signed_overlap": signed_overlap,
        "ballistic_alignment": ballistic,
        "cosine_similarity": cos_sim,
    }


# Backward-compatible alias
log_brunn_minkowski_2anc = signed_log_bm_concordance


def _same_orthant(u: np.ndarray, v: np.ndarray, tol: float = 1e-12) -> bool:
    return bool(np.all((u * v) >= -tol))


def cat0_orthant_distance(u: np.ndarray, v: np.ndarray) -> float:
    if _same_orthant(u, v):
        return float(np.linalg.norm(u - v))
    return float(np.linalg.norm(u) + np.linalg.norm(v))


def cat0_geodesic_interpolate(u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
    t = float(np.clip(t, 0.0, 1.0))
    if _same_orthant(u, v):
        return (1.0 - t) * u + t * v
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    d_tot = nu + nv
    if d_tot < 1e-15:
        return np.zeros_like(u)
    s = t * d_tot
    if s <= nu:
        return u * (1.0 - s / max(nu, 1e-15))
    return v * ((s - nu) / max(nv, 1e-15))


def sturm_frechet_mean(profiles: List[np.ndarray], n_sweeps: int = 20, tol: float = 1e-5) -> np.ndarray:
    m = profiles[0].copy()
    k_step = 1
    for _ in range(n_sweeps):
        m_prev = m.copy()
        for p in profiles:
            k_step += 1
            m = cat0_geodesic_interpolate(m, p, 1.0 / k_step)
        if cat0_orthant_distance(m, m_prev) < tol:
            break
    return m


@dataclass
class CrossAncestryResult:
    """Output of Stage 5 cross-ancestry concordance & experimental CAT(0) diagnostic."""

    status: str  # "OK", "TWO_ANCESTRY_SIGNED_LOG_BM", "DEGENERATE_IDENTICAL", "DEGENERATE_ORTHANT_WEDGE", "INSUFFICIENT_PROFILES"
    n_ancestries: int
    kappa_anc_mean: MaybeFloat
    kappa_anc_ci95: Optional[Tuple[float, float]]
    max_cn_residual: MaybeFloat
    mean_frechet_distance: MaybeFloat
    two_ancestry_log_bm: Optional[Dict[str, Any]]
    deattenuated_pairs: Dict[str, Dict[str, Any]]
    same_orthant_flat: bool
    rubric: DocumentaryRubric

    @property
    def bootstrap_dispersion(self) -> MaybeFloat:
        return self.mean_frechet_distance

    @property
    def is_eur_ld_flat(self) -> bool:
        return self.same_orthant_flat


CAT0CurvatureResult = CrossAncestryResult


class CAT0AncestryCurvature:
    """Stage 5 cross-ancestry analyzer (primary: deattenuated corr + signed 2-anc Log-BM; experimental: symmetric CAT(0))."""

    @staticmethod
    def _cn_kappa_triple(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> Tuple[float, float]:
        m = cat0_geodesic_interpolate(y, z, 0.5)
        d_xm2 = cat0_orthant_distance(x, m) ** 2
        d_xy2 = cat0_orthant_distance(x, y) ** 2
        d_xz2 = cat0_orthant_distance(x, z) ** 2
        d_yz2 = cat0_orthant_distance(y, z) ** 2
        rhs = 0.5 * d_xy2 + 0.5 * d_xz2 - 0.25 * d_yz2
        raw_res = d_xm2 - rhs  # <= 0 for CAT(0)
        if rhs <= 1e-12:
            return 0.0, float(raw_res)
        kappa = float(max(0.0, (rhs - d_xm2) / rhs))
        return kappa, float(raw_res)

    def compute_kappa_anc(
        self,
        ancestry_profiles: Dict[str, np.ndarray],
        ancestry_ses: Optional[Dict[str, np.ndarray]] = None,
        n_boot: int = 100,
        seed: int = 2026,
        normalize_profiles: bool = True,
    ) -> CrossAncestryResult:
        """Compute primary deattenuated correlation, signed 2-ancestry Log-BM, and experimental CAT(0)."""
        keys = sorted(ancestry_profiles.keys())
        K = len(keys)
        if K < 2:
            na = MissingSentinel(MissingReason.NOT_EVALUATED, f"K={K} < 2 ancestries")
            return CrossAncestryResult(
                status="INSUFFICIENT_PROFILES",
                n_ancestries=K,
                kappa_anc_mean=na,
                kappa_anc_ci95=None,
                max_cn_residual=na,
                mean_frechet_distance=na,
                two_ancestry_log_bm=None,
                deattenuated_pairs={},
                same_orthant_flat=True,
                rubric=DocumentaryRubric(
                    claim_scope="Stage 5 cross-ancestry concordance",
                    assumptions="Requires >= 2 ancestry profiles.",
                    failure_mode="INSUFFICIENT_PROFILES: emits MissingSentinel.",
                    evidence_tier="DIAGNOSTIC_ONLY",
                ),
            )

        raw_vecs = [np.asarray(ancestry_profiles[k], dtype=float) for k in keys]
        deatt: Dict[str, Dict[str, Any]] = {}
        if ancestry_ses:
            for i in range(K):
                for j in range(i + 1, K):
                    ka, kb = keys[i], keys[j]
                    if ka in ancestry_ses and kb in ancestry_ses:
                        deatt[f"{ka}_vs_{kb}"] = deattenuated_corr(
                            raw_vecs[i], np.asarray(ancestry_ses[ka], dtype=float),
                            raw_vecs[j], np.asarray(ancestry_ses[kb], dtype=float),
                        )

        vecs = []
        for v in raw_vecs:
            nv = float(np.linalg.norm(v))
            vecs.append(v / nv if (normalize_profiles and nv > 1e-12) else v.copy())

        log_bm = signed_log_bm_concordance(vecs[0], vecs[1])

        if K == 2:
            na_cat = MissingSentinel(MissingReason.NOT_EVALUATED, "CAT(0) triple curvature requires K >= 3")
            return CrossAncestryResult(
                status="TWO_ANCESTRY_SIGNED_LOG_BM",
                n_ancestries=2,
                kappa_anc_mean=na_cat,
                kappa_anc_ci95=None,
                max_cn_residual=na_cat,
                mean_frechet_distance=float(cat0_orthant_distance(vecs[0], vecs[1]) / 2.0),
                two_ancestry_log_bm=log_bm,
                deattenuated_pairs=deatt,
                same_orthant_flat=_same_orthant(vecs[0], vecs[1]),
                rubric=DocumentaryRubric(
                    claim_scope="2-ancestry signed Log-BM concordance & deattenuated correlation",
                    assumptions="Matched gene ordering; unit-norm profiles for Log-BM.",
                    failure_mode="Diagnostic only; does not prove shared causal variants.",
                    evidence_tier="DIAGNOSTIC_ONLY",
                ),
            )

        # Check identical profiles (degenerate)
        max_pair_diff = max(float(np.linalg.norm(vecs[i] - vecs[j])) for i in range(K) for j in range(i + 1, K))
        if max_pair_diff < 1e-10:
            na_deg = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "identical normalized profiles")
            return CrossAncestryResult(
                status="DEGENERATE_IDENTICAL",
                n_ancestries=K,
                kappa_anc_mean=na_deg,
                kappa_anc_ci95=None,
                max_cn_residual=na_deg,
                mean_frechet_distance=0.0,
                two_ancestry_log_bm=log_bm,
                deattenuated_pairs=deatt,
                same_orthant_flat=True,
                rubric=DocumentaryRubric(
                    claim_scope="Experimental CAT(0) orthant-cone diagnostic",
                    assumptions="Distinct non-zero profiles across >= 3 ancestries.",
                    failure_mode="DEGENERATE_IDENTICAL: zero geodesic diameter.",
                    evidence_tier="EXPERIMENTAL_DIAGNOSTIC",
                ),
            )

        # D1 guard: Detect degenerate distinct-orthant unit-vector wedge where ALL pairwise
        # distances equal ||u|| + ||v|| (= 2.0 for unit vectors), forcing kappa_anc == 2/3 identically.
        if normalize_profiles:
            pair_dists = [
                cat0_orthant_distance(vecs[i], vecs[j])
                for i in range(K)
                for j in range(i + 1, K)
            ]
            if all(abs(d - 2.0) < 1e-9 for d in pair_dists):
                na_wedge = MissingSentinel(
                    MissingReason.DEGENERATE_GEOMETRY,
                    "all pairwise orthant distances equal 2.0 (distinct-orthant unit wedge -> trivial kappa=2/3)",
                )
                return CrossAncestryResult(
                    status="DEGENERATE_ORTHANT_WEDGE",
                    n_ancestries=K,
                    kappa_anc_mean=na_wedge,
                    kappa_anc_ci95=None,
                    max_cn_residual=na_wedge,
                    mean_frechet_distance=1.0,
                    two_ancestry_log_bm=log_bm,
                    deattenuated_pairs=deatt,
                    same_orthant_flat=False,
                    rubric=DocumentaryRubric(
                        claim_scope="Experimental CAT(0) orthant-cone diagnostic",
                        assumptions="Requires at least one pair sharing an orthant to avoid trivial 2/3 wedge.",
                        failure_mode="DEGENERATE_ORTHANT_WEDGE: distinct-orthant unit vectors collapse kappa to 2/3.",
                        evidence_tier="EXPERIMENTAL_DIAGNOSTIC",
                    ),
                )

        # Symmetric experimental CAT(0): average over all distinct ordered triples (r, i, j)
        kappas: List[float] = []
        residuals: List[float] = []
        for r in range(K):
            for i in range(K):
                for j in range(i + 1, K):
                    if i == r or j == r:
                        continue
                    kp, res = self._cn_kappa_triple(vecs[r], vecs[i], vecs[j])
                    kappas.append(kp)
                    residuals.append(res)

        kappa_mean = float(np.mean(kappas)) if kappas else 0.0
        max_cn_res = float(np.max(residuals)) if residuals else 0.0
        f_mean = sturm_frechet_mean(vecs)
        mean_f_dist = float(np.mean([cat0_orthant_distance(v, f_mean) for v in vecs]))
        same_orth = all(_same_orthant(vecs[0], v) for v in vecs[1:])

        ci95: Optional[Tuple[float, float]] = None
        if n_boot > 0 and vecs[0].size >= 2:
            rng = np.random.default_rng(seed)
            d = vecs[0].size
            boot_vals = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                cols = rng.integers(0, d, size=d)
                b_vecs = []
                for v in raw_vecs:
                    vb = v[cols]
                    nvb = float(np.linalg.norm(vb))
                    b_vecs.append(vb / nvb if (normalize_profiles and nvb > 1e-12) else vb)
                bk = []
                for r in range(K):
                    for i in range(K):
                        for j in range(i + 1, K):
                            if i == r or j == r:
                                continue
                            kp_b, _ = self._cn_kappa_triple(b_vecs[r], b_vecs[i], b_vecs[j])
                            bk.append(kp_b)
                boot_vals[b] = float(np.mean(bk)) if bk else 0.0
            ci95 = (float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5)))

        return CrossAncestryResult(
            status="OK",
            n_ancestries=K,
            kappa_anc_mean=kappa_mean,
            kappa_anc_ci95=ci95,
            max_cn_residual=max_cn_res,
            mean_frechet_distance=mean_f_dist,
            two_ancestry_log_bm=log_bm,
            deattenuated_pairs=deatt,
            same_orthant_flat=same_orth,
            rubric=DocumentaryRubric(
                claim_scope="Experimental symmetric CAT(0) orthant-cone diagnostic",
                assumptions="Unit-norm profiles across >= 3 ancestries; non-degenerate orthant geometry.",
                failure_mode="Experimental geometric diagnostic only; never a causal test or ledger gate.",
                evidence_tier="EXPERIMENTAL_DIAGNOSTIC",
            ),
        )
