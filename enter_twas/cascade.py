"""Stage 3: Multi-Omic Backward Cascade, Biological Expected Signs, and REML+HKSJ Pooling (v1.1.0).

Upgrades for v1.1.0:
  - S4: Checks variant/allele harmonization across TypedEffect layers when supplied;
        uses deterministic LAYER_ORDER fallback when primary_cone is omitted; declares
        expected biological cross-layer sign pairs (e.g. mQTL -> eQTL = -1, eQTL -> pQTL = +1)
        so expected opposite signs are NOT falsely flagged as discordance; uses exact 2^k
        sign-flip enumeration for k <= 10 layers reporting min_attainable_p = 1 / 2^k;
        renames holonomy_curl cleanly to layer_spread.
  - S5: audit_and_pool_effects raises ValueError on cross-gene or cross-modality pooling,
        NEVER computes Cochran Q / I^2 across quarantined incompatible cones or n < 2,
        and uses REML + Hartung-Knapp-Sidik-Jonkman (HKSJ) without pre-test p_het switching.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm, t as student_t

from .ld_audit import cauchy_acat
from .types import (
    BiologicalCone,
    DocumentaryRubric,
    MaybeFloat,
    MissingReason,
    MissingSentinel,
    TypedEffect,
    is_missing,
)

# Expected biological sign direction relative to eQTL (+1 concordant, -1 typically inverse, 0 ambiguous)
EXPECTED_LAYER_SIGN_VS_EQTL: Dict[str, int] = {
    "eqtl": +1,
    "pqtl": +1,
    "caqtl": +1,
    "haqtl": +1,
    "mqtl": -1,  # promoter methylation typically represses expression
    "sqtl": 0,   # isoform-dependent
}


@dataclass
class PooledConeResult:
    pooled_beta: MaybeFloat
    pooled_se: MaybeFloat
    pooled_p: MaybeFloat
    cochran_q: MaybeFloat
    i_squared: MaybeFloat
    tau_sq_reml: MaybeFloat
    delta_cancel: MaybeFloat
    quarantined: bool
    quarantined_pairs: List[Tuple[str, str]]
    n_valid: int
    n_total: int
    coverage: float
    method: str


@dataclass
class CascadeResult:
    gene_id: str
    primary_cone: BiologicalCone
    cascade_score: MaybeFloat
    cascade_perm_p: MaybeFloat
    min_attainable_p: MaybeFloat
    layer_weights: Dict[str, float]
    retained_layers: List[str]
    quarantined_layers: List[str]
    primary_cone_discordance: bool
    unexpected_sign_discordance: bool
    quarantined_pairs: List[Tuple[str, str]]
    signed_layer_concordance: MaybeFloat
    layer_spread: MaybeFloat
    isoform_acat_p: MaybeFloat
    isoform_sign_switch: bool
    rubric: DocumentaryRubric = field(
        default_factory=lambda: DocumentaryRubric(
            claim_scope="Multi-omic backward cascade & monotone per-layer cone audit (Stage 3)",
            assumptions="Variant/allele-harmonized TypedEffects; expected cross-layer biology (mQTL->eQTL = -1)",
            failure_mode="Unharmonized alleles or cross-tissue sign reversals",
            evidence_tier="STAGE_3_CASCADE",
        )
    )


def _reml_tau_sq(betas: np.ndarray, vi: np.ndarray) -> float:
    """Restricted Maximum Likelihood (REML) estimator for between-study variance tau^2."""
    k = len(betas)
    if k < 2:
        return 0.0

    def _neg_reml_ll(tau2: float) -> float:
        w = 1.0 / (vi + tau2)
        sw = float(np.sum(w))
        mu = float(np.sum(w * betas) / sw)
        rss = float(np.sum(w * ((betas - mu) ** 2)))
        return 0.5 * (float(np.sum(np.log(vi + tau2))) + float(np.log(sw)) + rss)

    upper = max(float(np.var(betas)) * 10.0, float(np.max(vi)) * 10.0, 1.0)
    res = minimize_scalar(_neg_reml_ll, bounds=(0.0, upper), method="bounded")
    if res.success:
        return float(max(res.x, 0.0))
    # Fallback to DerSimonian-Laird moment estimator if bounded optimizer fails to converge
    w0 = 1.0 / np.maximum(vi, 1e-12)
    sw0 = float(np.sum(w0))
    mu0 = float(np.sum(w0 * betas) / sw0)
    q_stat = float(np.sum(w0 * ((betas - mu0) ** 2)))
    c_denom = sw0 - float(np.sum(w0 ** 2)) / sw0
    return float(max(0.0, (q_stat - (k - 1)) / max(c_denom, 1e-12)))


def _check_allele_alignment(e1: TypedEffect, e2: TypedEffect) -> Optional[float]:
    """Return +1.0 if alleles match, -1.0 if swapped, None if unharmonized/incompatible."""
    if not (e1.effect_allele and e1.other_allele and e2.effect_allele and e2.other_allele):
        return 1.0  # caller did not supply alleles; assume pre-harmonized
    if e1.variant_id and e2.variant_id and e1.variant_id != e2.variant_id:
        return None
    a1, a2 = e1.effect_allele.upper(), e1.other_allele.upper()
    b1, b2 = e2.effect_allele.upper(), e2.other_allele.upper()
    if a1 == b1 and a2 == b2:
        return 1.0
    if a1 == b2 and a2 == b1:
        return -1.0
    return None


class BackwardIntertwinerCascade:
    """Monotone per-layer cone audit, expected-sign cascade, and REML+HKSJ pooling."""

    LAYER_ORDER: Tuple[str, ...] = ("eQTL", "pQTL", "sQTL", "caQTL", "mQTL", "haQTL")

    @staticmethod
    def audit_and_pool_effects(
        effects: Sequence[TypedEffect],
        require_same_modality: bool = True,
    ) -> PooledConeResult:
        """Pool TypedEffects within a single gene & compatible cone using REML + HKSJ (S5).

        Fixes (S5):
          - Raises ValueError if effects span multiple gene_ids.
          - Refuses pooling across incompatible cones or (by default) differing modalities/units.
          - NEVER computes Cochran Q or I^2 across quarantined cones or when n_valid < 2.
          - Uses REML + HKSJ uniformly (no pre-test p_het < 0.05 switching).
        """
        n_total = len(effects)
        if n_total == 0:
            return PooledConeResult(
                pooled_beta=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no effects"),
                pooled_se=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "no effects"),
                pooled_p=MissingSentinel(MissingReason.NOT_EVALUATED, "no effects"),
                cochran_q=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                i_squared=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                tau_sq_reml=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                delta_cancel=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                quarantined=False,
                quarantined_pairs=[],
                n_valid=0,
                n_total=0,
                coverage=0.0,
                method="EMPTY",
            )

        genes = {e.gene_id for e in effects}
        if len(genes) > 1:
            raise ValueError(f"Cross-gene pooling forbidden: received effects for multiple genes {sorted(genes)}")

        valid: List[TypedEffect] = [e for e in effects if not is_missing(e.beta) and not is_missing(e.se) and float(e.se) > 0]
        n_valid = len(valid)
        cov = float(n_valid / n_total)
        if n_valid == 0:
            return PooledConeResult(
                pooled_beta=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "all effects missing"),
                pooled_se=MissingSentinel(MissingReason.MISSING_INSTRUMENT, "all effects missing"),
                pooled_p=MissingSentinel(MissingReason.NOT_EVALUATED, "all effects missing"),
                cochran_q=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                i_squared=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                tau_sq_reml=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                delta_cancel=MissingSentinel(MissingReason.NOT_EVALUATED, "n < 2"),
                quarantined=False,
                quarantined_pairs=[],
                n_valid=0,
                n_total=n_total,
                coverage=0.0,
                method="ALL_MISSING",
            )

        # Check cone compatibility & cross-cone sign flips BEFORE computing Q/I^2
        q_pairs: List[Tuple[str, str]] = []
        for i in range(n_valid):
            for j in range(i + 1, n_valid):
                ci, cj = valid[i].cone, valid[j].cone
                compat = ci.compatible_with(cj, allow_modality_bridge=not require_same_modality)
                if not compat:
                    q_pairs.append((ci.canonical_key, cj.canonical_key))

        if q_pairs:
            # S5: Do NOT compute Q or I^2 across quarantined incompatible cones!
            return PooledConeResult(
                pooled_beta=MissingSentinel(MissingReason.CONE_DISCORDANCE, "incompatible biological cones quarantined"),
                pooled_se=MissingSentinel(MissingReason.CONE_DISCORDANCE, "incompatible biological cones quarantined"),
                pooled_p=MissingSentinel(MissingReason.CONE_DISCORDANCE, "incompatible biological cones quarantined"),
                cochran_q=MissingSentinel(MissingReason.CONE_DISCORDANCE, "omitted across quarantined cones"),
                i_squared=MissingSentinel(MissingReason.CONE_DISCORDANCE, "omitted across quarantined cones"),
                tau_sq_reml=MissingSentinel(MissingReason.CONE_DISCORDANCE, "omitted across quarantined cones"),
                delta_cancel=MissingSentinel(MissingReason.CONE_DISCORDANCE, "omitted across quarantined cones"),
                quarantined=True,
                quarantined_pairs=q_pairs,
                n_valid=n_valid,
                n_total=n_total,
                coverage=cov,
                method="QUARANTINED_INCOMPATIBLE_CONES",
            )

        if n_valid == 1:
            b0 = float(valid[0].beta)
            s0 = float(valid[0].se)
            p0 = float(2.0 * norm.sf(abs(b0 / s0)))
            return PooledConeResult(
                pooled_beta=b0,
                pooled_se=s0,
                pooled_p=p0,
                cochran_q=MissingSentinel(MissingReason.NOT_EVALUATED, "n_valid < 2"),
                i_squared=MissingSentinel(MissingReason.NOT_EVALUATED, "n_valid < 2"),
                tau_sq_reml=MissingSentinel(MissingReason.NOT_EVALUATED, "n_valid < 2"),
                delta_cancel=MissingSentinel(MissingReason.NOT_EVALUATED, "n_valid < 2"),
                quarantined=False,
                quarantined_pairs=[],
                n_valid=1,
                n_total=n_total,
                coverage=cov,
                method="SINGLE_EFFECT",
            )

        betas = np.array([float(e.beta) for e in valid], dtype=float)
        ses = np.array([float(e.se) for e in valid], dtype=float)
        vi = ses ** 2

        # Fixed-effect Q & I^2 (valid since all cones are compatible and n_valid >= 2)
        w_fe = 1.0 / vi
        mu_fe = float(np.sum(w_fe * betas) / np.sum(w_fe))
        q_stat = float(np.sum(w_fe * ((betas - mu_fe) ** 2)))
        df = n_valid - 1
        i2 = float(max(0.0, (q_stat - df) / max(q_stat, 1e-12))) if q_stat > 0.0 else 0.0

        # REML + Hartung-Knapp-Sidik-Jonkman (HKSJ) variance (no pre-test p_het switch)
        tau2 = _reml_tau_sq(betas, vi)
        w_re = 1.0 / (vi + tau2)
        sw_re = float(np.sum(w_re))
        mu_re = float(np.sum(w_re * betas) / sw_re)
        q_re = float(np.sum(w_re * ((betas - mu_re) ** 2)))
        hksj_scale = max(q_re / df, 1.0)
        se_hksj = float(np.sqrt(hksj_scale / sw_re))
        p_hksj = float(2.0 * student_t.sf(abs(mu_re / max(se_hksj, 1e-12)), df=df))

        abs_sum = float(np.sum(np.abs(w_re * betas)))
        net_sum = abs(float(np.sum(w_re * betas)))
        delta_cancel = float(1.0 - net_sum / max(abs_sum, 1e-12))

        return PooledConeResult(
            pooled_beta=mu_re,
            pooled_se=se_hksj,
            pooled_p=p_hksj,
            cochran_q=q_stat,
            i_squared=i2,
            tau_sq_reml=tau2,
            delta_cancel=delta_cancel,
            quarantined=False,
            quarantined_pairs=[],
            n_valid=n_valid,
            n_total=n_total,
            coverage=cov,
            method="REML_HKSJ",
        )

    @staticmethod
    def isoform_acat(isoform_effects: Sequence[TypedEffect]) -> Tuple[MaybeFloat, bool]:
        """Isoform-level ACAT p-value and sign-switch flag."""
        valid = [e for e in isoform_effects if not is_missing(e.pvalue) and not is_missing(e.beta)]
        if not valid:
            return MissingSentinel(MissingReason.NOT_EVALUATED, "no valid isoform effects"), False
        p_ac = cauchy_acat([float(e.pvalue) for e in valid])
        signs = {int(np.sign(float(e.beta))) for e in valid if abs(float(e.beta)) > 1e-12}
        return p_ac, bool(len(signs) > 1)

    def pull_backward(
        self,
        gene_id: str,
        layer_effects: Dict[str, TypedEffect],
        trait_z: float,
        primary_cone: Optional[BiologicalCone] = None,
        isoform_effects: Optional[Sequence[TypedEffect]] = None,
        expected_sign_map: Optional[Dict[str, int]] = None,
        n_perm: int = 200,
        seed: int = 2026,
    ) -> CascadeResult:
        """Monotone per-layer biological-cone cascade audit (S4).

        Deterministically selects primary_cone via LAYER_ORDER if omitted, quarantines
        incompatible peripheral tissue layers without demoting the primary cone, checks
        allele compatibility when alleles are provided, and uses biological expected
        layer signs (e.g. mQTL->eQTL = -1) before flagging unexpected discordance.
        """
        sign_map = dict(EXPECTED_LAYER_SIGN_VS_EQTL)
        if expected_sign_map:
            sign_map.update({k.lower(): int(v) for k, v in expected_sign_map.items()})

        # Deterministic ordering by LAYER_ORDER, then lexicographic
        order_rank = {name.lower(): idx for idx, name in enumerate(self.LAYER_ORDER)}
        ordered_keys = sorted(
            layer_effects.keys(),
            key=lambda k: (order_rank.get(k.split("_")[0].lower(), 999), k),
        )

        # Deterministic anchor selection if primary_cone is omitted
        if primary_cone is None:
            anchor = next((layer_effects[k].cone for k in ordered_keys if k in layer_effects), None)
            if anchor is None:
                anchor = BiologicalCone("unknown", "eQTL")
            primary_cone = anchor

        retained: List[str] = []
        quarantined: List[str] = []
        q_pairs: List[Tuple[str, str]] = []
        retained_z: List[Tuple[str, float, int]] = []  # (layer_key, allele-aligned z, expected_sign)

        anchor_eff: Optional[TypedEffect] = None
        for k in ordered_keys:
            eff = layer_effects[k]
            if not eff.cone.compatible_with(primary_cone, allow_modality_bridge=True):
                quarantined.append(k)
                q_pairs.append((primary_cone.canonical_key, eff.cone.canonical_key))
                continue
            z_e = eff.zscore
            if is_missing(z_e):
                continue
            if anchor_eff is None:
                anchor_eff = eff
                align_sign = 1.0
            else:
                al = _check_allele_alignment(anchor_eff, eff)
                if al is None:
                    quarantined.append(k)
                    q_pairs.append((f"{anchor_eff.variant_id}:{anchor_eff.effect_allele}/{anchor_eff.other_allele}",
                                    f"{eff.variant_id}:{eff.effect_allele}/{eff.other_allele}"))
                    continue
                align_sign = al
            mod = eff.cone.modality.strip().lower()
            exp_s = sign_map[mod] if mod in sign_map else 0
            retained.append(k)
            retained_z.append((k, float(z_e) * align_sign, exp_s))

        # Inverse-SE / precision weights across retained layers
        layer_w: Dict[str, float] = {}
        if retained_z:
            all_have_se = all(not is_missing(layer_effects[k].se) for k, _, _ in retained_z)
            if all_have_se:
                raw_w = [1.0 / max(float(layer_effects[k].se) ** 2, 1e-6) for k, _, _ in retained_z]
                w_arr = np.asarray(raw_w, dtype=float)
                w_arr = w_arr / max(float(np.sum(w_arr)), 1e-12)
            else:
                # Equal weighting when any retained layer lacks SE (no silent SE=1.0 imputation)
                w_arr = np.full(len(retained_z), 1.0 / len(retained_z), dtype=float)
            for (k, _, _), wi in zip(retained_z, w_arr):
                layer_w[k] = float(wi)

        # Signed cascade score & exact 2^k enumeration (for k <= 10)
        k_ret = len(retained_z)
        if k_ret == 0 or not np.isfinite(trait_z):
            c_score: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no retained layers")
            c_p: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no retained layers")
            min_p: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no retained layers")
            concordance: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no retained layers")
            l_spread: MaybeFloat = MissingSentinel(MissingReason.NOT_EVALUATED, "no retained layers")
            prim_disc = False
            unexp_disc = False
        else:
            # Align each retained layer's z by its expected biological sign relative to eQTL
            bio_z = np.array([z * (es if es != 0 else 1) for _, z, es in retained_z], dtype=float)
            w_vec = np.array([layer_w[k] for k, _, _ in retained_z], dtype=float)
            obs_score = float(np.dot(w_vec, bio_z) * np.sign(trait_z)) if abs(trait_z) > 1e-12 else float(np.dot(w_vec, bio_z))
            c_score = obs_score
            # Two-sided sign-flip test: both +signs and -signs attain |obs_score|, so min p = 2 / 2^k = 1 / 2^(k-1)
            min_p = float(min(1.0, 2.0 / (2 ** k_ret)))

            if k_ret <= 10:
                # Exact enumeration over all 2^k sign flips
                ge = 0
                for signs in itertools.product((-1.0, 1.0), repeat=k_ret):
                    s_val = float(np.dot(w_vec, bio_z * np.asarray(signs)))
                    if abs(s_val) >= abs(obs_score) - 1e-12:
                        ge += 1
                c_p = float(ge / (2 ** k_ret))
            else:
                rng = np.random.default_rng(seed)
                ge = 0
                for _ in range(n_perm):
                    flips = rng.choice([-1.0, 1.0], size=k_ret)
                    if abs(float(np.dot(w_vec, bio_z * flips))) >= abs(obs_score) - 1e-12:
                        ge += 1
                c_p = float((ge + 1) / (n_perm + 1))

            # Unexpected discordance: check only layers with non-zero expected biological sign
            dir_z = [z * es for _, z, es in retained_z if es != 0 and abs(z) > 1e-12]
            signs_dir = {int(np.sign(v)) for v in dir_z}
            unexp_disc = bool(len(signs_dir) > 1)
            prim_disc = unexp_disc  # primary-cone unexpected discordance (never triggered by quarantined peripheral tissues!)

            if abs(trait_z) <= 1e-12:
                concordance = MissingSentinel(MissingReason.DEGENERATE_GEOMETRY, "trait_z == 0")
            else:
                concordance = float(np.mean([1.0 if (v * trait_z > 0) else -1.0 for v in dir_z])) if dir_z else MissingSentinel(MissingReason.NOT_EVALUATED, "no directional layers")

            if k_ret >= 2:
                spreads = [abs(float(bio_z[i] - bio_z[i + 1])) for i in range(k_ret - 1)]
                l_spread = float(max(spreads))
            else:
                l_spread = MissingSentinel(MissingReason.NOT_EVALUATED, "single retained layer")

        iso_p, iso_sw = self.isoform_acat(isoform_effects or ())

        return CascadeResult(
            gene_id=gene_id,
            primary_cone=primary_cone,
            cascade_score=c_score,
            cascade_perm_p=c_p,
            min_attainable_p=min_p,
            layer_weights=layer_w,
            retained_layers=retained,
            quarantined_layers=quarantined,
            primary_cone_discordance=prim_disc,
            unexpected_sign_discordance=unexp_disc,
            quarantined_pairs=q_pairs,
            signed_layer_concordance=concordance,
            layer_spread=l_spread,
            isoform_acat_p=iso_p,
            isoform_sign_switch=iso_sw,
        )
