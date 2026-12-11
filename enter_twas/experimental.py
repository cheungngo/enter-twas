"""Quarantined experimental diagnostics for Enter-TWAS (ADR-005).

BHV CAT(0) curvature and TAP spin-glass jamming diagnostics are strictly descriptive
and MUST NOT gate any evidentiary or promotion decision (`BAR_INCREMENT = 0`).
"""

from __future__ import annotations

import warnings
from typing import Any

from ._compat import (
    ExperimentalWarning,
    cat0_excess_contraction,
    glassy_ld_jamming_diagnostic,
    holevo_coloc_capacity_diagnostic,
)

from .cat0 import (
    CAT0AncestryCurvature as _CAT0AncestryCurvature,
    CAT0CurvatureResult,
    cat0_geodesic_interpolate as _cat0_geodesic_interpolate,
    cat0_orthant_distance as _cat0_orthant_distance,
    log_brunn_minkowski_2anc as _log_brunn_minkowski_2anc,
    signed_log_bm_concordance as _signed_log_bm_concordance,
    sturm_frechet_mean as _sturm_frechet_mean,
)


def _warn(name: str) -> None:
    warnings.warn(
        f"{name} is EXPERIMENTAL (quarantined per ADR-005) and must not gate decisions.",
        ExperimentalWarning,
        stacklevel=3,
    )


class CAT0AncestryCurvature(_CAT0AncestryCurvature):
    """Quarantined CAT(0) cross-ancestry curvature diagnostic (emits ExperimentalWarning)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        _warn("CAT0AncestryCurvature")
        super().__init__(*args, **kwargs)


def cat0_geodesic_interpolate(*args: Any, **kwargs: Any) -> Any:
    _warn("cat0_geodesic_interpolate")
    return _cat0_geodesic_interpolate(*args, **kwargs)


def cat0_orthant_distance(*args: Any, **kwargs: Any) -> Any:
    _warn("cat0_orthant_distance")
    return _cat0_orthant_distance(*args, **kwargs)


def sturm_frechet_mean(*args: Any, **kwargs: Any) -> Any:
    _warn("sturm_frechet_mean")
    return _sturm_frechet_mean(*args, **kwargs)


def log_brunn_minkowski_2anc(*args: Any, **kwargs: Any) -> Any:
    _warn("log_brunn_minkowski_2anc")
    return _log_brunn_minkowski_2anc(*args, **kwargs)


def signed_log_bm_concordance(*args: Any, **kwargs: Any) -> Any:
    _warn("signed_log_bm_concordance")
    return _signed_log_bm_concordance(*args, **kwargs)


__all__ = [
    "ExperimentalWarning",
    "CAT0AncestryCurvature",
    "CAT0CurvatureResult",
    "cat0_excess_contraction",
    "cat0_geodesic_interpolate",
    "cat0_orthant_distance",
    "glassy_ld_jamming_diagnostic",
    "holevo_coloc_capacity_diagnostic",
    "log_brunn_minkowski_2anc",
    "signed_log_bm_concordance",
    "sturm_frechet_mean",
]
