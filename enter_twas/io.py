"""Allele-harmonizing I/O, LD validation, PredictDB/FUSION weight loaders, and QC checks (v1.1.0).

Fixes implemented for v1.1.0:
  - I4: Removed 'MAF' from EAF aliases; refuses palindromic resolution without true EAF.
  - I5: Checks allele-set compatibility BEFORE palindromic EAF logic (rejects A/G vs A/T).
  - I6: Validates unique SNP IDs in ref_df and renames columns before merge (no suffix collision).
  - I7: Records n_nonfinite_dropped in df.attrs instead of silently dropping rows.
  - I8: Supports LD SNP manifest alignment, allele-sign flipping, symmetry, unit-diagonal, and PSD checks.
  - PredictDB (.db / .tsv) and FUSION (.tsv) pre-computed weight loaders.
"""

from __future__ import annotations

import math

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from .types import MissingReason, MissingSentinel, SentinelArray, is_missing

_COMPLEMENT: Dict[str, str] = {"A": "T", "T": "A", "C": "G", "G": "C"}
_PALINDROMIC_PAIRS = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


def _clean_allele(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def _complement_allele(a: str) -> str:
    return "".join(_COMPLEMENT.get(ch, "?") for ch in a)


def load_gwas_sumstats(path: str, sep: Optional[str] = None) -> pd.DataFrame:
    """Load GWAS or eQTL summary statistics preserving SNP, A1, A2, Z, BETA, SE, P, N, CHR, BP, EAF.

    Note (I4): 'MAF' is intentionally EXCLUDED from EAF aliases because MAF <= 0.5
    cannot distinguish effect-allele strand for palindromic SNPs.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Summary statistics file not found: {path}")
    df = pd.read_csv(p, sep=sep if sep is not None else ("," if p.suffix.lower() == ".csv" else "\t"))
    col_map = {c.strip().upper(): c for c in df.columns}

    def _pick(candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            if cand in col_map:
                return col_map[cand]
        return None

    snp_c = _pick(["SNP", "RSID", "VARIANT_ID", "ID", "MARKERNAME"])
    a1_c = _pick(["A1", "EFFECT_ALLELE", "EA", "ALT"])
    a2_c = _pick(["A2", "OTHER_ALLELE", "NEA", "REF"])
    z_c = _pick(["Z", "ZSCORE", "Z_SCORE", "TSTAT"])
    b_c = _pick(["BETA", "EFFECT", "B", "LOG_OR"])
    se_c = _pick(["SE", "STDERR", "SE_BETA"])
    p_c = _pick(["P", "PVAL", "P_VALUE", "PVALUE"])
    n_c = _pick(["N", "NEFF", "N_EFF", "OBS_CT"])
    eaf_c = _pick(["EAF", "FRQ", "FREQ", "A1_FREQ", "AF", "AF1"])  # I4: NO 'MAF'!
    chr_c = _pick(["CHR", "CHROM", "#CHROM"])
    bp_c = _pick(["BP", "POS", "POSITION"])

    if not (snp_c and a1_c and a2_c):
        raise ValueError(f"Missing required SNP/A1/A2 columns in {path}; found {list(df.columns)}")

    out = pd.DataFrame({
        "SNP": df[snp_c].astype(str).str.strip(),
        "A1": _clean_allele(df[a1_c]),
        "A2": _clean_allele(df[a2_c]),
    })

    if z_c is not None:
        out["Z"] = pd.to_numeric(df[z_c], errors="coerce")
    elif b_c is not None and se_c is not None:
        beta = pd.to_numeric(df[b_c], errors="coerce")
        se = pd.to_numeric(df[se_c], errors="coerce")
        out["BETA"] = beta
        out["SE"] = se
        out["Z"] = np.where(se > 0, beta / se, np.nan)
    elif p_c is not None and b_c is not None:
        pval = np.clip(pd.to_numeric(df[p_c], errors="coerce"), 1e-300, 1.0)
        beta = pd.to_numeric(df[b_c], errors="coerce")
        out["BETA"] = beta
        out["P"] = pval
        out["Z"] = np.sign(beta) * norm.isf(pval / 2.0)
    else:
        raise ValueError(f"Need Z, (BETA, SE), or (P, BETA) in {path}")

    if b_c is not None and "BETA" not in out:
        out["BETA"] = pd.to_numeric(df[b_c], errors="coerce")
    if se_c is not None and "SE" not in out:
        out["SE"] = pd.to_numeric(df[se_c], errors="coerce")
    if p_c is not None and "P" not in out:
        out["P"] = pd.to_numeric(df[p_c], errors="coerce")
    if n_c is not None:
        out["N"] = pd.to_numeric(df[n_c], errors="coerce")
    if eaf_c is not None:
        out["EAF"] = pd.to_numeric(df[eaf_c], errors="coerce")
    if chr_c is not None:
        out["CHR"] = df[chr_c]
    if bp_c is not None:
        out["BP"] = pd.to_numeric(df[bp_c], errors="coerce")

    n_before = len(out)
    finite_mask = np.isfinite(out["Z"].to_numpy(dtype=float))
    n_dropped = int(n_before - np.sum(finite_mask))
    out = out.loc[finite_mask].reset_index(drop=True)
    out.attrs["n_nonfinite_dropped"] = n_dropped
    out.attrs["source_path"] = str(p)
    return out


def harmonize_alleles(
    ref_df: pd.DataFrame,
    query_df: pd.DataFrame,
    value_col: str = "Z",
    resolve_palindromic_eaf: bool = False,
    eaf_ambig_low: float = 0.42,
    eaf_ambig_high: float = 0.58,
) -> Tuple[SentinelArray, Dict[str, int]]:
    """Vectorized allele harmonization of query_df onto ref_df SNP order and allele coding.

    Fixes (I5, I6):
      - Validates ref_df has unique SNP IDs (raises ValueError on duplicates).
      - Renames query value column internally so it never collides with ref_df columns.
      - Checks allele-set compatibility BEFORE any palindromic EAF logic (A/G vs A/T is rejected).
      - Tags palindromic drops with MissingReason.PALINDROMIC_DROPPED.
    """
    for req in ("SNP", "A1", "A2"):
        if req not in ref_df.columns or req not in query_df.columns:
            raise ValueError(f"Both ref_df and query_df must contain column '{req}'.")
    if value_col not in query_df.columns:
        raise ValueError(f"query_df missing value_col '{value_col}'.")
    if ref_df["SNP"].duplicated().any():
        raise ValueError("ref_df contains duplicate SNP IDs; deduplicate before harmonization.")

    ref_work = pd.DataFrame({
        "SNP": ref_df["SNP"].astype(str).str.strip(),
        "R_A1": _clean_allele(ref_df["A1"]),
        "R_A2": _clean_allele(ref_df["A2"]),
        "_row_order": np.arange(len(ref_df), dtype=int),
    })
    if "EAF" in ref_df.columns:
        ref_work["R_EAF"] = pd.to_numeric(ref_df["EAF"], errors="coerce")

    q_dedup = query_df.drop_duplicates(subset=["SNP"], keep="first")
    q_work = pd.DataFrame({
        "SNP": q_dedup["SNP"].astype(str).str.strip(),
        "Q_A1": _clean_allele(q_dedup["A1"]),
        "Q_A2": _clean_allele(q_dedup["A2"]),
        "Q_VAL_TMP": pd.to_numeric(q_dedup[value_col], errors="coerce"),
    })
    if "EAF" in q_dedup.columns:
        q_work["Q_EAF"] = pd.to_numeric(q_dedup["EAF"], errors="coerce")

    merged = ref_work.merge(q_work, on="SNP", how="left").sort_values("_row_order")

    items: List[Any] = []
    report = {
        "matched": 0,
        "flipped": 0,
        "ambiguous_dropped": 0,
        "incompatible_dropped": 0,
        "missing": 0,
    }

    has_eaf = ("R_EAF" in merged.columns) and ("Q_EAF" in merged.columns)
    for row in merged.itertuples(index=False):
        val = getattr(row, "Q_VAL_TMP")
        qa1 = getattr(row, "Q_A1")
        qa2 = getattr(row, "Q_A2")
        if pd.isna(qa1) or pd.isna(qa2) or pd.isna(val) or not np.isfinite(float(val)):
            report["missing"] += 1
            items.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{row.SNP}: missing in query"))
            continue

        ra1, ra2 = str(row.R_A1), str(row.R_A2)
        qa1_s, qa2_s = str(qa1), str(qa2)
        v_f = float(val)

        # I5: Check allele-set compatibility FIRST (exact or complement pair)
        c_qa1, c_qa2 = _complement_allele(qa1_s), _complement_allele(qa2_s)
        same_pair = (qa1_s == ra1 and qa2_s == ra2) or (qa1_s == ra2 and qa2_s == ra1)
        comp_pair = (c_qa1 == ra1 and c_qa2 == ra2) or (c_qa1 == ra2 and c_qa2 == ra1)
        if not (same_pair or comp_pair):
            report["incompatible_dropped"] += 1
            items.append(
                MissingSentinel(
                    MissingReason.INVALID_INPUT,
                    f"{row.SNP}: incompatible alleles query=({qa1_s}/{qa2_s}) vs ref=({ra1}/{ra2})",
                )
            )
            continue

        is_pal = (ra1, ra2) in _PALINDROMIC_PAIRS
        if is_pal:
            if resolve_palindromic_eaf and has_eaf:
                reaf = getattr(row, "R_EAF")
                qeaf = getattr(row, "Q_EAF")
                if (
                    pd.notna(reaf)
                    and pd.notna(qeaf)
                    and not (eaf_ambig_low <= float(reaf) <= eaf_ambig_high)
                    and not (eaf_ambig_low <= float(qeaf) <= eaf_ambig_high)
                ):
                    same_side = (float(reaf) < 0.5) == (float(qeaf) < 0.5)
                    if same_side:
                        report["matched"] += 1
                        items.append(v_f)
                    else:
                        report["flipped"] += 1
                        items.append(-v_f)
                    continue
            report["ambiguous_dropped"] += 1
            items.append(
                MissingSentinel(
                    MissingReason.PALINDROMIC_DROPPED,
                    f"{row.SNP}: palindromic ({ra1}/{ra2}) dropped",
                )
            )
            continue

        # Non-palindromic match or flip
        if (qa1_s == ra1 and qa2_s == ra2) or (c_qa1 == ra1 and c_qa2 == ra2):
            report["matched"] += 1
            items.append(v_f)
        else:
            report["flipped"] += 1
            items.append(-v_f)

    return SentinelArray(items), report


def harmonize_weights(
    ref_df: pd.DataFrame,
    weights_df: pd.DataFrame,
    weight_col: str = "WEIGHT",
    resolve_palindromic_eaf: bool = False,
) -> Tuple[SentinelArray, Dict[str, int]]:
    """Allele-harmonize pre-computed cis-eQTL weights onto ref_df."""
    return harmonize_alleles(
        ref_df, weights_df, value_col=weight_col, resolve_palindromic_eaf=resolve_palindromic_eaf
    )


def load_predictdb_weights(path: str, gene_ids: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Load PredictDB cis-eQTL weights from SQLite (.db) or delimited TSV/CSV."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PredictDB weight file not found: {path}")
    if p.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
        conn = sqlite3.connect(str(p))
        try:
            q = "SELECT gene, rsid AS SNP, eff_allele AS A1, ref_allele AS A2, weight AS WEIGHT FROM weights"
            df = pd.read_sql_query(q, conn)
        finally:
            conn.close()
    else:
        df = pd.read_csv(p, sep="," if p.suffix.lower() == ".csv" else "\t")
        cmap = {c.strip().lower(): c for c in df.columns}
        df = pd.DataFrame({
            "gene": df[cmap.get("gene", cmap.get("gene_id", list(df.columns)[0]))].astype(str),
            "SNP": df[cmap.get("rsid", cmap.get("snp", "SNP"))].astype(str),
            "A1": _clean_allele(df[cmap.get("eff_allele", cmap.get("a1", "A1"))]),
            "A2": _clean_allele(df[cmap.get("ref_allele", cmap.get("a2", "A2"))]),
            "WEIGHT": pd.to_numeric(df[cmap.get("weight", cmap.get("beta", "WEIGHT"))], errors="coerce"),
        })
    df["A1"] = _clean_allele(df["A1"])
    df["A2"] = _clean_allele(df["A2"])
    if gene_ids is not None:
        keep = set(gene_ids)
        df = df[df["gene"].isin(keep)].reset_index(drop=True)
    return df


def load_fusion_weights(path: str, gene_id: str) -> pd.DataFrame:
    """Load FUSION-style per-gene weight table (SNP, A1, A2, WEIGHT/TOP1/BLUP/ENET)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"FUSION weight file not found: {path}")
    df = pd.read_csv(p, sep="," if p.suffix.lower() == ".csv" else "\t")
    cmap = {c.strip().upper(): c for c in df.columns}
    w_col = next((cmap[k] for k in ("WEIGHT", "ENET", "LASSO", "BLUP", "BSLMM", "TOP1") if k in cmap), None)
    if w_col is None:
        raise ValueError(f"No recognized FUSION weight column in {list(df.columns)}")
    return pd.DataFrame({
        "gene": gene_id,
        "SNP": df[cmap["SNP"]].astype(str).str.strip(),
        "A1": _clean_allele(df[cmap["A1"]]),
        "A2": _clean_allele(df[cmap["A2"]]),
        "WEIGHT": pd.to_numeric(df[w_col], errors="coerce"),
    })


def load_ld_matrix(
    path: str,
    npz_key: Optional[str] = None,
    snp_manifest_df: Optional[pd.DataFrame] = None,
    ref_df: Optional[pd.DataFrame] = None,
    return_diagnostics: bool = False,
) -> Any:
    """Load and strictly validate a symmetric correlation LD matrix.

    Fixes (I8):
      - Validates square symmetry, unit diagonal (tol=1e-2), and entries in [-1, 1].
      - Computes minimum eigenvalue lambda_min (PSD audit).
      - When both snp_manifest_df and ref_df are provided, reorders and sign-flips
        LD rows/columns to match ref_df SNP order and allele coding.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"LD matrix file not found: {path}")
    suf = p.suffix.lower()
    if suf == ".npy":
        R = np.load(p)
    elif suf == ".npz":
        z = np.load(p)
        key = npz_key if npz_key is not None else z.files[0]
        R = z[key]
    else:
        R = np.loadtxt(p, delimiter="," if suf == ".csv" else None)

    R = np.asarray(R, dtype=float)
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError(f"LD matrix must be square 2D; got shape {R.shape}")
    if not np.all(np.isfinite(R)):
        raise ValueError("LD matrix contains NaN or Inf values.")
    if np.max(np.abs(R - R.T)) > 1e-2:
        raise ValueError("LD matrix is not symmetric within tolerance 1e-2.")
    R = 0.5 * (R + R.T)
    if np.max(np.abs(np.diag(R) - 1.0)) > 1e-2:
        raise ValueError("LD matrix diagonal deviates from 1.0 by more than 1e-2.")
    if np.min(R) < -1.01 or np.max(R) > 1.01:
        raise ValueError("LD matrix entries lie outside [-1, 1].")
    R = np.clip(R, -1.0, 1.0)
    np.fill_diagonal(R, 1.0)

    if snp_manifest_df is not None and ref_df is not None:
        if len(snp_manifest_df) != R.shape[0]:
            raise ValueError("snp_manifest_df length does not match LD matrix dimension.")
        man = snp_manifest_df.copy()
        man["_idx"] = np.arange(len(man), dtype=int)
        # Harmonize dummy +1 values to get alignment indices and sign flips
        man["UNIT_TMP"] = 1.0
        aligned, _ = harmonize_alleles(ref_df, man, value_col="UNIT_TMP")
        idx_map = dict(zip(man["SNP"].astype(str).str.strip(), man["_idx"]))
        keep_idx: List[int] = []
        signs: List[float] = []
        for snp_id, val in zip(ref_df["SNP"].astype(str).str.strip(), aligned):
            if is_missing(val) or snp_id not in idx_map:
                raise ValueError(f"LD manifest missing or incompatible with reference SNP {snp_id}")
            keep_idx.append(idx_map[snp_id])
            signs.append(float(val))
        idx_arr = np.asarray(keep_idx, dtype=int)
        s_arr = np.asarray(signs, dtype=float)
        R = R[np.ix_(idx_arr, idx_arr)] * np.outer(s_arr, s_arr)

    lam_min = float(np.min(np.linalg.eigvalsh(R)))
    if return_diagnostics:
        return R, {"lambda_min": lam_min, "is_psd": bool(lam_min >= -1e-6), "dim": int(R.shape[0])}
    return R


def load_s2o_priors(path: str, snp_ids: Sequence[str], score_col: str = "S2O_SCORE") -> SentinelArray:
    """Load sequence-to-omics (S2O) functional priors; rejects duplicate SNP rows."""
    p = Path(path)
    df = pd.read_csv(p, sep="," if p.suffix.lower() == ".csv" else "\t")
    if "SNP" not in df.columns or score_col not in df.columns:
        raise ValueError(f"S2O file must contain SNP and {score_col}")
    if df["SNP"].duplicated().any():
        raise ValueError("Duplicate SNP IDs found in S2O prior file.")
    lut = dict(zip(df["SNP"].astype(str).str.strip(), pd.to_numeric(df[score_col], errors="coerce")))
    items: List[Any] = []
    for s in snp_ids:
        v = lut.get(str(s).strip(), np.nan)
        if pd.isna(v) or not np.isfinite(float(v)):
            items.append(MissingSentinel(MissingReason.MISSING_INSTRUMENT, f"{s}: no S2O prior"))
        else:
            items.append(float(v))
    return SentinelArray(items)


def check_sample_complexity(n_ref: Optional[int], p_snps: int, min_ratio: float = 0.5, min_n: int = 100) -> Dict[str, Any]:
    """Reference panel sample-size floor check (Family 140)."""
    if n_ref is None or int(n_ref) <= 0:
        return {
            "passed": False,
            "reason": MissingReason.UNDERPOWERED_REFERENCE.value,
            "detail": "n_ref missing or non-positive",
        }
    n_int = int(n_ref)
    ratio = float(n_int) / max(int(p_snps), 1)
    ok = (n_int >= min_n) and (ratio >= min_ratio)
    return {
        "passed": ok,
        "n_ref": n_int,
        "p_snps": int(p_snps),
        "n_over_p": round(ratio, 4),
        "reason": None if ok else MissingReason.UNDERPOWERED_REFERENCE.value,
    }


def check_deletion_trace_overlap(aligned: SentinelArray, min_coverage: float = 0.50) -> Dict[str, Any]:
    """Missingness/deletion-trace overlap check (Family 122)."""
    cov = float(aligned.coverage)
    ok = cov >= min_coverage
    return {
        "passed": ok,
        "coverage": round(cov, 4),
        "min_coverage": float(min_coverage),
        "reason": None if ok else MissingReason.DELETION_TRACE_FAILURE.value,
    }

# Cross-package British spelling alias aligned with enter-core and cgr-enter
harmonise_alleles = harmonize_alleles


def parse_composite_varid(raw_id: str) -> Dict[str, Any]:
    """Parse composite variant IDs (chr1_12345_A_G_b38, 1:12345:A:G, rs12345) promoted from Study 086S-O v2.1."""
    s = str(raw_id).strip()
    if s.lower().startswith("rs") and s[2:].isdigit():
        return {"kind": "rsid", "rsid": s.lower(), "chr": None, "pos": None, "a1": None, "a2": None}
    sep = "_" if "_" in s else (":" if ":" in s else "")
    if sep:
        parts = s.split(sep)
        if len(parts) >= 4:
            ch = parts[0].lower().replace("chr", "")
            try:
                pos = int(parts[1])
            except ValueError:
                pos = None
            return {"kind": "cpra", "rsid": None, "chr": ch, "pos": pos, "a1": parts[2].upper(), "a2": parts[3].upper()}
    return {"kind": "unknown", "rsid": None, "chr": None, "pos": None, "a1": None, "a2": None}


def parse_gandal2018_table_s2(df: pd.DataFrame, *, min_genes: int = 100) -> Dict[str, Dict[str, float]]:
    """Parse Gandal 2018 Science TableS2 RNA-seq summary stats into {Gandal2018_<DX>: {GENE: Z}} (Study 086SvCp2 v5.0)."""
    from scipy import stats as _st
    if df.empty:
        return {}
    cl = {str(c).strip().lower(): c for c in df.columns}
    g_col = next((cl[k] for k in ("hgnc_symbol", "gene_name", "external_gene_name", "symbol", "gene_symbol", "gene") if k in cl), None)
    if g_col is None:
        return {}
    genes = df[g_col].astype(str).str.strip().str.upper().values
    out: Dict[str, Dict[str, float]] = {}
    for dx in ("SCZ", "BD", "ASD", "MDD"):
        dl = dx.lower()
        fc_c = next((c for c in df.columns if dl in c.lower() and ("log2fc" in c.lower() or "logfc" in c.lower())), None)
        se_c = next((c for c in df.columns if dl in c.lower() and (c.lower().endswith(".se") or "_se" in c.lower())), None)
        p_c = next((c for c in df.columns if dl in c.lower() and ("p.val" in c.lower() or "pvalue" in c.lower())), None)
        if fc_c is not None and se_c is not None:
            fv = pd.to_numeric(df[fc_c], errors="coerce").values.astype(np.float64)
            sv = pd.to_numeric(df[se_c], errors="coerce").values.astype(np.float64)
            vals = np.where(np.isfinite(fv) & np.isfinite(sv) & (sv > 1e-12), fv / sv, np.nan)
        elif fc_c is not None and p_c is not None:
            fv = pd.to_numeric(df[fc_c], errors="coerce").values.astype(np.float64)
            pv = pd.to_numeric(df[p_c], errors="coerce").values.astype(np.float64)
            vals = np.full(len(fv), np.nan, dtype=np.float64)
            for i in range(len(fv)):
                if math.isfinite(fv[i]) and math.isfinite(pv[i]) and 0.0 < pv[i] <= 1.0:
                    vals[i] = (1.0 if fv[i] >= 0.0 else -1.0) * float(_st.norm.isf(max(1e-300, pv[i]) / 2.0))
        else:
            continue
        gm: Dict[str, float] = {}
        for g, zv in zip(genes, vals):
            if g and g != "NAN" and math.isfinite(zv):
                prev = gm.get(g)
                if prev is None or abs(zv) > abs(prev):
                    gm[g] = float(zv)
        if len(gm) >= min_genes:
            out[f"Gandal2018_{dx}"] = gm
    return out


def parse_geo_series_matrix_ap(matrix_bytes: bytes, probe_to_sym: Dict[str, str]) -> Dict[str, float]:
    """Parse GEO chronic-antipsychotic Series Matrix (e.g. GSE66277) into frontal-cortex Welch t-stats (Study 086SvCp2 v5.0)."""
    import gzip as _gz
    from scipy import stats as _st
    txt = _gz.decompress(matrix_bytes).decode("utf-8", errors="ignore") if matrix_bytes[:2] == b"\x1f\x8b" else matrix_bytes.decode("utf-8", errors="ignore")
    lines = txt.splitlines()
    titles: List[str] = []
    chars_rows: List[List[str]] = []
    data_start = -1
    for idx, ln in enumerate(lines):
        if ln.startswith("!Sample_title"):
            titles = [t.strip().strip('"') for t in ln.split("\t")[1:]]
        elif ln.startswith("!Sample_characteristics_ch1") or ln.startswith("!Sample_source_name_ch1"):
            chars_rows.append([t.strip().strip('"') for t in ln.split("\t")[1:]])
        elif ln.startswith("!series_matrix_table_begin"):
            data_start = idx + 1
            break
    if data_start < 0 or not titles:
        return {}
    ap_idx, veh_idx = [], []
    for s_i in range(len(titles)):
        mtxt = " ".join([titles[s_i]] + [cr[s_i] for cr in chars_rows if s_i < len(cr)]).lower()
        has_non_ctx = any(r in mtxt for r in ("striatum", "hippocampus", "cerebellum", "liver"))
        if not (any(r in mtxt for r in ("cortex", "pfc", "frontal", "fc_")) or not has_non_ctx):
            continue
        if any(k in mtxt for k in ("haloperidol", "risperidone", "olanzapine", "clozapine", "antipsychotic")):
            ap_idx.append(s_i)
        elif any(k in mtxt for k in ("vehicle", "saline", "control", "ctrl", "untreated")):
            veh_idx.append(s_i)
    if len(ap_idx) < 2 or len(veh_idx) < 2:
        return {}
    out: Dict[str, float] = {}
    for ln in lines[data_start + 1:]:
        if ln.startswith("!series_matrix_table_end") or not ln.strip():
            break
        parts = ln.split("\t")
        if len(parts) <= max(max(ap_idx), max(veh_idx)) + 1:
            continue
        sym = probe_to_sym.get(parts[0].strip().strip('"'), "").strip().upper()
        if not sym:
            continue
        try:
            a_v = np.array([float(parts[i + 1]) for i in ap_idx], dtype=np.float64)
            v_v = np.array([float(parts[i + 1]) for i in veh_idx], dtype=np.float64)
        except ValueError:
            continue
        a_v, v_v = a_v[np.isfinite(a_v)], v_v[np.isfinite(v_v)]
        if a_v.size >= 2 and v_v.size >= 2:
            t_val = float(_st.ttest_ind(a_v, v_v, equal_var=False).statistic)
            if math.isfinite(t_val):
                prev = out.get(sym)
                if prev is None or abs(t_val) > abs(prev):
                    out[sym] = round(t_val, 5)
    return out


def _parse_numeric_or_nan(val: Any) -> float:
    """Parse a CSV scalar to float without ever coercing MissingSentinel(...) to 0.0."""
    if val is None:
        return float("nan")
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"na", "nan", "none", "null", "inf", "-inf"} or s.startswith("MissingSentinel("):
            return float("nan")
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return fv if math.isfinite(fv) else float("nan")


def bounded_discover_caches(
    root: str | Path,
    patterns: tuple[str, ...] | list[str],
    *,
    max_depth: int = 2,
) -> list[Path]:
    """FUSE-safe bounded-depth cache discovery (max_depth <= 2; zero os.walk/rglob)."""
    try:
        from enter_core.governance.paths import bounded_glob as _core_bglob
        return _core_bglob(root, list(patterns), max_depth=max_depth)
    except Exception:  # noqa: BLE001
        if max_depth < 0 or max_depth > 2:
            raise ValueError(f"max_depth must be in [0, 2]; got {max_depth}")
        root_p = Path(root)
        if not root_p.exists() or not root_p.is_dir():
            return []
        prefixes = [""]
        if max_depth >= 1:
            prefixes.append("*/")
        if max_depth >= 2:
            prefixes.append("*/*/")
        hits: list[Path] = []
        seen: set[Path] = set()
        for pref in prefixes:
            for pat in patterns:
                for p in sorted(root_p.glob(f"{pref}{pat}")):
                    if p.is_file() and p not in seen:
                        seen.add(p)
                        hits.append(p)
        return hits


def load_z_enter_twas_matrix(
    root_dir: str | Path,
    *,
    gene_cols: tuple[str, ...] = ("gene_name", "gene", "gene_symbol", "SYMBOL", "hgnc_symbol"),
    z_cols: tuple[str, ...] = ("zscore", "Z", "z", "TWAS.Z", "Z_score", "z_stat"),
    min_file_bytes: int = 10,
    max_depth: int = 2,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assemble an empirical multi-tissue/multi-trait gene x column Z-matrix from Z_enter_twas/.

    Uses a >10-byte file guard, bounded depth <= 2 scanning, and lossless MissingSentinel parsing.
    """
    files = bounded_discover_caches(root_dir, ["*.csv", "*.tsv", "*.txt"], max_depth=max_depth)
    cols_data: dict[str, dict[str, float]] = {}
    used_files = 0
    for fp in files:
        if fp.stat().st_size <= min_file_bytes:
            continue
        sep = "	" if fp.suffix.lower() in {".tsv", ".txt"} else ","
        try:
            df = pd.read_csv(fp, sep=sep)
        except Exception:  # noqa: BLE001
            continue
        gcol = next((c for c in gene_cols if c in df.columns), None)
        zcol = next((c for c in z_cols if c in df.columns), None)
        if gcol is None or zcol is None:
            continue
        col_key = fp.stem
        gmap: dict[str, float] = {}
        for g_raw, z_raw in zip(df[gcol].tolist(), df[zcol].tolist()):
            if g_raw is None:
                continue
            g = str(g_raw).strip().upper()
            if not g:
                continue
            zv = _parse_numeric_or_nan(z_raw)
            if math.isfinite(zv):
                gmap[g] = zv
        if gmap:
            cols_data[col_key] = gmap
            used_files += 1
    if not cols_data:
        return pd.DataFrame(), {"n_files": 0, "n_genes": 0, "n_cols": 0}
    mat = pd.DataFrame(cols_data)
    mat.index.name = "gene"
    return mat, {"n_files": used_files, "n_genes": int(mat.shape[0]), "n_cols": int(mat.shape[1])}
