# Enter-TWAS `v1.1.0` Glossary of Terms & Invariants

- **`BAR_INCREMENT = 0`**: Standing runtime invariant ensuring that observational `H1` associations are never promoted to `H2_FINEMAPPED`, `H2_FINEMAP_COLOC`, or `H3` clinical claims without passing prespecified statistical, instrument-strength, LD-audit, and cone-concordance gates.
- **`MissingSentinel` ($\perp_{\text{MISS}} \neq 0.0$)**: Typed sentinel object raising `TypeError` on arithmetic, `float()`, `int()`, `bool()`, and numeric format specifiers (`f"{x:.3f}"`). Enforced across `enter_twas/*.py` by `ast_guard.py`.
- **`lift(fn, *args, **kwargs)`**: Sentinel-propagating helper that returns the first `MissingSentinel` argument without invoking `fn`.
- **`BiologicalCone`**: Ontology-normalized biological context tuple (`tissue`, `modality`, `stage`, `trait_axis`, optional `UBERON`/`CL`/`HsapDv` IDs) with symmetric `compatible_with()` and `|`-delimited `canonical_key`.
- **`H0`, `H1`, `H2_FINEMAPPED`, `H2_FINEMAP_COLOC`, `has_h3_evidence`**:
  - `H0`: Did not pass the single prespecified genome-wide BH FDR gate (`gw_bh_pass`).
  - `H1`: Passed `gw_bh_pass` (and weight predictivity CV $R^2$ gate when evaluated).
  - `H2_FINEMAPPED`: Passed `H1` + `F >= 10` + `PIP >= 0.80` + credible-set purity (when enabled) + no LD-sensitivity failure + no primary-cone discordance, without external colocalization `PP.H4 >= 0.80`.
  - `H2_FINEMAP_COLOC`: Passed all `H2_FINEMAPPED` gates **plus** external colocalization `PP.H4 >= 0.80`.
  - `has_h3_evidence`: Orthogonal boolean flag attaching clinical/pharmacovigilance records without altering `H0`/`H1`/`H2` tiering.
- **Level-1 BH Block Screen**: Benjamini–Hochberg adjustment across all $L$ LD blocks applied to the valid Cauchy-combined `(p_liji, p_acat)` block screen $p$-value.
- **Group-Prior EM**: Genome-wide Empirical-Bayes estimation of $(\pi_{\text{gene}}, \pi_{\text{snp}})$ across surviving LD blocks coupled with per-effect prior variance pruning ($V_\ell \to 0$).
- **TAP Spectral Radius (`tap_max_eig`)**: Advisory stability diagnostic $\lambda_{\max}(R_{\text{off}}^{\circ 2} \odot vv^\top)$ where $v_i = \text{PIP}_i(1 - \text{PIP}_i)$.
- **`DEGENERATE_ORTHANT_WEDGE`**: Explicit Stage 5 guard emitted when unit-norm ancestry profiles occupy pairwise distinct orthants (all pairwise orthant distances $= 2.0$), preventing trivial $\kappa_{\text{anc}} = 2/3$ reporting.
