"""Expression matrix transforms — distinct from QC classification.

QC (:mod:`pirlygenes.expression.qc`) answers *which features are
usable*. This module answers *how to rescale what survives* and how to
convert between common quantification scales:

- :func:`normalize_expression` — zero technical-RNA features (mtDNA,
  rRNA-like, mt-pseudogenes) and renormalize the remaining mass back to
  the original per-column total so a comparison is not driven by
  technical-RNA denominator drift.
- :func:`fpkm_to_tpm` — rescale each expression column so it sums to
  10⁶, the standard TPM convention. Combine with
  :func:`normalize_expression` to get the analysis-view matrix.
- :func:`add_tpm_columns_from_fpkm` — append TPM-scale companion columns
  while preserving raw FPKM provenance columns.
- :func:`percentile_rank_expression` — map expression columns to
  within-column percentile ranks.
- :func:`tpm_to_housekeeping_normalized` — divide each column by its
  median-of-ratios housekeeping size factor (median of
  ``sample_tpm[g] / reference_tpm[g]`` over a curated housekeeping panel),
  putting the sample on the reference-profile scale.
- :func:`renormalize_to_million` — bare utility: rescale columns to
  sum to 10⁶ without dropping anything.

The technical-RNA group definition lives in :mod:`.qc` and is imported
from there; this module never reclassifies genes.
"""

from __future__ import annotations

import functools
import math
from typing import Iterable

from oncoref.gene_families import (
    clean_tpm_censored_gene_ids as _oncoref_clean_tpm_censored_gene_ids,
)
from oncoref.normalization import clean_tpm as _oncoref_clean_tpm
from oncoref.normalization import (
    tpm_to_housekeeping_normalized as _oncoref_tpm_to_housekeeping_normalized,
)

from .qc import (
    OTHER_TECHNICAL_FRACTION,
    RIBOSOMAL_PROTEIN_FRACTION,
    TECHNICAL_FRACTION,
    TECHNICAL_RNA_GROUPS,
    classify_gene_qc,
)


# Default removal panel. Mirrors :data:`expression_qc.TECHNICAL_RNA_GROUPS`
# — mtDNA, NUMT-like pseudogenes, nuclear rRNA-like, and the
# polyadenylation-bias lncRNA panel (MALAT1, NEAT1). See the
# expression_qc module for the per-group citations.
_DEFAULT_NORMALIZE_REMOVE_GROUPS = TECHNICAL_RNA_GROUPS
_VALUE_COL_PREFIXES = ("TPM", "nTPM_", "FPKM_")
_VALUE_COL_SUFFIXES = (
    "_TPM",
    "_nTPM",
    "_FPKM",
    "_TPM_log1p",
    "_nTPM_log1p",
    "_TPM_clean",
    "_nTPM_clean",
    "_TPM_clean_log1p",
    "_nTPM_clean_log1p",
    "_TPM_hk",
    "_nTPM_hk",
    "_TPM_percentile",
    "_nTPM_percentile",
)
_RAW_VALUE_COL_PREFIXES = ("TPM_raw_", "nTPM_raw_")
_RAW_VALUE_COL_SUFFIXES = ("_TPM_raw", "_nTPM_raw")


def _is_expression_value_col(col: object) -> bool:
    name = str(col)
    return (
        name.startswith(_VALUE_COL_PREFIXES)
        or name.endswith(_VALUE_COL_SUFFIXES)
    ) and not (
        name.startswith(_RAW_VALUE_COL_PREFIXES)
        or name.endswith(_RAW_VALUE_COL_SUFFIXES)
    )


_KEEP_NONCODING_NORMALIZATION_BIOTYPES = frozenset(
    {
        "protein_coding",
        "protein_coding_cds_not_defined",
        "ig_c_gene",
        "ig_d_gene",
        "ig_j_gene",
        "ig_v_gene",
        "tr_c_gene",
        "tr_d_gene",
        "tr_j_gene",
        "tr_v_gene",
    }
)
_BIOTYPE_COLUMN_CANDIDATES = (
    "biotype",
    "gene_biotype",
    "gene_type",
    "gene_type_name",
    "feature_biotype",
    "feature_type",
)


def _coerce_bool_mask(values):
    import pandas as pd

    return pd.Series(values).fillna(False).astype(bool)


def _infer_biotype_col(df, explicit: str | None = None) -> str | None:
    if explicit and explicit in df.columns:
        return explicit
    for col in _BIOTYPE_COLUMN_CANDIDATES:
        if col in df.columns:
            return col
    return None


def _is_kept_biotype(value: object) -> bool:
    import pandas as pd

    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    token = str(value).strip().lower()
    if not token:
        return True
    if token.startswith("protein_coding"):
        return True
    return token in _KEEP_NONCODING_NORMALIZATION_BIOTYPES


def _clean_tpm_normalize(
    out,
    *,
    label_col,
    id_col,
    value_cols,
    group_cols,
    censored_fill,
    technical_fraction,
    protect,
):
    """Apply the shared reference clean-TPM transform (:func:`clean_tpm_matrix`)
    to ``out`` in place, per (group × value column), and return
    ``(out, info)``. Each value column is a per-gene vector; treating it as a
    one-sample gene×sample matrix lets the runtime path reuse the identical
    builder transform so the result lands on the clean-TPM basis (biological 750k).
    """
    import pandas as pd

    # Clean-TPM censoring is ENSG-keyed (the canonical censored-gene list). A
    # symbol-only frame can't be censored, and silently censoring nothing while
    # still rescaling to the fixed-fraction budget would misnormalize — so
    # require a real Ensembl_Gene_ID column for any non-zero censored_fill. The
    # legacy censored_fill="zero" path (classify_gene_qc, symbol-capable) does
    # not reach here.
    if not id_col or id_col not in out.columns:
        raise ValueError(
            f"clean-TPM normalization (censored_fill={censored_fill!r}) needs an "
            f"'{id_col}' Ensembl-gene-id column — the censored-gene list is "
            "ENSG-keyed; resolve symbols to Ensembl ids first, or use "
            "censored_fill='zero' for the legacy symbol-based transform")
    gene_table = pd.DataFrame(
        {
            "Symbol": out[label_col].fillna("").astype(str),
            "Ensembl_Gene_ID": out[id_col].fillna("").astype(str),
        },
        index=out.index,
    )
    if protect is not None:
        raise ValueError(
            "clean-TPM normalization has one canonical 16/9/75 contract; "
            "protect overrides are only supported by technical-drop helpers")

    def _apply(indices):
        idx = list(indices)
        block = out.loc[idx, value_cols].apply(pd.to_numeric, errors="coerce")
        cleaned = clean_tpm_matrix(
            block,
            gene_table=gene_table.loc[idx],
            censored_fill=censored_fill,
            technical_fraction=technical_fraction,
        )
        out.loc[idx, value_cols] = cleaned

    resolved_group_cols: list[str] = []
    if group_cols is None:
        _apply(out.index)
    else:
        resolved_group_cols = [str(c) for c in group_cols if str(c) in out.columns]
        if not resolved_group_cols:
            return out, {
                "applied": False,
                "reason": "missing grouping columns",
                "columns": {},
                "groups": {},
            }
        for _key, idx in out.groupby(resolved_group_cols, dropna=False).indices.items():
            _apply(idx)

    return out, {
        "applied": True,
        "reason": f"clean-TPM ({censored_fill}) reference transform applied",
        "columns": {},
        "groups": {},
        "label_col": label_col,
        "value_cols": list(value_cols),
        "group_cols": resolved_group_cols,
        "censored_fill": censored_fill,
        "technical_fraction": (
            technical_fraction if censored_fill == "fixed_fraction" else None
        ),
        "ribosomal_protein_fraction": RIBOSOMAL_PROTEIN_FRACTION,
        "other_technical_fraction": OTHER_TECHNICAL_FRACTION,
        "removed_technical_gene_count": int(clean_tpm_removal_mask(gene_table).sum()),
        "removed_feature_mode": censored_fill,
    }


def normalize_expression(
    df,
    *,
    label_col: str = "Symbol",
    id_col: str | None = "Ensembl_Gene_ID",
    value_cols: Iterable[str] | None = None,
    group_cols: Iterable[str] | None = None,
    biotype_col: str | None = None,
    remove_noncoding: bool = False,
    remove_groups: Iterable[str] = _DEFAULT_NORMALIZE_REMOVE_GROUPS,
    censored_fill: str = "zero",
    technical_fraction: float = TECHNICAL_FRACTION,
    protect=None,
):
    """Normalize technical-RNA features and rescale each column's mass.

    The default (``censored_fill="zero"``, legacy) transform zeroes
    mitochondrial transcripts, NUMT-like mitochondrial pseudogenes,
    rRNA/rRNA-pseudogene rows, and the polyadenylation-bias lncRNA panel
    (MALAT1, NEAT1), then rescales every expression vector so the remaining
    non-missing TPM mass stays on the original per-column total. Raw
    expression should be kept for QC and provenance; this helper defines the
    comparable biology view used after QC.

    Set ``censored_fill`` to a non-``"zero"`` mode to apply the **same**
    reference clean-TPM transform the cohort builders use
    (:func:`clean_tpm_matrix`), so a consumer normalizing its own inputs
    matches how the packaged ``cancer_reference_expression`` references were
    built (#311):

    - ``"fixed_fraction"`` (clean_tpm) — the single 16/9/75 contract:
      ribosomal-protein rows are pinned to 16% of the 1e6 budget, other
      technical rows to 9%, and biological rows to 75%. The two censored blocks
      use one assay-independent Treehouse PolyA reference composition; only the
      biological block preserves the sample's within-group proportions. This is
      the basis the references ship on.
    In every non-``"zero"`` mode the censored set is the **clean-TPM removal
    set** (:func:`clean_tpm_removal_mask`: technical RNA **plus**
    ribosomal-protein mRNA/pseudogenes, minus curated targets), not the
    technical-only ``remove_groups`` of the legacy zero path — matching the
    references by construction. Fraction overrides are rejected in this mode;
    use :func:`technical_rna_mask` for the strict technical-RNA set or
    :func:`drop_technical_genes` for the biology-only clean-TPM-censored view.
    ``remove_noncoding`` / ``remove_groups`` / ``biotype_col`` apply only to
    the legacy zero path.

    Classification is done via :func:`classify_gene_qc`, which prefers
    ENSG-id lookup against the curated pirlygenes QC tables and falls
    back to symbol-level regex. When ``id_col`` is present in the
    frame, ENSG IDs are passed through to the classifier; otherwise
    only ``label_col`` is consulted. Versioned IDs
    (``ENSG00000251562.5``) are stripped to unversioned form before
    lookup.

    ``remove_noncoding=True`` additionally zeroes rows with noncoding
    biotypes when a biotype column is present, while keeping
    protein-coding, immunoglobulin, and TCR biotypes. Off by default
    because lncRNAs and small RNAs can be real biology in some assays.
    """
    import pandas as pd

    if df is None:
        return None, {"applied": False, "reason": "no table", "columns": {}, "groups": {}}
    if label_col not in df.columns:
        return df.copy(), {
            "applied": False,
            "reason": f"label column {label_col!r} not present",
            "columns": {},
            "groups": {},
        }

    out = df.copy()
    if value_cols is None:
        value_cols = [c for c in out.columns if _is_expression_value_col(c)]
    value_cols = [str(c) for c in value_cols if str(c) in out.columns]
    if not value_cols:
        return out, {
            "applied": False,
            "reason": "no expression value columns",
            "columns": {},
            "groups": {},
        }

    # Group labels can repeat across concatenated cohorts. Use row positions
    # throughout both transforms and restore the caller's index on return.
    out.index = pd.RangeIndex(len(out))
    if censored_fill == "fixed_fraction":
        out, stats = _clean_tpm_normalize(
            out,
            label_col=label_col,
            id_col=id_col,
            value_cols=value_cols,
            group_cols=group_cols,
            censored_fill=censored_fill,
            technical_fraction=technical_fraction,
            protect=protect,
        )
        out.index = df.index
        return out, stats
    if censored_fill != "zero":
        raise ValueError(
            "normalize_expression supports censored_fill='fixed_fraction' (the "
            "single clean-TPM contract) or 'zero' (legacy technical-RNA drop); "
            f"got {censored_fill!r}; the reference / typical modes were removed.")

    labels = out[label_col].fillna("").astype(str).str.strip()
    remove_group_set = {str(group) for group in remove_groups}
    if id_col and id_col in out.columns:
        ids = out[id_col].fillna("").astype(str).str.split(".").str[0].str.strip()
        qc_classes = [
            classify_gene_qc(sym, ensembl_id=ensg)
            for sym, ensg in zip(labels, ids)
        ]
        qc_classes = pd.Series(qc_classes, index=out.index)
    else:
        qc_classes = labels.map(classify_gene_qc)
    technical_mask = qc_classes.map(lambda qc: qc.group in remove_group_set).astype(bool)
    biotype_col = _infer_biotype_col(out, biotype_col)
    noncoding_mask = _coerce_bool_mask([False] * len(out))
    noncoding_mask.index = out.index
    if remove_noncoding and biotype_col is not None:
        noncoding_mask = ~out[biotype_col].map(_is_kept_biotype).astype(bool)
    removable = (technical_mask | noncoding_mask).astype(bool)
    technical_count = int(technical_mask.sum())
    noncoding_count = int(noncoding_mask.sum()) if remove_noncoding else 0

    def _normalize_indices(indices, record_target):
        nonlocal out
        any_applied_inner = False
        idx = list(indices)
        idx_set = set(idx)
        group_removable = removable.loc[idx]
        group_technical = technical_mask.loc[idx]
        group_noncoding = noncoding_mask.loc[idx]
        for col in value_cols:
            vals = pd.to_numeric(out.loc[idx, col], errors="coerce")
            valid = vals.notna()
            removable_valid = group_removable & valid
            keep_valid = (~group_removable) & valid
            raw_sum = float(vals.sum())
            removed = float(vals[removable_valid].sum())
            remaining = raw_sum - removed
            removed_fraction = removed / raw_sum if raw_sum > 0 else 0.0
            record_target[col] = {
                "input_sum": raw_sum,
                "removed_tpm": removed,
                "removed_fraction": removed_fraction,
                "removed_gene_count": int(group_removable.sum()),
                "removed_technical_gene_count": int(group_technical.sum()),
                "removed_noncoding_gene_count": int(group_noncoding.sum()),
                "renormalization_factor": (
                    float(raw_sum / remaining) if raw_sum > 0 and remaining > 0 else 1.0
                ),
            }
            if raw_sum <= 0 or removed <= 0:
                continue
            remove_idx = [
                i for i in removable_valid[removable_valid].index if i in idx_set
            ]
            if remaining <= 0:
                out.loc[remove_idx, col] = 0.0
                any_applied_inner = True
                continue
            scale = raw_sum / remaining
            keep_idx = [i for i in keep_valid[keep_valid].index if i in idx_set]
            out.loc[remove_idx, col] = 0.0
            out.loc[keep_idx, col] = vals.loc[keep_idx] * scale
            any_applied_inner = True
        return any_applied_inner

    column_records = {}
    group_records = {}
    any_applied = False
    if group_cols is None:
        any_applied = _normalize_indices(out.index, column_records)
    else:
        group_cols = [str(c) for c in group_cols if str(c) in out.columns]
        if not group_cols:
            out.index = df.index
            return out, {
                "applied": False,
                "reason": "missing grouping columns",
                "columns": {},
                "groups": {},
            }
        grouped = out.groupby(group_cols, dropna=False).indices
        for key, idx in grouped.items():
            key_tuple = key if isinstance(key, tuple) else (key,)
            key_label = "|".join(str(part) for part in key_tuple)
            group_records[key_label] = {}
            any_applied = _normalize_indices(idx, group_records[key_label]) or any_applied

    out.index = df.index
    reason = (
        "technical/noncoding expression rows zeroed and remaining expression renormalized"
        if any_applied and remove_noncoding
        else (
            "technical RNA features zeroed and remaining expression renormalized"
            if any_applied
            else "no removable technical/noncoding burden"
        )
    )
    return out, {
        "applied": any_applied,
        "reason": reason,
        "columns": column_records,
        "groups": group_records,
        "label_col": label_col,
        "value_cols": value_cols,
        "group_cols": list(group_cols or []),
        "biotype_col": biotype_col,
        "remove_groups": sorted(remove_group_set),
        "remove_noncoding": bool(remove_noncoding),
        "removed_technical_gene_count": technical_count,
        "removed_noncoding_gene_count": noncoding_count,
        "removed_feature_mode": "zeroed_then_renormalized",
    }


def normalize_technical_rna_columns(
    df,
    *,
    label_col: str = "Symbol",
    value_cols: Iterable[str] | None = None,
    censored_fill: str = "zero",
    technical_fraction: float = TECHNICAL_FRACTION,
):
    """Normalize mtDNA/rRNA-like features and renormalize every expression column.

    Shared comparability transform for reference matrices. With the default
    ``censored_fill="zero"`` it zeroes technical-RNA features and preserves
    each column's total mass (legacy behavior). Set
    ``censored_fill="fixed_fraction"`` to apply the canonical clean_tpm_16_9_75
    transform the cohort builders use, so your normalized inputs match how the
    packaged references were built (#311) — see :func:`normalize_expression`.

    Per-sample raw-expression QC narration (TPM-share summaries, top-K
    concentration, rescue summaries) is part of the analysis layer and lives in
    ``trufflepig`` — record it before calling this transform if you need
    provenance for the un-cleaned state.
    """
    return normalize_expression(
        df,
        label_col=label_col,
        value_cols=value_cols,
        remove_noncoding=False,
        censored_fill=censored_fill,
        technical_fraction=technical_fraction,
    )


def normalize_technical_rna_long_table(
    df,
    *,
    label_col: str = "symbol",
    group_cols: Iterable[str] = ("cancer_code", "subtype"),
    value_cols: Iterable[str] = ("tumor_tpm_median", "tumor_tpm_q1", "tumor_tpm_q3"),
    censored_fill: str = "zero",
    technical_fraction: float = TECHNICAL_FRACTION,
):
    """Apply technical-RNA normalization within each long-table cohort group.

    ``censored_fill="fixed_fraction"`` applies the clean_tpm_16_9_75 reference
    transform per cohort group (matching the packaged references) instead of
    the legacy zero-and-renormalize (#311); see :func:`normalize_expression`.
    """
    return normalize_expression(
        df,
        label_col=label_col,
        group_cols=group_cols,
        value_cols=value_cols,
        remove_noncoding=False,
        censored_fill=censored_fill,
        technical_fraction=technical_fraction,
    )


# ---------- builder clean-TPM (wide gene×sample matrix) ----------
#
# The single definition of the reference "clean TPM" transform that every
# cohort builder shares: pin ribosomal-protein rows to 16%, other technical rows
# to 9%, and biological rows to 75% of each 1e6 sample column. Previously
# copy-pasted into ~12 builders and scripts; this is now the one home.


# The clean-TPM censored set = the technical-RNA groups (mtDNA + mt-like
# pseudogene + rRNA-like + the two polyA-bias lncRNAs MALAT1/NEAT1) PLUS the
# ribosomal-protein family (mRNA + pseudogenes). These are the most-expressed,
# most multi-mapping-sensitive genes (huge pseudogene families) that split the
# zero-sum TPM budget very differently across quantifiers (RSEM vs STAR ~3-4x
# per gene) and are not tumor-specific signal. Nothing else is censored —
# other housekeeping (translation factors, ferritin, ubiquitin) is kept.
_RIBOSOMAL_PROTEIN_GROUPS = frozenset(
    {"ribosomal_protein", "ribosomal_protein_pseudogene"}
)


@functools.lru_cache(maxsize=2)
def _clean_tpm_censored_ids(include_ribosomal: bool) -> frozenset:
    """Unversioned ENSGs censored by oncoref's canonical clean-TPM contract.

    ``include_ribosomal`` toggles the 16% ribosomal compartment on top of the
    always-included 9% other-technical compartment. pirlygenes retains this
    private helper for its public compatibility masks, but no longer owns or
    regenerates the underlying membership table (#514).
    """
    return _oncoref_clean_tpm_censored_gene_ids(
        include_ribosomal_proteins=include_ribosomal,
    )


def _ensg_unversioned(gene_table):
    return gene_table["Ensembl_Gene_ID"].astype(str).str.split(".").str[0]


def technical_rna_mask(gene_table):
    """Boolean Series — True for *technical-RNA* rows only (mtDNA / mt-like
    pseudogene / rRNA-like / polyA-bias lncRNA), via the canonical censored-gene
    list (the ``technical`` category). The strict technical set; for the default
    clean-TPM removal set (which also drops ribosomal proteins) use
    :func:`clean_tpm_removal_mask`.

    ``gene_table`` is any frame with an ``Ensembl_Gene_ID`` column; the returned
    mask is indexed like it.
    """
    return _ensg_unversioned(gene_table).isin(_clean_tpm_censored_ids(False))


def clean_tpm_removal_mask(gene_table, *, protect=None):
    """Boolean Series of rows zeroed by the clean-TPM transform — the genes in
    the canonical censored-gene list (:func:`_clean_tpm_censored_ids`).

    The list is the **single source of truth** for the technical/biological
    split: technical-RNA (mtDNA + mt-like pseudogene + rRNA-like + the polyA-bias
    lncRNAs MALAT1/NEAT1) plus ribosomal-protein mRNA + pseudogenes — and
    nothing else. It is CTA-safe by construction: curated cancer targets are
    excluded at generation, so a CTA ribosomal-protein paralog (``RPL10L``) or
    histone CTA (``H1-6``) is never censored (no runtime special-case needed).

    Use :func:`technical_rna_mask` for the strict technical-RNA subset.
    ``protect`` optionally protects *additional* symbols beyond the list's
    baked-in cancer targets (it can only keep more genes, never censor a target).
    """
    if "Ensembl_Gene_ID" not in gene_table.columns:
        raise ValueError(
            "clean_tpm_removal_mask needs an 'Ensembl_Gene_ID' column — the "
            "canonical censored-gene list is keyed on ENSG (resolve symbols to "
            "Ensembl ids first)")
    ids = _clean_tpm_censored_ids(include_ribosomal=True)
    mask = _ensg_unversioned(gene_table).isin(ids)
    if protect:
        keep = ~gene_table["Symbol"].astype(str).isin(set(protect))
        mask = mask & keep
    return mask


def drop_technical_genes(df, *, label_col: str = "Symbol",
                         id_col: str = "Ensembl_Gene_ID",
                         protect=None):
    """Return ``df`` with the clean-TPM censored rows removed — the biology-only
    view of a gene×value frame.

    Uses the same canonical censored-gene list as the clean-TPM transform
    (:func:`clean_tpm_removal_mask`): technical RNA plus ribosomal proteins,
    CTA-safe by construction. ``df`` must carry ``id_col`` (Ensembl_Gene_ID);
    all other columns pass through untouched. Use :func:`technical_rna_mask` for
    the strict technical-RNA subset.

    Intended for distance/clustering and cross-sample comparison that should
    ride on biological signal rather than the technical compartment — in
    particular it is **insensitive to the clean_tpm_16_9_75 fixed-fraction floor**
    (#304), since the inflated technical rows are removed before any distance is
    computed. (Distinct from :func:`pirlygenes.expression.filter_technical_rna`,
    which drops only the strict curated technical-RNA family set.)
    """
    import pandas as pd

    if id_col not in df.columns:
        raise ValueError(f"drop_technical_genes needs an {id_col!r} column")
    gene_table = pd.DataFrame(
        {
            "Symbol": (df[label_col].astype(str) if label_col in df.columns
                       else pd.Series([""] * len(df), index=df.index)),
            "Ensembl_Gene_ID": df[id_col].astype(str),
        },
        index=df.index,
    )
    removable = clean_tpm_removal_mask(
        gene_table, protect=protect)
    return df.loc[~removable.to_numpy()].reset_index(drop=True)


def clean_tpm_matrix(values, removable=None, *, gene_table=None,
                     censored_fill: str = "fixed_fraction",
                     technical_fraction: float = TECHNICAL_FRACTION,
                     ribosomal_protein_fraction: float = RIBOSOMAL_PROTEIN_FRACTION,
                     other_technical_fraction: float = OTHER_TECHNICAL_FRACTION):
    """The ONE clean-TPM transform on a gene×sample matrix (16/9/75 fixed_fraction).

    ``values`` is genes (rows) × samples (cols). Provide a ``gene_table``
    (``Symbol`` + ``Ensembl_Gene_ID``, row-aligned to ``values``). Explicit
    boolean masks are no longer accepted for clean TPM because they cannot
    encode the canonical ribosomal-vs-other-technical 16/9 split.

    THREE-compartment normalization — force the **ribosomal-protein** block to
    16%, the **other-technical** block to 9%, and the kept **biological** block
    to 75% of the 1e6 budget. The censored blocks use one fixed Treehouse PolyA
    reference composition instead of preserving assay-specific technical-RNA
    ratios. The biological block is renormalized from each input sample, so its
    relative expression is preserved. Separating the two fixed technical
    budgets prevents one compartment's cross-sample/pipeline variation from
    bleeding into the other; the constant 750k biological budget makes the
    resulting biological clean-TPM comparable across samples.

    ``censored_fill`` accepts only ``"fixed_fraction"`` (the single clean-TPM
    contract); the legacy ``"zero"`` / ``"reference"`` / ``"typical"`` modes were
    removed. Fraction overrides are rejected instead of defining alternate
    clean-TPM semantics. Strict technical-RNA masks still live in
    :func:`technical_rna_mask`, which is a different operation.
    """
    if censored_fill != "fixed_fraction":
        raise ValueError(
            "clean_tpm_matrix only supports the single clean-TPM contract "
            f"censored_fill='fixed_fraction' (got {censored_fill!r}); the legacy "
            "zero / reference / typical modes were removed.")
    if removable is not None:
        raise ValueError(
            "clean_tpm_matrix no longer accepts an explicit removable mask; "
            "pass gene_table so the canonical 16/9/75 compartments can be "
            "derived from the shared censored-gene table")
    if gene_table is None:
        raise ValueError("clean_tpm_matrix needs a gene_table")
    if technical_fraction != TECHNICAL_FRACTION:
        raise ValueError(
            "clean_tpm_matrix technical_fraction is deprecated: clean TPM always "
            "uses the canonical 16% ribosomal / 9% other-technical / 75% "
            "biological budget")
    if (
        ribosomal_protein_fraction != RIBOSOMAL_PROTEIN_FRACTION
        or other_technical_fraction != OTHER_TECHNICAL_FRACTION
    ):
        raise ValueError(
            "clean_tpm_matrix fraction knobs are deprecated: clean TPM always "
            "uses the canonical 16% ribosomal / 9% other-technical / 75% "
            "biological budget")
    return _oncoref_clean_tpm(values, gene_table)


# ---------- cross-source transforms (#293) ----------
#
# Absolute clean TPM is NOT comparable across quantification pipelines (Toil/
# RSEM vs GDC/STAR): the per-gene offset is gene-specific and multiplicative
# (genome-wide median ~1.7x), so renormalizing to 1e6 doesn't fix it. But
# *rank* is preserved (log2(TPM+1) rank r~0.99). The documented rule:
#   - within a source: absolute clean TPM is fine;
#   - across sources:  compare in rank/z space (below), never average raw TPM
#     across pipelines.


def rank_normalize(values):
    """Within-sample percentile rank per gene (0-100), pipeline-robust (#293).

    ``values`` is genes (rows) × samples (cols); each column is ranked
    independently so a gene's value is its percentile among that sample's genes.
    On paired GDC-vs-Treehouse samples this agreed to within ~0.2 percentile
    points — the right representation for "is this gene high in this sample?"
    across pipelines (loses absolute units). NaNs are left as NaN."""
    import pandas as pd

    values = values if isinstance(values, pd.DataFrame) else pd.DataFrame(values)
    num = values.apply(pd.to_numeric, errors="coerce")
    return num.rank(axis=0, pct=True) * 100.0


def zscore_normalize(values, *, log: bool = True):
    """Within-sample z-score per gene, on log2(x+1) by default (#293).

    ``values`` is genes × samples; each column is standardized
    ``(x - mean) / std`` independently (population std, ddof=0). With
    ``log=True`` (default) the standardization is on ``log2(values + 1)`` — the
    recommended continuous representation for cross-source pooling (paired
    GDC-vs-Treehouse agreed to within ~0.1 sd). Measured values in
    zero-variance columns map to 0; missing measurements remain missing,
    including in entirely unmeasured columns.
    """
    import numpy as np
    import pandas as pd

    values = values if isinstance(values, pd.DataFrame) else pd.DataFrame(values)
    x = values.apply(pd.to_numeric, errors="coerce")
    if log:
        x = pd.DataFrame(np.log2(x + 1.0), index=x.index, columns=x.columns)
    mean = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    z = x.sub(mean, axis=1)
    # Constant measured values already have a zero centered numerator. Use a
    # unit divisor only for those columns, without filling unmeasured cells.
    safe = std.replace(0.0, 1.0)
    return z.div(safe, axis=1)


# ---------- conversions ----------


def renormalize_to_million(
    df,
    *,
    value_cols: Iterable[str] | None = None,
):
    """Rescale each expression column so its non-NaN sum equals 10⁶.

    Missing measurements stay missing. Infinite totals raise ValueError. Use this after
    :func:`normalize_expression` if you also want the post-filter total
    pinned at exactly 10⁶ (the standard TPM convention). The default
    technical-RNA normalization preserves the *input* total, which may
    or may not already be 10⁶ depending on how the upstream quantifier
    handled denominator features.
    """
    import pandas as pd

    if df is None:
        return None, {"applied": False, "reason": "no table", "columns": {}}
    out = df.copy()
    if value_cols is None:
        value_cols = [c for c in out.columns if _is_expression_value_col(c)]
    value_cols = [str(c) for c in value_cols if str(c) in out.columns]
    if not value_cols:
        return out, {
            "applied": False,
            "reason": "no expression value columns",
            "columns": {},
        }

    columns = {}
    any_applied = False
    for col in value_cols:
        vals = pd.to_numeric(out[col], errors="coerce")
        col_sum = float(vals.sum())
        if not math.isfinite(col_sum):
            raise ValueError(f"Non-finite expression total in column {col!r}")
        columns[col] = {"input_sum": col_sum}
        if col_sum <= 0:
            columns[col]["scale"] = 1.0
            continue
        scale = 1e6 / col_sum
        out[col] = vals * scale
        columns[col]["scale"] = scale
        output_sum = float(out[col].sum())
        if not math.isfinite(scale) or not math.isfinite(output_sum):
            raise ValueError(f"Non-finite rescaling result in column {col!r}")
        columns[col]["output_sum"] = output_sum
        any_applied = True
    return out, {
        "applied": any_applied,
        "reason": "rescaled to TPM convention (sum = 1e6)" if any_applied else "no positive column sums",
        "columns": columns,
        "value_cols": value_cols,
    }


def fpkm_to_tpm(
    df,
    *,
    value_cols: Iterable[str] | None = None,
):
    """Convert FPKM-scale expression columns to TPM by per-column rescaling.

    For each column, ``TPM_i = FPKM_i / sum(FPKM_j) * 1e6`` over rows
    with a finite value. Pair this with :func:`normalize_expression` to
    drop technical-RNA features before renormalizing — the standard
    flow is:

        1. :func:`fpkm_to_tpm` — convert quantifier output to TPM scale.
        2. ``trufflepig.expression_qc.raw_qc_profile`` (analysis layer) —
           record raw rRNA / mt / top-k composition for the report
           before any filtering.
        3. :func:`normalize_expression` — drop technical RNA and
           renormalize the remaining mass.
        4. :func:`renormalize_to_million` (optional) — pin the
           post-filter total at exactly 10⁶.

    This is mathematically identical to :func:`renormalize_to_million`
    but takes an FPKM-named argument and exists as a self-documenting
    entry point in the pipeline.
    """
    return renormalize_to_million(df, value_cols=value_cols)


def _default_fpkm_value_cols(
    df,
    *,
    source_prefix: str,
    source_suffix: str,
) -> list[str]:
    return [
        str(c) for c in df.columns
        if str(c).startswith(source_prefix) or str(c).endswith(source_suffix)
    ]


def _tpm_target_col_from_fpkm(
    source_col: str,
    *,
    source_prefix: str,
    target_prefix: str,
    source_suffix: str,
    target_suffix: str,
) -> str:
    if source_col.startswith(source_prefix):
        return target_prefix + source_col[len(source_prefix):]
    if source_col.endswith(source_suffix):
        return source_col[:-len(source_suffix)] + target_suffix
    return target_prefix + source_col


def add_tpm_columns_from_fpkm(
    df,
    *,
    value_cols: Iterable[str] | None = None,
    source_prefix: str = "FPKM_",
    target_prefix: str = "TPM_",
    source_suffix: str = "_FPKM",
    target_suffix: str = "_TPM",
    overwrite: bool = False,
):
    """Append TPM-scale companion columns for FPKM columns.

    The source FPKM columns are preserved. Each selected column is
    independently rescaled to sum to 10⁶, then written to a target
    column whose name is derived by replacing ``source_prefix`` with
    ``target_prefix`` or ``source_suffix`` with ``target_suffix``. For
    example, ``FPKM_BRCA`` becomes ``TPM_BRCA`` and ``BRCA_FPKM``
    becomes ``BRCA_TPM``.

    This is useful for reference tables where raw FPKM should remain
    available for provenance, while downstream analysis wants a
    deterministic TPM-scale view. Existing target columns are left
    unchanged unless ``overwrite=True``.
    """
    if df is None:
        return None, {"applied": False, "reason": "no table", "columns": {}}

    out = df.copy()
    if value_cols is None:
        value_cols = _default_fpkm_value_cols(
            out,
            source_prefix=source_prefix,
            source_suffix=source_suffix,
        )
    value_cols = list(dict.fromkeys(str(c) for c in value_cols if str(c) in out.columns))
    if not value_cols:
        return out, {
            "applied": False,
            "reason": "no FPKM expression value columns",
            "columns": {},
        }

    target_by_source: dict[str, str] = {}
    sources_by_target: dict[str, list[str]] = {}
    for source_col in value_cols:
        target_col = _tpm_target_col_from_fpkm(
            source_col,
            source_prefix=source_prefix,
            target_prefix=target_prefix,
            source_suffix=source_suffix,
            target_suffix=target_suffix,
        )
        target_by_source[source_col] = target_col
        sources_by_target.setdefault(target_col, []).append(source_col)

    collisions = {
        target_col: srcs
        for target_col, srcs in sources_by_target.items()
        if len(srcs) > 1
    }
    if collisions:
        details = "; ".join(
            f"{target!r} <- {', '.join(repr(s) for s in srcs)}"
            for target, srcs in collisions.items()
        )
        raise ValueError(
            "Multiple FPKM source columns map to the same TPM target column: "
            f"{details}. Rename or pass distinct source columns."
        )

    import pandas as pd

    converted, record = fpkm_to_tpm(out, value_cols=value_cols)
    columns = {}
    new_cols = {}
    for source_col in value_cols:
        target_col = target_by_source[source_col]
        if target_col in out.columns and not overwrite:
            columns[source_col] = {
                "target_column": target_col,
                "skipped": True,
                "reason": "target column already exists",
            }
            continue
        if target_col in out.columns:
            out[target_col] = converted[source_col]
        else:
            new_cols[target_col] = converted[source_col]
        columns[source_col] = {
            "target_column": target_col,
            **record.get("columns", {}).get(source_col, {}),
        }
    if new_cols:
        out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)

    return out, {
        "applied": bool(columns),
        "reason": "added TPM companion columns from FPKM columns",
        "columns": columns,
        "source_prefix": source_prefix,
        "target_prefix": target_prefix,
        "source_suffix": source_suffix,
        "target_suffix": target_suffix,
    }


def percentile_rank_expression(
    df,
    *,
    value_cols: Iterable[str] | None = None,
):
    """Map expression columns to within-column percentile ranks (0–100)."""
    import pandas as pd

    if df is None:
        return None, {"applied": False, "reason": "no table", "columns": {}}
    out = df.copy()
    if value_cols is None:
        value_cols = [c for c in out.columns if _is_expression_value_col(c)]
    value_cols = [str(c) for c in value_cols if str(c) in out.columns]
    if not value_cols:
        return out, {
            "applied": False,
            "reason": "no expression value columns",
            "columns": {},
        }

    columns = {}
    for col in value_cols:
        vals = pd.to_numeric(out[col], errors="coerce")
        out[col] = vals.rank(pct=True) * 100
        ranked = out[col].dropna()
        columns[col] = {
            "n_ranked": int(ranked.shape[0]),
            "min": float(ranked.min()) if not ranked.empty else None,
            "max": float(ranked.max()) if not ranked.empty else None,
        }
    return out, {
        "applied": True,
        "reason": "converted expression columns to percentile ranks",
        "columns": columns,
        "value_cols": value_cols,
    }


def _housekeeping_panel_ensembl_ids(panel: Iterable[str] | None = None) -> set[str]:
    """Unversioned ENSG IDs for the housekeeping panel."""
    if panel is not None:
        return {str(s).split(".", 1)[0].strip() for s in panel if str(s).strip()}
    from pirlygenes import housekeeping_gene_ids

    return {str(s).split(".", 1)[0].strip() for s in housekeeping_gene_ids() if str(s).strip()}


def tpm_to_housekeeping_normalized(
    df,
    *,
    label_col: str = "Symbol",
    id_col: str | None = "Ensembl_Gene_ID",
    value_cols: Iterable[str] | None = None,
    panel: Iterable[str] | None = None,
    panel_ids: Iterable[str] | None = None,
    panel_name: str | None = None,
    pseudocount: float = 0.1,
    min_hk_positive_genes: int = 5,
    min_hk_positive_fraction: float = 0.5,
    reference_profile=None,
    method: str | None = None,
):
    """Divide each expression column by a housekeeping-panel size factor.

    This is a compatibility wrapper over
    :func:`oncoref.normalization.tpm_to_housekeeping_normalized`. pirlygenes keeps
    the public function name and active-panel data API, but the normalization
    arithmetic and record schema live in oncoref. Matching is ENSG-first: the
    default panel is :func:`pirlygenes.housekeeping_gene_ids`, and custom panels
    should be passed as ``panel_ids``.

    oncoref's default method is **median-of-ratios**: each column's size factor is
    the median of ``sample_tpm[g] / reference_tpm[g]`` over the housekeeping genes,
    against a reference profile (the HPA-derived clean-TPM housekeeping profile by
    default; pirlygenes' active panel *is* that profile's 30 genes). Pass
    ``reference_profile`` to normalize against a custom panel, or
    ``method="legacy_geomean"`` for the old geNorm-style denominator (audits only).

    Output values sit on the reference-profile scale (a gene at its reference level
    reads ~its reference TPM), not a unit baseline. Thresholds are panel-dependent;
    prefer clean TPM, log1p(clean TPM), or percentile-rank clean TPM when the
    analysis needs an absolute, compressed, or rank-only expression space.
    """
    # oncoref-only knobs, forwarded to every delegation below. Left absent (not
    # None) so oncoref's own defaults (median_of_ratios + default reference
    # profile) apply unless the caller overrides them.
    _oncoref_extra: dict = {}
    if reference_profile is not None:
        _oncoref_extra["reference_profile"] = reference_profile
    if method is not None:
        _oncoref_extra["method"] = method
    if panel is not None and panel_ids is None:
        raw_panel = [str(s).strip() for s in panel if str(s).strip()]
        if raw_panel and all(s.split(".", 1)[0].upper().startswith("ENSG") for s in raw_panel):
            panel_ids = raw_panel
        else:
            raise ValueError(
                "tpm_to_housekeeping_normalized uses Ensembl ID housekeeping panels; "
                "pass panel_ids instead of symbol-based panel"
            )
    if df is not None and value_cols is None:
        value_cols = [c for c in df.columns if _is_expression_value_col(c)]
    effective_panel_ids = _housekeeping_panel_ensembl_ids(panel_ids)
    effective_panel_name = panel_name or (
        "custom" if panel_ids is not None else "pirlygenes_active_housekeeping"
    )
    if df is None or not (id_col and id_col in df.columns):
        return _oncoref_tpm_to_housekeeping_normalized(
            df,
            label_col=label_col,
            id_col=id_col,
            value_cols=value_cols,
            panel_ids=effective_panel_ids,
            panel_name=effective_panel_name,
            pseudocount=pseudocount,
            **_oncoref_extra,
        )

    import numpy as np
    import pandas as pd

    if not 0 <= float(min_hk_positive_fraction) <= 1:
        raise ValueError("min_hk_positive_fraction must be between 0 and 1")
    if int(min_hk_positive_genes) < 0:
        raise ValueError("min_hk_positive_genes must be non-negative")

    value_cols = [str(c) for c in (value_cols or []) if str(c) in df.columns]
    if not value_cols:
        return _oncoref_tpm_to_housekeeping_normalized(
            df,
            label_col=label_col,
            id_col=id_col,
            value_cols=value_cols,
            panel_ids=effective_panel_ids,
            panel_name=effective_panel_name,
            pseudocount=pseudocount,
            **_oncoref_extra,
        )

    panel_rows = (
        df[id_col].fillna("").astype(str).str.split(".").str[0].str.strip()
        .isin(effective_panel_ids)
    )
    n_panel_present = int(panel_rows.sum())
    if n_panel_present == 0:
        return _oncoref_tpm_to_housekeeping_normalized(
            df,
            label_col=label_col,
            id_col=id_col,
            value_cols=value_cols,
            panel_ids=effective_panel_ids,
            panel_name=effective_panel_name,
            pseudocount=pseudocount,
            **_oncoref_extra,
        )

    delegate_cols: list[str] = []
    skipped_columns: dict[str, dict] = {}
    for col in value_cols:
        hk_vals = pd.to_numeric(df.loc[panel_rows, col], errors="coerce").dropna()
        required_positive = min(
            int(len(hk_vals)),
            max(
                int(min_hk_positive_genes),
                int(np.ceil(int(len(hk_vals)) * float(min_hk_positive_fraction))),
            ),
        )
        positive_hk = hk_vals[hk_vals > 0]
        n_positive = int(len(positive_hk))
        if hk_vals.empty or n_positive < required_positive:
            skipped_columns[col] = {
                "applied": False,
                "denominator": 0.0,
                "panel_genes_present": n_panel_present,
                "panel_genes_measured": int(len(hk_vals)),
                "panel_genes_detected": n_positive,
                "panel_genes_zero": int((hk_vals == 0).sum()),
                "min_hk_positive_required": required_positive,
                "reason": (
                    "no measured HK values"
                    if hk_vals.empty
                    else "insufficient positive HK genes"
                ),
            }
            continue
        delegate_cols.append(col)

    if not skipped_columns:
        return _oncoref_tpm_to_housekeeping_normalized(
            df,
            label_col=label_col,
            id_col=id_col,
            value_cols=value_cols,
            panel_ids=effective_panel_ids,
            panel_name=effective_panel_name,
            pseudocount=pseudocount,
            **_oncoref_extra,
        )

    if delegate_cols:
        out, record = _oncoref_tpm_to_housekeeping_normalized(
            df,
            label_col=label_col,
            id_col=id_col,
            value_cols=delegate_cols,
            panel_ids=effective_panel_ids,
            panel_name=effective_panel_name,
            pseudocount=pseudocount,
            **_oncoref_extra,
        )
    else:
        out = df.copy()
        record = {
            "applied": False,
            "reason": "insufficient positive HK genes",
            "panel": effective_panel_name,
            "columns": {},
            "value_cols": [],
            "panel_genes_present": n_panel_present,
        }

    record = dict(record)
    existing_columns = record.get("columns")
    merged_columns = dict(existing_columns) if isinstance(existing_columns, dict) else {}
    merged_columns.update(skipped_columns)
    record["columns"] = merged_columns
    record["value_cols"] = value_cols
    if skipped_columns and not delegate_cols:
        record["reason"] = "insufficient positive HK genes"
    return out, record


__all__ = [
    "normalize_expression",
    "normalize_technical_rna_columns",
    "normalize_technical_rna_long_table",
    "renormalize_to_million",
    "fpkm_to_tpm",
    "add_tpm_columns_from_fpkm",
    "percentile_rank_expression",
    "tpm_to_housekeeping_normalized",
    "technical_rna_mask",
    "clean_tpm_removal_mask",
    "clean_tpm_matrix",
]
