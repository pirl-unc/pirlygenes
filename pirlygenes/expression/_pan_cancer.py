# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pan-cancer expression matrix, single-cancer/enriched-gene accessors,
HPA single-cell cell-type reference, and ESTIMATE signatures."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from types import MappingProxyType
from typing import Iterable, Optional, Sequence

import pandas as pd

from ..load_dataset import get_data
from .normalize import (
    add_tpm_columns_from_fpkm,
    normalize_expression,
    percentile_rank_expression,
)
from ._reference_catalog import (
    _REFERENCE_NORMALIZE_ALIASES,
    _has_cancer_reference,
    _resolve_expression_reference_code,
)
from ._reference_expression import cancer_reference_expression
from ._transforms import (
    _VALUE_COL_PREFIXES,
    _accessor_attr,
    _apply_pipeline,
    canonicalize_expression_gene_rows,
    log1p_transform,
    normalize_to_housekeeping,
)


_PAN_ANALYSIS_VALUE_COL_PREFIXES = ("nTPM_", "TPM_")
_PAN_NORMALIZED_SUFFIXES = {
    "tpm_clean": "clean",
    "tpm_log1p": "log1p",
    "tpm_clean_log1p": "clean_log1p",
    "hk": "hk",
    "percentile": "percentile",
}
_PAN_NORMALIZE_DEPENDENCIES = {
    "tpm_clean": ("tpm",),
    "tpm_log1p": ("tpm",),
    "tpm_clean_log1p": ("tpm_clean",),
    "hk": ("tpm",),
    "percentile": ("tpm",),
}
_PAN_NORMALIZED_VALUE_COL_PREFIXES = tuple(
    f"{prefix}{suffix}_"
    for prefix in _PAN_ANALYSIS_VALUE_COL_PREFIXES
    for suffix in _PAN_NORMALIZED_SUFFIXES.values()
)


def _pan_analysis_value_cols(df: pd.DataFrame) -> list[str]:
    """TPM-scale columns used by pan-cancer normalization presets."""
    return [
        c for c in df.columns
        if c.startswith(_PAN_ANALYSIS_VALUE_COL_PREFIXES)
        and not c.startswith(_PAN_NORMALIZED_VALUE_COL_PREFIXES)
    ]


def _pan_normalized_col_name(col: str, normalize: str) -> str:
    """Internal name for an added normalized TPM/nTPM analysis column."""
    if normalize == "tpm_clean_log1p":
        for prefix in ("nTPM_clean_", "TPM_clean_"):
            if col.startswith(prefix):
                return f"{prefix}log1p_{col[len(prefix):]}"
    suffix = _PAN_NORMALIZED_SUFFIXES[normalize]
    for prefix in _PAN_ANALYSIS_VALUE_COL_PREFIXES:
        if col.startswith(prefix):
            return f"{prefix}{suffix}_{col[len(prefix):]}"
    return f"{col}_{suffix}"


def _add_pan_normalized_value_cols(
    df: pd.DataFrame,
    normalized_df: pd.DataFrame,
    value_cols: Sequence[str],
    normalize: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Add normalized TPM/nTPM analysis columns without overwriting inputs.

    Every derived column preserves its source column's availability mask.  In
    particular, ``normalize_expression(..., censored_fill="fixed_fraction")``
    fills missing inputs with zero internally; restoring the mask here keeps an
    unavailable rollup value distinct from a measured biological zero.
    """
    new_cols: dict[str, pd.Series] = {}
    target_cols = []
    for col in value_cols:
        target = _pan_normalized_col_name(col, normalize)
        new_cols[target] = normalized_df[col].mask(df[col].isna())
        target_cols.append(target)
    if not new_cols:
        return df.copy(), target_cols
    existing = [col for col in target_cols if col in df.columns]
    if existing:
        out = df.copy()
        for col in existing:
            out[col] = new_cols.pop(col)
        if new_cols:
            out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
        return out, target_cols
    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, target_cols


def _pan_public_col_name(col: str) -> str:
    """Map internal unit-prefix columns to public entity-suffix columns."""
    prefix_to_suffix = (
        ("nTPM_clean_log1p_", "_nTPM_clean_log1p"),
        ("TPM_clean_log1p_", "_TPM_clean_log1p"),
        ("nTPM_log1p_", "_nTPM_log1p"),
        ("TPM_log1p_", "_TPM_log1p"),
        ("nTPM_percentile_", "_nTPM_percentile"),
        ("TPM_percentile_", "_TPM_percentile"),
        ("nTPM_clean_", "_nTPM_clean"),
        ("TPM_clean_", "_TPM_clean"),
        ("nTPM_hk_", "_nTPM_hk"),
        ("TPM_hk_", "_TPM_hk"),
        ("nTPM_", "_nTPM"),
        ("FPKM_", "_FPKM"),
        ("TPM_", "_TPM"),
    )
    for prefix, suffix in prefix_to_suffix:
        if col.startswith(prefix):
            return f"{col[len(prefix):]}{suffix}"
    return col


def _rename_pan_expression_columns_entity_first(df: pd.DataFrame) -> pd.DataFrame:
    """Return the public pan-cancer column schema.

    The packaged CSV and internal normalization pipeline use unit-prefix
    names. The accessor returns entity-first names for readability.
    """
    return df.rename(columns={c: _pan_public_col_name(c) for c in df.columns})


PAN_CANCER_ROLLUP_MEMBERS = MappingProxyType({
    "BTC": ("CHOL", "GBC"),
    "CRC": ("COAD", "READ"),
    "NET": ("NET_PANCREAS", "NET_MIDGUT", "NET_RECTAL", "NET_LUNG"),
    "NSCLC": ("LUAD", "LUSC"),
    "SGC": ("ADCC", "ACINIC"),
})


@lru_cache(maxsize=1)
def _load_pan_rollup_frame() -> pd.DataFrame:
    """Read the small persisted pan-cancer rollup artifact.

    The artifact is baked from oncoref's selected source for each member cohort
    (see ``scripts/generate_pan_cancer_expression_rollups.py``), canonicalized
    before pooling, and shipped in the wheel. This avoids both an eager scan of
    the multi-million-row reference summary and the gene-wise source fallback
    that a generic all-source cohort pivot would introduce.
    """
    rollups = _accessor_attr("get_data", get_data)(
        "pan-cancer-expression-rollups", copy=False
    )
    value_cols = [f"TPM_{code}" for code in PAN_CANCER_ROLLUP_MEMBERS]
    missing = [
        col
        for col in ["Ensembl_Gene_ID", *value_cols]
        if col not in rollups.columns
    ]
    if missing:
        raise ValueError(
            "pan-cancer-expression-rollups has an invalid schema; missing "
            f"{missing!r}"
        )
    return canonicalize_expression_gene_rows(
        rollups,
        value_cols=value_cols,
    )


def _pan_computed_rollup_frame() -> pd.DataFrame:
    """Return canonical ENSG + persisted complete-member raw-TPM rollups."""
    return _load_pan_rollup_frame()


@lru_cache(maxsize=1)
def _pan_source_reference_frame() -> pd.DataFrame:
    """Canonical raw matrix containing only independent source cohorts."""
    raw = _accessor_attr("get_data", get_data)(
        "pan-cancer-expression", copy=False
    )
    id_cols = {"Ensembl_Gene_ID", "Symbol"}
    value_cols = [col for col in raw.columns if col not in id_cols]
    raw = canonicalize_expression_gene_rows(raw, value_cols=value_cols)
    raw, _ = add_tpm_columns_from_fpkm(raw)
    return raw


@lru_cache(maxsize=2)
def _pan_reference_frame(
    include_computed_rollups: bool = False,
) -> pd.DataFrame:
    """Canonical raw pan-cancer matrix via the oncoref compatibility adapter.

    The version-pinned pirlygenes pan matrix remains the fast persisted source.
    We canonicalize it with oncoref's delegated alias map, sum duplicate linear
    loci, and derive deterministic TPM companions. Four persisted rollups baked
    from oncoref's selected sources are joined only when explicitly requested.
    Keeping computed aggregates out of the default frame prevents them from
    silently becoming extra independent observations in downstream code that
    enumerates every ``*_TPM`` column.

    This produces oncoref's canonical semantics without its eager
    multi-million-row summary scan or a runtime dependency on oncoref's
    separate expression data bundle.
    """
    raw = _pan_source_reference_frame()
    if not include_computed_rollups:
        return raw
    return raw.merge(
        _pan_computed_rollup_frame(),
        on="Ensembl_Gene_ID",
        how="left",
        sort=False,
    )


_VALID_NORMALIZE_PAN = (
    "tpm",
    "tpm_clean",
    "tpm_log1p",
    "tpm_clean_log1p",
    "hk",
    "housekeeping",
    "percentile",
)
_VALID_NORMALIZE_PAN_DISPLAY = _VALID_NORMALIZE_PAN


def _canonical_pan_normalize_token(token: str) -> str:
    """Normalize public tokens onto the internal short names."""
    token = token.lower()
    if token == "housekeeping":
        return "hk"
    return token


def _resolve_pan_normalize_modes(
    normalize: Optional[str | Sequence[str]],
) -> list[str]:
    """Canonicalize ``normalize=`` into an ordered, dependency-expanded list."""
    if normalize is None:
        requested: list[str] = []
    elif isinstance(normalize, str):
        requested = [normalize]
    else:
        requested = list(normalize)

    canonical_requested: list[str] = []
    for token in requested:
        if not isinstance(token, str):
            raise ValueError(
                "normalize must be None, a string, or a sequence of strings; "
                f"got element {token!r}"
            )
        canonical = _canonical_pan_normalize_token(token)
        if canonical not in {
            "tpm",
            "tpm_clean",
            "tpm_log1p",
            "tpm_clean_log1p",
            "hk",
            "percentile",
        }:
            raise ValueError(
                "normalize must be None, a string, or a sequence containing "
                f"{_VALID_NORMALIZE_PAN_DISPLAY!r}; got {token!r}"
            )
        canonical_requested.append(canonical)

    out: list[str] = []

    def add_with_deps(mode: str) -> None:
        for dep in _PAN_NORMALIZE_DEPENDENCIES.get(mode, ()):
            add_with_deps(dep)
        if mode not in out:
            out.append(mode)

    for mode in canonical_requested:
        add_with_deps(mode)
    return out


_PAN_NORMALIZED_FRAME_CACHE: OrderedDict[
    tuple, tuple[pd.DataFrame, pd.DataFrame, list[str]]
] = OrderedDict()
_PAN_NORMALIZED_CACHE_MAXSIZE = 16


# ---------- accessors: pan-cancer expression ----------


def pan_cancer_expression(
    genes: Optional[Iterable[str]] = None,
    normalize: Optional[str | Sequence[str]] = "tpm_clean",
    *,
    include_computed_rollups: bool = False,
    log_transform: bool = False,
    drop_technical_rna: bool = False,
    collapse_cdna_identical: bool = False,
    collapse_protein_identical: bool = False,
) -> pd.DataFrame:
    """Wide-form expression across HPA normal tissues + TCGA cancer types.

    50 normal tissues from HPA v23 consensus (``<tissue>_nTPM`` columns)
    plus 33 TCGA cancer types from HPA pathology + GDC/STAR reprocessing
    (``<code>_FPKM`` in native units with deterministic ``<code>_TPM``
    companions). By default the view contains only these independent source
    cohorts. Set ``include_computed_rollups=True`` to add five computed tumor
    rollups (``BTC``/``CRC``/``NET``/``NSCLC``/``SGC``), built from complete,
    sample-weighted TPM cohort medians. Rollups have ``<code>_TPM`` but no
    synthetic FPKM. TPM and every requested analysis derivative are available
    uniformly across the included tumor entities; FPKM is retained only as
    source provenance where it actually exists.

    An oncoref compatibility adapter canonicalizes the version-pinned local
    matrix with oncoref's alias map, collapses duplicate loci, and composes the
    TPM-only rollups from pirlygenes' selected-source rollup artifact. All
    normalization below runs locally on that canonical data, so this view stays
    identical in method to :func:`cancer_reference_expression` without an eager
    scan of oncoref's separate reference-summary bundle. See
    :func:`_pan_reference_frame`.

    Parameters
    ----------
    genes
        Optional iterable of gene symbols or Ensembl IDs to subset to.
    normalize
        Normalization mode or list of modes. Modes are additive and may be
        combined; dependencies are inserted automatically. ``"TPM"`` and
        ``"tpm"`` are equivalent.

        - ``"tpm_clean"`` (default) — start from the uniform TPM/nTPM
          analysis columns (including any explicitly requested computed
          rollups), then add
          ``<tissue>_nTPM_clean`` and ``<code>_TPM_clean`` columns with
          mtDNA / NUMT / rRNA / MALAT1+NEAT1 rows zeroed
          and each column's sum pinned back to 10⁶. This is the
          recommended view for analysis: every normalized analysis
          column on the same scale, technical-RNA denominator drift
          removed. Base ``<tissue>_nTPM`` and ``<code>_TPM`` columns,
          plus raw ``<code>_FPKM`` columns, remain unchanged.
        - ``None`` — raw/provenance view: raw TCGA ``<code>_FPKM``
          values, HPA ``<tissue>_nTPM`` values, deterministic TCGA
          ``<code>_TPM`` companions, and any explicitly requested TPM-only
          computed rollups are preserved. No artifact-gene cleanup, HK
          scaling, percentile-rank, or log transform is applied.
        - ``"tpm"`` / ``"TPM"`` — the uniform tumor-analysis view: every
          included tumor entity has ``<code>_TPM``; raw TCGA FPKM provenance
          remains available where present.
        - ``"tpm_log1p"`` — add ``<tissue>_nTPM_log1p`` and
          ``<code>_TPM_log1p`` columns using natural ``log1p`` over the
          TPM-scale analysis columns. Implies ``"tpm"``.
        - ``"hk"`` or ``"housekeeping"`` — add
          ``<tissue>_nTPM_hk`` and ``<code>_TPM_hk`` columns divided by
          their median-of-ratios housekeeping size factor. Implies ``"tpm"``.
        - ``"percentile"`` — within-column percentile rank (0–100),
          added as ``<tissue>_nTPM_percentile`` and
          ``<code>_TPM_percentile`` columns. Implies ``"tpm"``.
        - ``"tpm_clean_log1p"`` — first add clean TPM/nTPM columns, then
          add natural-log ``<tissue>_nTPM_clean_log1p`` and
          ``<code>_TPM_clean_log1p`` columns. Implies ``"tpm_clean"``.

        For example, ``normalize=["tpm_clean", "hk", "percentile"]``
        adds clean, housekeeping, and percentile columns in one call.
    include_computed_rollups
        Include the five TPM-only aggregate tumor references. Defaults to
        ``False`` so code that enumerates every ``*_TPM`` column receives only
        independent source cohorts. Use ``True`` when an aggregate itself is
        the intended target. Each rollup is emitted only after oncoref backs
        every required member; for example, BTC combines CHOL and GBC rather
        than allowing CHOL to masquerade as pan-biliary expression.
    log_transform
        Apply ``log2(x + 1)`` to value columns after any normalization.
    drop_technical_rna
        Drop mtDNA / NUMT / rRNA / nuclear-retained-lncRNA rows entirely
        (uses :func:`filter_technical_rna`). Distinct from
        ``normalize="tpm_clean"``: this removes rows, while
        ``"tpm_clean"`` zeroes them in added ``*_clean`` columns. See
        Boundary note in the module docstring.
    collapse_cdna_identical / collapse_protein_identical
        Collapse identical loci into one row per proteoform (same dual-identifier
        contract as :func:`cancer_reference_expression`), summed in linear space
        BEFORE any clean/log/percentile column is generated. At most one may be
        True. Regardless of these flags the result always carries the gene-view
        bridge columns ``Proteoform_ID`` (the proteoform each gene folds to — group
        by it to roll up) and ``Member_Ensembl_Gene_IDs`` (constituent ENSGs), so
        the gene/proteoform duality is uniform across accessors.

    Returns
    -------
    pd.DataFrame
        Defensive copy — safe to mutate.
    """
    normalize_modes = _resolve_pan_normalize_modes(normalize)
    if "tpm" not in normalize_modes:
        normalize_modes.insert(0, "tpm")

    # Proteoform duality (uniform with cancer_reference_expression): always add the
    # gene-view Proteoform_ID / Member_Ensembl_Gene_IDs bridge columns; optionally
    # collapse identical loci in LINEAR space here, BEFORE any clean/log/percentile
    # column is generated, so the summed proteoform values then normalise correctly.
    if collapse_cdna_identical and collapse_protein_identical:
        raise ValueError("set at most one of collapse_cdna_identical / "
                         "collapse_protein_identical")
    _collapse_kind = ("cdna" if collapse_cdna_identical
                      else "protein" if collapse_protein_identical else None)
    if _collapse_kind and genes is not None:
        from .protein_groups import fold_ids, fold_symbols

        genes = sorted(set(map(str, genes))
                       | set(fold_symbols(genes, kind=_collapse_kind))
                       | set(fold_ids(genes, kind=_collapse_kind)))

    # Cache the deterministic proteoform + normalized base view keyed on the
    # identity of _pan_reference_frame(include_computed_rollups). Any test that
    # clears or stubs _pan_reference_frame gets a fresh base frame identity and
    # automatically rebuilds.
    base_frame = _pan_reference_frame(include_computed_rollups)
    cache_key = (
        bool(include_computed_rollups),
        _collapse_kind,
        tuple(normalize_modes),
    )
    cached_entry = _PAN_NORMALIZED_FRAME_CACHE.get(cache_key)
    if cached_entry is not None and cached_entry[0] is base_frame:
        _PAN_NORMALIZED_FRAME_CACHE.move_to_end(cache_key)
        df, pipeline_value_cols = cached_entry[1], cached_entry[2]
    else:
        df = base_frame.copy()
        if _collapse_kind:
            from .protein_groups import collapse_wide

            _linear = [c for c in df.columns if c.startswith(_VALUE_COL_PREFIXES)]
            df = collapse_wide(df, value_cols=_linear, kind=_collapse_kind)
        else:
            from .protein_groups import add_proteoform_columns

            df = add_proteoform_columns(df)
        analysis_value_cols = _pan_analysis_value_cols(df)

        generated_value_cols: list[str] = []
        value_cols_by_mode: dict[str, list[str]] = {}
        for mode in normalize_modes:
            if mode == "tpm":
                continue
            if mode == "tpm_clean":
                # ONE clean TPM everywhere: the fixed_fraction 16/9/75 contract,
                # identical to cancer_reference_expression. (Was the legacy zero
                # drop-and-renormalize, which kept ribosomal proteins in biology and
                # inflated the biological budget to 1e6 — a different, non-comparable
                # "clean" than the reference table used.)
                normalized_df, _ = normalize_expression(
                    df,
                    label_col="Symbol",
                    id_col="Ensembl_Gene_ID",
                    value_cols=analysis_value_cols,
                    censored_fill="fixed_fraction",
                )
                source_cols = analysis_value_cols
            elif mode == "tpm_log1p":
                normalized_df = log1p_transform(
                    df, value_cols=analysis_value_cols,
                )
                source_cols = analysis_value_cols
            elif mode == "tpm_clean_log1p":
                clean_value_cols = value_cols_by_mode.get("tpm_clean", [])
                normalized_df = log1p_transform(
                    df, value_cols=clean_value_cols,
                )
                source_cols = clean_value_cols
            elif mode == "hk":
                normalized_df = normalize_to_housekeeping(
                    df, value_cols=analysis_value_cols,
                )
                source_cols = analysis_value_cols
            elif mode == "percentile":
                normalized_df, _ = percentile_rank_expression(
                    df, value_cols=analysis_value_cols,
                )
                source_cols = analysis_value_cols
            else:  # pragma: no cover - guarded by _resolve_pan_normalize_modes
                continue
            df, new_cols = _add_pan_normalized_value_cols(
                df, normalized_df, source_cols, mode,
            )
            value_cols_by_mode[mode] = new_cols
            generated_value_cols.extend(new_cols)
        pipeline_value_cols = generated_value_cols or analysis_value_cols
        _PAN_NORMALIZED_FRAME_CACHE[cache_key] = (
            base_frame,
            df,
            pipeline_value_cols,
        )
        _PAN_NORMALIZED_FRAME_CACHE.move_to_end(cache_key)
        while len(_PAN_NORMALIZED_FRAME_CACHE) > _PAN_NORMALIZED_CACHE_MAXSIZE:
            _PAN_NORMALIZED_FRAME_CACHE.popitem(last=False)

    if drop_technical_rna or genes is not None or log_transform:
        result_df = _apply_pipeline(
            df,
            drop_technical_rna=drop_technical_rna,
            genes=genes,
            log_transform=log_transform,
            percentile=False,
            value_cols=pipeline_value_cols,
        )
    else:
        result_df = df.copy()
    out = _rename_pan_expression_columns_entity_first(result_df)
    out.attrs["computed_rollups_included"] = bool(include_computed_rollups)
    out.attrs["computed_rollup_members"] = {
        code: tuple(members)
        for code, members in PAN_CANCER_ROLLUP_MEMBERS.items()
    }
    return out


def cancer_expression(
    cancer_type: str,
    genes: Optional[Iterable[str]] = None,
    normalize: str = "tpm_clean",
) -> pd.DataFrame:
    """Expression for a single cancer type from the best packaged reference.

    Parameters
    ----------
    cancer_type
        Registry code or alias (e.g. ``"PRAD"``, ``"prostate"``, ``"CLL"``).
    genes
        Optional gene-symbol / Ensembl-ID subset.
    normalize
        Normalization mode. Defaults to ``"tpm_clean"``. TCGA-backed
        references also support ``"hk"`` / ``"housekeeping"`` through
        :func:`pan_cancer_expression`.

    Returns
    -------
    pd.DataFrame
        Columns: ``Ensembl_Gene_ID``, ``Symbol``, ``expression``.
    """
    from ..gene_sets_cancer import resolve_cancer_type

    code = resolve_cancer_type(cancer_type)
    reference_code = _resolve_expression_reference_code(code)
    if reference_code is None:
        reference_code = code

    ref_modes = set(_REFERENCE_NORMALIZE_ALIASES.values())
    ref_mode = _REFERENCE_NORMALIZE_ALIASES.get(normalize)
    if ref_mode is None:
        ref_mode = _REFERENCE_NORMALIZE_ALIASES.get(str(normalize).lower())
    if ref_mode in ref_modes and _accessor_attr(
        "_has_cancer_reference", _has_cancer_reference
    )(reference_code):
        ref = _accessor_attr(
            "cancer_reference_expression", cancer_reference_expression
        )(
            cancer_types=[reference_code],
            genes=genes,
            normalize=ref_mode,
            include_provenance=False,
        )
        return ref[["Ensembl_Gene_ID", "Symbol", "expression"]].reset_index(
            drop=True,
        )

    pan_mode = _canonical_pan_normalize_token(str(normalize))
    df = _accessor_attr("pan_cancer_expression", pan_cancer_expression)(
        genes=genes,
        normalize=pan_mode,
        # This accessor extracts one explicitly requested entity, so aggregate
        # columns cannot leak into a comparison population.
        include_computed_rollups=True,
        drop_technical_rna=False,
    )
    suffix_by_mode = {
        "tpm": "TPM",
        "tpm_clean": "TPM_clean",
        "tpm_log1p": "TPM_log1p",
        "tpm_clean_log1p": "TPM_clean_log1p",
        "hk": "TPM_hk",
        "percentile": "TPM_percentile",
    }
    if pan_mode not in suffix_by_mode:
        raise ValueError(
            f"unsupported normalize mode for cancer_expression: {normalize!r}"
        )
    col = f"{reference_code}_{suffix_by_mode[pan_mode]}"
    if col not in df.columns:
        raise ValueError(
            f"no {normalize!r} expression column for {cancer_type!r} "
            f"(resolved to {code!r})"
        )
    return df[["Ensembl_Gene_ID", "Symbol", col]].rename(
        columns={col: "expression"}
    )


def cancer_enriched_genes(
    cancer_type: str,
    min_fold: float = 3.0,
    min_expression: float = 0.01,
) -> pd.DataFrame:
    """Genes enriched in one cancer type vs the pan-cancer median.

    Clean TPM is compared across the original 33 source cohorts. Computed
    rollups are not independent observations and are therefore never included
    in the background. When a rollup is itself the target, its member cohorts
    are excluded from the background as well.

    Parameters
    ----------
    cancer_type
        TCGA code or alias.
    min_fold
        Minimum fold-change over the median of all other cancer types.
    min_expression
        Minimum clean-TPM expression in the target cancer.

    Returns
    -------
    pd.DataFrame
        Columns: ``Ensembl_Gene_ID``, ``Symbol``, ``expression``,
        ``other_median``, ``fold_change``. Sorted by fold_change desc.
    """
    from ..gene_sets_cancer import resolve_cancer_type

    code = resolve_cancer_type(cancer_type)
    df = _accessor_attr("pan_cancer_expression", pan_cancer_expression)(
        normalize="tpm_clean",
        # Aggregate targets remain valid here; the background below is
        # explicitly restricted to independent source cohorts.
        include_computed_rollups=True,
        drop_technical_rna=True,
    )
    target_col = f"{code}_TPM_clean"
    if target_col not in df.columns:
        raise ValueError(
            f"no clean-TPM column for {cancer_type!r} "
            f"(resolved to {code!r})"
        )
    # Paired FPKM provenance distinguishes the 33 source cohorts from the
    # TPM-only computed rollups. Including rollups here would count source
    # cohorts more than once (for example LUAD both directly and via NSCLC).
    source_cols = [
        col
        for col in df.columns
        if col.endswith("_TPM_clean")
        and f"{col[:-len('_TPM_clean')]}_FPKM" in df.columns
    ]
    excluded_codes = {code, *PAN_CANCER_ROLLUP_MEMBERS.get(code, ())}
    other_cols = [
        col
        for col in source_cols
        if col[:-len("_TPM_clean")] not in excluded_codes
    ]
    result = df[["Ensembl_Gene_ID", "Symbol"]].copy()
    result["expression"] = df[target_col].astype(float)
    result["other_median"] = df[other_cols].astype(float).median(axis=1)
    result["fold_change"] = (result["expression"] + 0.001) / (
        result["other_median"] + 0.001
    )
    result = result[
        (result["expression"] >= min_expression)
        & (result["fold_change"] >= min_fold)
    ].sort_values("fold_change", ascending=False)
    return result.reset_index(drop=True)


# ---------- accessors: HPA cell-type + ESTIMATE signatures ----------


def hpa_cell_type_expression() -> pd.DataFrame:
    """Human Protein Atlas single-cell consensus cell-type expression.

    Long-form: one row per (Symbol, cell_type) with consensus nTPM
    aggregated across the public HPA single-cell datasets. Useful for
    interpreting which cell type drives a sample's signal.
    """
    import oncoref

    return oncoref.hpa_cell_type_expression()


def estimate_signatures() -> pd.DataFrame:
    """ESTIMATE stromal + immune gene-set signatures.

    From Yoshihara et al. 2013 (PMID:24113773). Two signature lists
    (StromalSignature, ImmuneSignature) that score a sample's stromal
    and immune-infiltrate content from bulk RNA-seq.
    """
    return _accessor_attr("get_data", get_data)("estimate-signatures").copy()
