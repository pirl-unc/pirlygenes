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

"""Shared column-discovery, gene-row canonicalization, and transform helpers
for :mod:`pirlygenes.expression.accessors`."""

from __future__ import annotations

import sys
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from ..gene_families import gene_family_ids
from ..gene_ids import strip_version
from ..gene_names import get_alias_as_list, get_reverse_alias_as_list
from .normalize import (
    percentile_rank_expression,
    tpm_to_housekeeping_normalized,
)
from .qc import TECHNICAL_RNA_FAMILIES


def _accessor_attr(name: str, default):
    """Resolve ``name`` through ``pirlygenes.expression.accessors`` when loaded.

    Preserves monkeypatch seams on the public facade module without introducing
    import-time cycles across the split implementation modules.
    """
    mod = sys.modules.get("pirlygenes.expression.accessors")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


# ---------- column-discovery & normalization helpers ----------


_VALUE_COL_PREFIXES = ("nTPM_", "FPKM_", "TPM_")


_VALUE_COL_SUFFIXES = (
    "_nTPM",
    "_FPKM",
    "_TPM",
    "_nTPM_log1p",
    "_TPM_log1p",
    "_nTPM_clean",
    "_TPM_clean",
    "_nTPM_clean_log1p",
    "_TPM_clean_log1p",
    "_nTPM_hk",
    "_TPM_hk",
    "_nTPM_percentile",
    "_TPM_percentile",
)


def _default_value_cols(df: pd.DataFrame) -> list[str]:
    """Heuristic: wide-form expression frames use prefixed column names."""
    return [
        c for c in df.columns
        if (
            c.startswith(_VALUE_COL_PREFIXES)
            or c.endswith(_VALUE_COL_SUFFIXES)
        )
    ]


def canonicalize_expression_gene_rows(
    df: pd.DataFrame,
    *,
    value_cols: Sequence[str],
) -> pd.DataFrame:
    """Collapse a wide linear-expression frame onto oncoref's gene-ID space.

    This is the shared public primitive used by persisted expression-artifact
    builders. It deliberately uses oncoref's alias resolver rather than
    pirlygenes' proteoform-oriented sequence-identity map. Alias and retired
    rows are summed with ``min_count=1`` before any normalization, matching
    oncoref's expression accessors while preserving an all-missing source cell
    as missing.
    """
    from oncoref.gene_ids import resolve_ensembl_id, unversioned

    canonical = df["Ensembl_Gene_ID"].astype(str).map(resolve_ensembl_id)
    if not canonical.duplicated().any():
        return df.assign(Ensembl_Gene_ID=canonical.to_numpy())

    original = df["Ensembl_Gene_ID"].astype(str).map(unversioned)
    is_primary = original.to_numpy() == canonical.to_numpy()
    work = df.assign(
        Ensembl_Gene_ID=canonical.to_numpy(),
        _primary=is_primary,
    )
    work = work.sort_values("_primary", ascending=False, kind="stable").drop(
        columns="_primary"
    )
    sum_cols = [col for col in value_cols if col in work.columns]
    keep_cols = [
        col
        for col in work.columns
        if col != "Ensembl_Gene_ID" and col not in sum_cols
    ]
    grouped = work.groupby("Ensembl_Gene_ID", sort=False)
    parts = []
    if keep_cols:
        parts.append(grouped[keep_cols].first())
    if sum_cols:
        parts.append(grouped[sum_cols].sum(min_count=1))
    out = pd.concat(parts, axis=1).reset_index()
    return out[list(df.columns)]


def _resolve_id_col(df: pd.DataFrame) -> Optional[str]:
    """Find the Ensembl-ID column — wide frames use ``Ensembl_Gene_ID``,
    long frames may use ``ensembl_gene_id``."""
    for cand in ("Ensembl_Gene_ID", "ensembl_gene_id", "Ensembl_ID"):
        if cand in df.columns:
            return cand
    return None


# ---------- normalization helpers (free functions, composable) ----------


def normalize_to_housekeeping(
    df: pd.DataFrame,
    value_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Rescale each value column by its housekeeping size factor.

    The size factor is the median-of-ratios denominator: for each column,
    the median of ``sample_tpm[g] / reference_tpm[g]`` over the housekeeping
    genes. Dividing by it puts the sample on the reference-profile scale
    (a housekeeping gene reads back ~its reference TPM), not a unit baseline.
    Works across TPM, FPKM, and nTPM units since the normalization is
    per-column. This compatibility helper delegates to
    :func:`pirlygenes.expression.normalize.tpm_to_housekeeping_normalized`,
    so the HK path uses the same ENSG-first HPA-derived panel and
    median-of-ratios denominator everywhere.

    Parameters
    ----------
    df
        Expression frame with an ``Ensembl_Gene_ID`` column and one or
        more numeric value columns.
    value_cols
        Columns to rescale. If ``None``, picks columns using either the
        internal unit-prefix schema (``nTPM_``, ``FPKM_``, ``TPM_``) or
        the public entity-suffix schema (``*_nTPM``, ``*_FPKM``,
        ``*_TPM`` and added normalized suffixes).

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with the named columns rescaled in place. Requested
        columns that cannot be put on the housekeeping ratio scale are blanked
        to ``NaN`` rather than returned on the raw input scale.
    """
    id_col = _resolve_id_col(df)
    if id_col is None:
        raise ValueError(
            "normalize_to_housekeeping needs an Ensembl_Gene_ID column"
        )
    cols = list(value_cols) if value_cols is not None else _default_value_cols(df)
    out, record = tpm_to_housekeeping_normalized(df, id_col=id_col, value_cols=cols)
    columns = record.get("columns", {}) if isinstance(record, dict) else {}
    applied = bool(record.get("applied")) if isinstance(record, dict) else False
    failed_cols: list[str] = []
    for col in cols:
        if col not in out.columns:
            continue
        col_record = columns.get(col)
        if col_record is None:
            if not applied:
                failed_cols.append(col)
            continue
        try:
            denominator = float(col_record.get("denominator", 0.0))
        except (TypeError, ValueError):
            denominator = 0.0
        if col_record.get("applied") is False or denominator <= 0:
            failed_cols.append(col)
    if failed_cols:
        out = out.copy()
        out[failed_cols] = np.nan
    return out


def log2_transform(
    df: pd.DataFrame,
    value_cols: Optional[Sequence[str]] = None,
    pseudocount: float = 1.0,
) -> pd.DataFrame:
    """Apply ``log2(x + pseudocount)`` to expression columns.

    Useful for visualization and for damping the long right tail of
    TPM/FPKM distributions. Idempotent only if the caller tracks the
    transformed state externally.
    """
    cols = list(value_cols) if value_cols is not None else _default_value_cols(df)
    out = df.copy()
    for col in cols:
        out[col] = np.log2(out[col].astype(float) + pseudocount)
    return out


def log1p_transform(
    df: pd.DataFrame,
    value_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Apply natural ``log1p(x)`` to expression columns."""
    cols = list(value_cols) if value_cols is not None else _default_value_cols(df)
    out = df.copy()
    for col in cols:
        out[col] = np.log1p(out[col].astype(float))
    return out


def technical_rna_gene_ids() -> set[str]:
    """Union of ENSG IDs across the technical-RNA families.

    Drives :func:`filter_technical_rna`. Exposed in case callers want
    to project onto a frame that doesn't carry ``Ensembl_Gene_ID``.
    """
    out: set[str] = set()
    for family in TECHNICAL_RNA_FAMILIES:
        out |= gene_family_ids(family)
    return out


def filter_technical_rna(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose ENSG is in mtDNA / NUMT / rRNA / nuclear-retained-lncRNA.

    Returns a copy with those rows removed. Uses pirlygenes'
    ``gene_families`` CSVs as the source of truth — the regex panel
    in ``pirlygenes.expression.qc.classify_gene_qc`` generates those
    CSVs, but at use-time we only need the ENSG sets.
    """
    id_col = _resolve_id_col(df)
    if id_col is None:
        raise ValueError(
            "filter_technical_rna needs an Ensembl_Gene_ID column"
        )
    drop_ids = technical_rna_gene_ids()
    return df[~df[id_col].isin(drop_ids)].reset_index(drop=True)


def filter_to_genes(
    df: pd.DataFrame,
    genes: Iterable[str],
) -> pd.DataFrame:
    """Subset rows to a caller-provided list of symbols or Ensembl IDs.

    Match is case-insensitive against both ``Symbol`` (or ``symbol``)
    and the Ensembl-ID column. Ensembl version suffixes are ignored, so
    ``ENSG00000146648`` and ``ENSG00000146648.17`` are equivalent.
    """
    if isinstance(genes, str):
        genes = [genes]
    targets = set()
    for gene in genes:
        name = str(gene).strip()
        targets.add(name.upper())
        targets.update(alias.upper() for alias in get_alias_as_list(name))
        targets.update(alias.upper() for alias in get_reverse_alias_as_list(name))
    ensembl_targets = {
        strip_version(target).upper()
        for target in targets
        if target.upper().startswith("ENSG")
    }
    if ensembl_targets:
        # The pan-cancer frame is keyed in oncoref's canonical ENSG space.  Keep
        # raw targets for generic/non-canonical frames, but add the delegated
        # alias-map targets so legacy and retired IDs still hit canonical rows.
        from oncoref.gene_ids import resolve_ensembl_id

        ensembl_targets.update(
            resolve_ensembl_id(target).upper()
            for target in tuple(ensembl_targets)
        )
    id_col = _resolve_id_col(df)
    sym_col = next(
        (c for c in ("Symbol", "symbol", "Gene_Symbol") if c in df.columns),
        None,
    )
    if id_col is None and sym_col is None:
        raise ValueError(
            "filter_to_genes needs a Symbol or Ensembl_Gene_ID column"
        )
    mask = pd.Series(False, index=df.index)
    if id_col is not None:
        ids = df[id_col].astype(str).str.upper()
        mask |= ids.isin(targets)
        if ensembl_targets:
            mask |= ids.map(strip_version).isin(ensembl_targets)
    if sym_col is not None:
        mask |= df[sym_col].astype(str).str.upper().isin(targets)
    return df[mask].reset_index(drop=True)


def _apply_pipeline(
    df: pd.DataFrame,
    *,
    drop_technical_rna: bool = False,
    genes: Optional[Iterable[str]] = None,
    log_transform: bool = False,
    percentile: bool = False,
    value_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Shared accessor-kwarg pipeline. Order matters: family filter →
    gene subset → optional percentile transform → log transform."""
    if drop_technical_rna:
        df = filter_technical_rna(df)
    if genes is not None:
        df = filter_to_genes(df, genes)
    if percentile:
        df, _ = percentile_rank_expression(df, value_cols=value_cols)
    if log_transform:
        df = log2_transform(df, value_cols=value_cols)
    return df
