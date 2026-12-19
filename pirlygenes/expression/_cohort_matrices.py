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

"""Unified canonical cohort expression matrices, representative per-sample
vectors, and per-gene cohort percentile accessors."""

from __future__ import annotations

from copy import deepcopy
import json
import warnings
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from ..gene_names import get_alias_as_list, get_reverse_alias_as_list
from ..version import DATA_VERSION
from .normalize import drop_technical_genes
from ._reference_catalog import (
    _load_cancer_reference_expression,
    _reference_long_from_summary_frame,
    _resolve_cancer_types,
    _shared_reference_derivation,
    available_cancer_expression_references,
)
from ._transforms import _accessor_attr, filter_to_genes


# ---------- accessors: unified normalization matrices (#319) ----------


_COHORT_MATRICES_DIR = "cohort-expression-matrices"
_COHORT_MATRIX_ID_COLS = ("Ensembl_Gene_ID", "Symbol")
_COHORT_MATRIX_FILES = {
    "tpm": "tpm.parquet",
    "clean_tpm": "clean_tpm.parquet",
    "provenance": "provenance.parquet",
}
_ARTIFACT_METADATA_FILE = "metadata.json"
COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE = (
    "pirlygenes.cohort-expression-matrices"
)
COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION = 1


class CohortExpressionMatrices:
    """The canonical normalization stages of a cohort reference in **one
    object**, so a consumer never re-normalizes inconsistently (#319).

    Attributes (each a gene × cohort DataFrame, ``Ensembl_Gene_ID`` + ``Symbol``
    index columns):

    * ``tpm`` — TPM-harmonized cohort summary (median).
    * ``clean_tpm`` — clean_tpm_16_9_75 (technical compartment **included**, pinned
      to the fixed fraction).
    * ``clean_tpm_biological`` — ``clean_tpm`` with the technical/ribosomal
      genes (the canonical censored-gene list) **dropped** — the
      biologically-actionable matrix.
    * ``provenance`` — one row per cohort: ``source_cohort``,
      ``processing_pipeline`` (records the native unit, e.g. STAR-counts→TPM),
      ``n_samples``.

    Note: the bundled references are TPM-harmonized at build time, so the
    **raw native** units (FPKM / microarray nTPM / counts) are not retained
    here — only recorded in ``provenance.processing_pipeline``. All three value
    matrices are on the TPM scale; the only differences are the censoring stage,
    so they are directly comparable and can't be accidentally re-normalized.
    """

    __slots__ = ("tpm", "clean_tpm", "clean_tpm_biological", "provenance")

    def __init__(self, tpm, clean_tpm, clean_tpm_biological, provenance):
        self.tpm = _object_column_index(tpm)
        self.clean_tpm = _object_column_index(clean_tpm)
        self.clean_tpm_biological = _object_column_index(clean_tpm_biological)
        self.provenance = _object_column_index(provenance)

    def __repr__(self):
        cohorts = list(self.provenance["source_cohort"]) if len(
            self.provenance) else []
        return (f"CohortExpressionMatrices(genes={self.tpm.shape[0]}, "
                f"cohorts={self.provenance.shape[0]}, "
                f"biological_genes={self.clean_tpm_biological.shape[0]}, "
                f"sources={cohorts[:3]}{'…' if len(cohorts) > 3 else ''})")


def _cohort_matrices_root():
    return _bundle_subdir(_COHORT_MATRICES_DIR)


def _artifact_metadata(root: Path) -> dict:
    path = root / _ARTIFACT_METADATA_FILE
    if not path.exists():
        return {}
    try:
        metadata = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return metadata if isinstance(metadata, dict) else {}


def cohort_expression_matrices_metadata() -> dict:
    """Return the bundled matrices' self-describing artifact metadata.

    The returned dictionary is a defensive copy. An empty dictionary means the
    downloadable artifact is absent or its metadata cannot be decoded; normal
    matrix reads will then rebuild from the delegated reference.
    """
    metadata = _artifact_metadata(
        Path(_accessor_attr("_cohort_matrices_root", _cohort_matrices_root)())
    )
    return deepcopy(metadata)


def _cohort_matrices_present(root: Path) -> bool:
    return (
        root.exists()
        and all((root / name).exists() for name in _COHORT_MATRIX_FILES.values())
    )


_OWNER_METADATA_UNAVAILABLE_ERRORS = (
    OSError,
    RuntimeError,
    ValueError,
    LookupError,
)


@lru_cache(maxsize=4)
def _load_precomputed_cohort_matrices(root_text: str) -> tuple[pd.DataFrame, ...]:
    root = Path(root_text)
    tpm = _object_column_index(
        pd.read_parquet(root / _COHORT_MATRIX_FILES["tpm"])
    )
    clean = _object_column_index(
        pd.read_parquet(root / _COHORT_MATRIX_FILES["clean_tpm"])
    )
    provenance = _object_column_index(
        pd.read_parquet(root / _COHORT_MATRIX_FILES["provenance"])
    )
    if _valid_full_matrices((tpm, clean, provenance)):
        provenance = refresh_cohort_matrix_provenance(provenance)
    return tpm, clean, provenance


def _canonicalize_source_cohort_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Canonicalize exact cohort aliases through their oncoref owner.

    Existing pirlygenes data bundles can carry a provenance sidecar created
    before oncoref renamed the generic Treehouse TCGA cohort. Keeping the alias
    map upstream lets old bundles and new delegated rows expose one identity
    without another pirlygenes data release or a duplicated local map.
    """
    if "source_cohort" not in df.columns:
        return df

    from oncoref import canonical_cohort_id

    canonical = df["source_cohort"].map(
        lambda value: value if pd.isna(value) else canonical_cohort_id(value)
    )
    if canonical.equals(df["source_cohort"]):
        return df
    out = df.copy()
    out["source_cohort"] = canonical
    return out


def refresh_cohort_matrix_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Refresh a bundled cohort-matrix provenance sidecar from owner metadata.

    The precomputed value matrices remain valid across a provenance-only cohort
    rename. For matching ``(cancer_code, source_cohort)`` rows, use the current
    owner's cohort, pipeline, and sample metadata; retain sidecar values for
    custom or fixture rows absent from the owner manifest.

    If the owner availability manifest cannot be acquired (for example, in an
    offline environment or when owner metadata is unavailable), emit a
    ``RuntimeWarning`` distinguishing owner-metadata acquisition failure from
    corrupt matrix files and preserve the canonicalized bundled provenance
    without triggering a rebuild.
    """
    out = _canonicalize_source_cohort_ids(df)
    keys = ["cancer_code", "source_cohort"]
    if not set(keys) <= set(out.columns):
        return _object_column_index(out)

    refresh_cols = ["processing_pipeline", "n_samples"]
    try:
        owner = _accessor_attr(
            "available_cancer_expression_references",
            available_cancer_expression_references,
        )()[
            [*keys, *refresh_cols]
        ].drop_duplicates(keys).copy()
    except _OWNER_METADATA_UNAVAILABLE_ERRORS as exc:
        warnings.warn(
            "Owner expression provenance metadata could not be loaded "
            f"({exc!r}); preserving bundled cohort-matrix provenance without "
            "rebuilding matrices.",
            RuntimeWarning,
            stacklevel=2,
        )
        return _object_column_index(out)

    # The compact owner manifest deliberately uses categorical metadata. Cast
    # only the tiny joined projection so fixture/custom sidecar values that are
    # not owner categories can be retained without mutating oncoref's cache.
    owner["processing_pipeline"] = owner["processing_pipeline"].astype(object)
    merged = out.merge(owner, on=keys, how="left", suffixes=("", "_owner"))
    for column in refresh_cols:
        owner_column = f"{column}_owner"
        if column in merged.columns:
            owner_values = merged[owner_column]
            merged[column] = owner_values.where(
                owner_values.notna(),
                merged[column],
            )
        else:
            merged[column] = merged[owner_column]
        merged = merged.drop(columns=owner_column)
    return _object_column_index(merged[out.columns])


def _refresh_cohort_matrix_provenance(df: pd.DataFrame) -> pd.DataFrame:
    return refresh_cohort_matrix_provenance(df)


def _cohort_value_cols(wide: pd.DataFrame) -> list[str]:
    return [c for c in wide.columns if c not in _COHORT_MATRIX_ID_COLS]


def _object_column_index(df: pd.DataFrame) -> pd.DataFrame:
    """Use ordinary object-dtype column labels for public wide matrices."""
    df.columns = pd.Index(df.columns.to_list(), dtype=object)
    return df


def _filter_canonical_matrix_genes(
    wide: pd.DataFrame,
    genes: Iterable[str],
) -> pd.DataFrame:
    gene_list = [str(g).strip() for g in genes if str(g).strip()]
    if not gene_list:
        return wide.iloc[0:0].reset_index(drop=True)

    # Keep the legacy symbol/alias behavior, then add canonical ENSG hits so
    # retired IDs and old symbols still match the baked canonical row.
    filtered = filter_to_genes(wide, gene_list)
    candidates: set[str] = set(gene_list)
    for gene in gene_list:
        candidates.update(get_alias_as_list(gene))
        candidates.update(get_reverse_alias_as_list(gene))

    target_ids: set[str] = set()
    from ..gene_canonicalization import canonical_gene_id

    for candidate in candidates:
        canonical = canonical_gene_id(candidate)
        if canonical is not None:
            target_ids.add(canonical)
    if target_ids:
        extra = wide[wide["Ensembl_Gene_ID"].astype(str).isin(target_ids)]
        if not extra.empty:
            filtered = pd.concat([filtered, extra], ignore_index=True)

    if filtered.empty:
        return filtered.reset_index(drop=True)
    return (
        filtered.drop_duplicates(subset=["Ensembl_Gene_ID"])
        .reset_index(drop=True)
    )


def _drop_all_missing_cohort_columns(wide: pd.DataFrame) -> pd.DataFrame:
    value_cols = _cohort_value_cols(wide)
    keep_values = [c for c in value_cols if wide[c].notna().any()]
    return wide[[*_COHORT_MATRIX_ID_COLS, *keep_values]].copy()


def _drop_unmeasured_gene_rows(wide: pd.DataFrame) -> pd.DataFrame:
    """Drop genes (rows) with no value in any present cohort column — the rows
    left as pure NaN padding after a cohort/gene narrowing. With no cohort
    columns left nothing is measured, so the frame is emptied. This makes a
    narrowed slice of the full canonical matrix look like a pivot of just that
    slice (the from-reference contract), instead of carrying the whole
    all-cohort gene union."""
    value_cols = _cohort_value_cols(wide)
    if not value_cols:
        return wide.iloc[0:0].reset_index(drop=True)
    keep = wide[value_cols].notna().any(axis=1)
    return wide[keep].reset_index(drop=True)


def _select_cohort_columns(
    wide: pd.DataFrame,
    codes: list[str] | None,
) -> pd.DataFrame:
    if codes is None:
        return wide.copy()
    selected = [c for c in dict.fromkeys(codes) if c in wide.columns]
    return wide[[*_COHORT_MATRIX_ID_COLS, *selected]].copy()


def _select_cohort_matrix_rows(
    wide: pd.DataFrame,
    *,
    protein_coding: bool,
    min_cohort_coverage: Optional[float],
) -> pd.DataFrame:
    if wide.empty or (not protein_coding and min_cohort_coverage is None):
        return wide.reset_index(drop=True)

    mask = pd.Series(True, index=wide.index)
    if protein_coding:
        from ..gene_canonicalization import canonical_gene_biotype

        mask &= wide["Ensembl_Gene_ID"].map(
            lambda e: (not pd.isna(e)) and canonical_gene_biotype(str(e)) == "protein_coding"
        )
    if min_cohort_coverage is not None:
        cohort_cols = _cohort_value_cols(wide)
        if cohort_cols:
            coverage = wide[cohort_cols].notna().sum(axis=1) / len(cohort_cols)
            mask &= coverage >= min_cohort_coverage
    return wide[mask].reset_index(drop=True)


def _filter_cohort_matrix_provenance(
    provenance: pd.DataFrame,
    *,
    codes: list[str] | None,
) -> pd.DataFrame:
    out = provenance
    if codes is not None and "cancer_code" in out.columns:
        out = out[out["cancer_code"].astype(str).isin(set(codes))]
    prov_cols = ["source_cohort", "processing_pipeline", "n_samples"]
    result = (
        out[[c for c in prov_cols if c in out.columns]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    # Parquet/oncoref may retain a full-table Categorical vocabulary after a
    # narrow cohort slice.  Those unused categories are an encoding detail, not
    # public provenance, and can differ between equivalent artifacts.
    for column in result.select_dtypes(include="category").columns:
        result[column] = result[column].astype(object)
    return result


def _cohort_matrices_usable(root: Path) -> bool:
    """Return whether the materialized matrices match the active data contract.

    The owner package version is build provenance, not a compatibility key:
    wheel-only oncoref releases can add unrelated APIs without changing the
    versioned expression data. Missing, malformed, stale, and unversioned
    metadata all take the fail-safe rebuild path.
    """
    if not _cohort_matrices_present(root):
        return False
    from oncoref import data_bundle as oncoref_data_bundle

    metadata = _artifact_metadata(root)
    built_from = metadata.get("built_from")
    tables = metadata.get("tables")
    return bool(
        metadata.get("artifact_type")
        == COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE
        and metadata.get("schema_version")
        == COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION
        and metadata.get("canonical_gene_ids") is True
        and str(metadata.get("pirlygenes_data_version", "")) == DATA_VERSION
        and isinstance(built_from, dict)
        and str(built_from.get("package", "")) == "oncoref"
        and bool(str(built_from.get("package_version", "")).strip())
        and str(built_from.get("data_version", ""))
        == str(oncoref_data_bundle.DATA_VERSION)
        and isinstance(tables, dict)
        and all(
            isinstance(tables.get(table), dict)
            and tables[table].get("file") == filename
            and isinstance(tables[table].get("rows"), int)
            and tables[table]["rows"] >= 0
            for table, filename in _COHORT_MATRIX_FILES.items()
        )
    )


def _canonicalize_matrix_rows(long: pd.DataFrame) -> pd.DataFrame:
    """Collapse the long reference onto canonical ENSG keys (#465): sum the
    TPM-like columns and max ``n_detected`` per (cancer_code, source_cohort,
    normalization, canonical-ENSG)."""
    from ..gene_canonicalization import canonicalize_gene_table

    return canonicalize_gene_table(
        long,
        group_keys=["cancer_code", "source_cohort", "normalization"],
        value_cols=["expression", "q1", "q3"],
        max_cols=["n_detected"],
    )


def _pivot_expression_matrix(
    long: pd.DataFrame,
    label: str,
    index_cols: list[str],
) -> pd.DataFrame:
    """Pivot one normalization stage of the long reference into a gene × cohort
    wide frame. Symbol is display metadata, never a join key (#465): when the
    long form is canonicalized we pivot on the canonical ENSG alone (so a gene
    can't fragment on residual symbol differences) and re-attach a single Symbol
    per gene afterwards."""
    sub = long[long["normalization"] == label]
    if sub.empty:
        return pd.DataFrame(columns=["Ensembl_Gene_ID", "Symbol"])
    wide = (sub.pivot_table(index=index_cols, columns="cancer_code",
                            values="expression", aggfunc="first",
                            observed=True)
            .reset_index())
    wide.columns.name = None
    wide = _object_column_index(wide)
    if "Symbol" not in wide.columns:
        symbol_by_gene = (sub.drop_duplicates("Ensembl_Gene_ID")
                          .set_index("Ensembl_Gene_ID")["Symbol"])
        wide.insert(1, "Symbol", wide["Ensembl_Gene_ID"].map(symbol_by_gene))
    return wide


def _shared_rebuilt_canonical_cohort_matrices(
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Borrow the cached full canonical matrices rebuilt from the reference.

    This internal result is process-owned and must not escape through a public
    API. Internal readers immediately slice it into caller-owned frames.
    """
    def _build(_df: pd.DataFrame):
        long = _accessor_attr(
            "_reference_long_from_summary_frame",
            _reference_long_from_summary_frame,
        )(_df)
        long = _canonicalize_matrix_rows(long)
        index_cols = ["Ensembl_Gene_ID"]
        tpm = _pivot_expression_matrix(long, "TPM", index_cols)
        clean = _pivot_expression_matrix(long, "TPM_clean", index_cols)
        # Keep the full public availability metadata in future sidecars. The
        # lightweight reader remains compatible with older four-column
        # sidecars by filling these fields from registries (#565).
        from .reference_manifest import PUBLIC_COLUMNS

        prov_cols = list(PUBLIC_COLUMNS)
        provenance = (long[[c for c in prov_cols if c in long.columns]]
                      .drop_duplicates().reset_index(drop=True))
        return tpm, clean, provenance

    return _shared_reference_derivation("full_canonical_matrices", _build)


def build_canonical_cohort_expression_matrices(
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build the **full** canonical wide matrices (every gene × every cohort)
    plus a provenance table that still carries ``cancer_code``.

    This is the public, deterministic artifact builder. It intentionally
    bypasses the precomputed artifact and can be expensive; release tooling and
    parity audits use it when producing or validating a data bundle. The
    artifact under ``cohort-expression-matrices/`` is the on-disk
    serialization of this function's output (see
    ``scripts/generate_cohort_expression_matrices.py``).

    The expensive rebuild is memoized on the reference-frame identity, but
    every public call receives defensive copies. Callers may therefore mutate
    the returned frames without changing later builds or normal expression
    queries.
    """
    tpm, clean_tpm, provenance = _accessor_attr(
        "_shared_rebuilt_canonical_cohort_matrices",
        _shared_rebuilt_canonical_cohort_matrices,
    )()
    return tpm.copy(), clean_tpm.copy(), provenance.copy()


def _valid_full_matrices(frames: tuple[pd.DataFrame, ...]) -> bool:
    """The loaded artifact must be the (tpm, clean, provenance) triple with the
    id columns on the two value matrices; anything else is treated as corrupt."""
    if not isinstance(frames, tuple) or len(frames) != 3:
        return False
    tpm, clean, provenance = frames
    if not all(isinstance(f, pd.DataFrame) for f in frames):
        return False
    for matrix in (tpm, clean):
        if not set(_COHORT_MATRIX_ID_COLS) <= set(matrix.columns):
            return False
    return True


def _shared_full_canonical_cohort_matrices(
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Borrow process-owned full canonical matrices for internal slicing.

    A usable precomputed artifact wins; otherwise the reference-derived cache
    is used. Both branches have the same schema. The returned frames are shared
    mutable objects and must never be exposed directly—the sole caller passes
    them to ``_apply_cohort_matrix_filters``, which creates caller-owned slices.
    An unreadable or schema-invalid artifact degrades to the rebuild.
    """
    root = Path(_accessor_attr("_cohort_matrices_root", _cohort_matrices_root)())
    if _cohort_matrices_usable(root):
        loader = _accessor_attr(
            "_load_precomputed_cohort_matrices",
            _load_precomputed_cohort_matrices,
        )
        try:
            frames = loader(str(root))
        except Exception as exc:  # noqa: BLE001 — corrupt parquet / missing engine
            warnings.warn(
                f"Precomputed cohort matrices at {root} could not be read "
                f"({exc!r}); falling back to a full rebuild from the reference. "
                "This is much slower — check the data bundle and that a parquet "
                "engine (pyarrow) is installed.",
                RuntimeWarning, stacklevel=2,
            )
            frames = None
        else:
            if not _valid_full_matrices(frames):
                warnings.warn(
                    f"Precomputed cohort matrices at {root} have an unexpected "
                    "schema; falling back to a full rebuild from the reference. "
                    "This is much slower — the artifact may be stale or corrupt.",
                    RuntimeWarning, stacklevel=2,
                )
                loader.cache_clear()
                frames = None
        if frames is not None:
            return frames
    return _accessor_attr(
        "_shared_rebuilt_canonical_cohort_matrices",
        _shared_rebuilt_canonical_cohort_matrices,
    )()


def _apply_cohort_matrix_filters(
    tpm_full: pd.DataFrame,
    clean_full: pd.DataFrame,
    provenance_full: pd.DataFrame,
    cancer_types: Optional[str | Iterable[str]],
    genes: Optional[Iterable[str]],
    *,
    protein_coding: bool,
    min_cohort_coverage: Optional[float],
) -> CohortExpressionMatrices:
    """Slice the full canonical matrices down to a request. This is the **one**
    canonical-matrices filter, shared by the precomputed-artifact fast path and the
    rebuild fallback, so the two can never diverge.

    Order: select cohort columns → (optional) gene filter → drop cohorts and
    genes left all-missing by the narrowing → protein-coding / coverage row
    filter → biology-only matrix. Provenance is reduced to the public three
    columns and aligned to whichever cohorts survive.

    Whenever ``cancer_types`` or ``genes`` narrows the matrix we prune the
    NaN-only rows and columns the narrowing exposes, so a sliced matrix contains
    exactly the genes measured in the requested cohorts (matching a pivot of
    that slice) rather than the full all-cohort gene union (#474 review)."""
    codes = _resolve_cancer_types(cancer_types, expand_aggregates=True)
    tpm = _select_cohort_columns(tpm_full, codes)
    clean = _select_cohort_columns(clean_full, codes)

    provenance_codes = codes
    if genes is not None:
        gene_list = list(genes)
        tpm = _filter_canonical_matrix_genes(tpm, gene_list)
        clean = _filter_canonical_matrix_genes(clean, gene_list)

    if codes is not None or genes is not None:
        tpm = _drop_unmeasured_gene_rows(_drop_all_missing_cohort_columns(tpm))
        clean = _drop_unmeasured_gene_rows(_drop_all_missing_cohort_columns(clean))
        provenance_codes = list(dict.fromkeys(
            _cohort_value_cols(tpm) + _cohort_value_cols(clean)
        ))

    tpm = _select_cohort_matrix_rows(
        tpm,
        protein_coding=protein_coding,
        min_cohort_coverage=min_cohort_coverage,
    )
    clean = _select_cohort_matrix_rows(
        clean,
        protein_coding=protein_coding,
        min_cohort_coverage=min_cohort_coverage,
    )
    biological = drop_technical_genes(clean) if not clean.empty else clean
    return CohortExpressionMatrices(
        tpm,
        clean,
        biological,
        _filter_cohort_matrix_provenance(provenance_full, codes=provenance_codes),
    )


def _cohort_expression_matrices_from_reference(
    cancer_types: Optional[str | Iterable[str]] = None,
    genes: Optional[Iterable[str]] = None,
    *,
    canonicalize_genes: bool = True,
    protein_coding: bool = False,
    min_cohort_coverage: Optional[float] = None,
) -> "CohortExpressionMatrices":
    """Build the matrices straight from the long reference, filtering during the
    pivot. This is an **independent** implementation of the same contract as the
    canonical fast path: it powers the ``canonicalize_genes=False`` opt-out, and
    serves as the from-scratch oracle the canonical path is tested against.
    """
    long = _accessor_attr(
        "_reference_long_from_summary_frame",
        _reference_long_from_summary_frame,
    )(
        _accessor_attr(
            "_load_cancer_reference_expression",
            _load_cancer_reference_expression,
        )(),
        cancer_types=cancer_types,
        genes=genes,
    )
    if canonicalize_genes:
        long = _canonicalize_matrix_rows(long)
    index_cols = (["Ensembl_Gene_ID"] if canonicalize_genes
                  else ["Ensembl_Gene_ID", "Symbol"])

    tpm = _select_cohort_matrix_rows(
        _pivot_expression_matrix(long, "TPM", index_cols),
        protein_coding=protein_coding,
        min_cohort_coverage=min_cohort_coverage,
    )
    clean = _select_cohort_matrix_rows(
        _pivot_expression_matrix(long, "TPM_clean", index_cols),
        protein_coding=protein_coding,
        min_cohort_coverage=min_cohort_coverage,
    )
    # biological inherits clean's gene selection, then drops technical genes.
    biological = drop_technical_genes(clean) if not clean.empty else clean
    provenance = _filter_cohort_matrix_provenance(long, codes=None)
    return CohortExpressionMatrices(tpm, clean, biological, provenance)


def cohort_expression_matrices(
    cancer_types: Optional[str | Iterable[str]] = None,
    genes: Optional[Iterable[str]] = None,
    *,
    canonicalize_genes: bool = True,
    protein_coding: bool = False,
    min_cohort_coverage: Optional[float] = None,
) -> "CohortExpressionMatrices":
    """Bundle a cohort's normalization stages into one
    :class:`CohortExpressionMatrices` (tpm / clean_tpm / clean_tpm_biological +
    provenance) so downstream never re-normalizes inconsistently (#319).

    ``cancer_types`` / ``genes`` select cohorts and genes (aggregate codes like
    ``SARC`` expand to their subtypes). Values are per-cohort medians
    from OncoRef's selected summary source for each code. Both normalization
    stages use that same source. Missing genes stay missing even if another
    study measured them. The long all-source view retains alternative studies.

    By default (``canonicalize_genes=True``) the result is sliced out of the
    **full canonical matrices** — every row keyed on one canonical ENSG so
    cross-release symbol drift cannot split a gene into several sparse rows.
    That full matrix is served from the precomputed
    ``cohort-expression-matrices/`` artifact when present, and otherwise
    rebuilt from the reference once and memoized; either way the *same* filter
    runs, so the fast path and the fallback return identical results.
    ``canonicalize_genes=False`` opts out of canonicalization entirely and builds
    directly from the long reference (no precomputed artifact applies).

    ``protein_coding=True`` keeps only protein-coding genes (via the offline
    authority biotype), and ``min_cohort_coverage`` (0..1) keeps only genes
    measured in at least that fraction of cohorts — together they yield the dense
    coding core and skip the mostly-zero non-coding tail.
    """
    if min_cohort_coverage is not None and not 0 <= min_cohort_coverage <= 1:
        raise ValueError("min_cohort_coverage must be between 0 and 1")
    if canonicalize_genes:
        tpm_full, clean_full, provenance_full = _accessor_attr(
            "_shared_full_canonical_cohort_matrices",
            _shared_full_canonical_cohort_matrices,
        )()
        return _apply_cohort_matrix_filters(
            tpm_full,
            clean_full,
            provenance_full,
            cancer_types,
            genes,
            protein_coding=protein_coding,
            min_cohort_coverage=min_cohort_coverage,
        )
    return _accessor_attr(
        "_cohort_expression_matrices_from_reference",
        _cohort_expression_matrices_from_reference,
    )(
        cancer_types,
        genes,
        canonicalize_genes=False,
        protein_coding=protein_coding,
        min_cohort_coverage=min_cohort_coverage,
    )


# ---------- accessors: representative per-sample vectors (#312) ----------


def _bundle_subdir(name: str):
    """Locate a bundle shard directory: an in-repo checkout (``pirlygenes/data/…``)
    wins, else the downloaded bundle cache; the bundle is fetched if the
    directory is absent from both."""
    from .. import data_bundle
    from ..load_dataset import data_roots

    in_repo = data_roots(bundled_only=True)[0] / name
    if in_repo.exists():
        return in_repo
    cached = data_bundle.find(name)
    if cached is not None:
        return cached
    return data_bundle.ensure_local() / name


def available_representative_cohorts() -> list[str]:
    """Registry codes that ship a representative-samples artifact (sorted).

    Delegates to oncoref (pirlygenes#208): oncoref owns the source-matrix medoid
    selection and the representatives artifact; pirlygenes re-exports the accessor
    so trufflepig and notebooks keep a single import path. Aggregate reference
    availability does not imply representative availability: a source may
    publish cohort summaries without redistributing its per-sample matrix.
    """
    import oncoref

    return sorted(oncoref.available_representative_cohorts())


def representative_cohort_samples(
    cancer_types: Optional[str | Iterable[str]] = None,
    *,
    k: Optional[int] = None,
    normalize: str = "tpm_clean",
    format: str = "wide",
    include_provenance: bool = False,
    canonicalize_genes: bool = True,
) -> pd.DataFrame:
    """Representative real per-sample expression vectors per cohort (#312).

    A bounded set of real joint per-sample medoid vectors per cohort, spanning
    the within-cohort variation, in the ``clean_tpm_16_9_75`` basis that matches
    the aggregate references — for the sample-level self-classification battery
    and for validating normalization / representation changes on realistic
    samples.

    Delegated to oncoref (pirlygenes#208). oncoref selects the medoids by a
    deterministic farthest-first traversal seeded at the true cohort medoid (the
    sample minimizing total distance to all others), then each subsequent pick is
    the sample farthest from those already chosen — a principled max-min coverage
    guarantee that is seed-free, always returns ``k``, and orders picks medoid
    first. (pirlygenes' former k-means++ selection was seed-dependent and could
    return fewer than ``k``.)

    Parameters
    ----------
    cancer_types
        Registry code, alias, or iterable; a computed-aggregate code expands to
        its members. ``None`` returns every cohort with representatives.
    k
        Keep at most the first ``k`` representatives per cohort (``None`` = all,
        currently up to 5), medoid first. Anonymized ``<CODE>_rep01`` …
    normalize
        ``"tpm_clean"`` (clean_tpm_16_9_75, as stored) or ``"tpm_clean_log1p"``.
    format
        ``"wide"`` → one ``Ensembl_Gene_ID`` / ``Symbol`` row per gene with one
        column per representative. ``"long"`` → one row per gene ×
        representative with ``cancer_code``; ``include_provenance=True`` adds
        ``source_cohort`` / ``source_project`` / ``n_cohort_samples``.
    canonicalize_genes
        Deprecated compatibility flag (will be removed in a future breaking
        release). OncoRef always returns canonical Ensembl gene IDs for
        representative samples, so passing ``canonicalize_genes=False`` has no
        effect and emits a ``DeprecationWarning``.

    Returns
    -------
    pd.DataFrame
    """
    if not canonicalize_genes:
        warnings.warn(
            "representative_cohort_samples(..., canonicalize_genes=False) is "
            "deprecated and has no effect because OncoRef always returns "
            "canonical Ensembl gene IDs for representative samples. Omit "
            "canonicalize_genes or pass True; this parameter will be removed "
            "in a future breaking release.",
            DeprecationWarning,
            stacklevel=2,
        )
    if normalize not in ("tpm_clean", "tpm_clean_log1p"):
        raise ValueError(
            "representative_cohort_samples normalize must be 'tpm_clean' or "
            "'tpm_clean_log1p' (the artifact ships only in clean_tpm_16_9_75)"
        )
    if format not in ("wide", "long"):
        raise ValueError("format must be 'wide' or 'long'")

    import oncoref

    out = oncoref.representative_cohort_samples(
        cancer_types,
        k=k,
        normalize=normalize,
        format=format,
        include_provenance=include_provenance,
        representative_id_style="pirlygenes",
        sample_qc="artifact",  # serve each cohort under its baked QC policy
    )
    # oncoref's long-format provenance is a superset; project to pirlygenes'
    # documented columns so the contract is unchanged for consumers.
    if format == "long" and include_provenance:
        keep = ["Ensembl_Gene_ID", "Symbol", "cancer_code", "representative_id",
                "expression", "source_cohort", "source_project", "n_cohort_samples"]
        out = out[[c for c in keep if c in out.columns]]
    return out.reset_index(drop=True)


# ---------- accessors: per-gene × cohort percentile vectors (#298) ----------


def available_percentile_cohorts() -> list[str]:
    """Cohort codes that ship a per-gene percentile-vector artifact (sorted).

    Delegated to oncoref (pirlygenes#208 / #298). Aggregate reference
    availability does not imply percentile availability; this function is the
    capability authority for the per-sample-derived percentile artifact."""
    import oncoref

    # Gene-level percentiles are scope-independent (oncoref's ``scope`` selects
    # gene- vs proteoform-level; the default suffices for the gene-level vector).
    return sorted(oncoref.available_percentile_cohorts())


def cohort_gene_percentiles(cancer_type, *, as_tpm: bool = True) -> pd.DataFrame:
    """Tail-weighted per-gene percentile vector for one cohort (#298).

    One row per gene (``Ensembl_Gene_ID`` + ``Symbol``) with 26 breakpoint
    columns — ``p0, p1, p5, p10 … p90, p95, p96, p97, p98, p99, p100`` — dense in
    the actionable upper tail, so a consumer can place a sample's gene as a
    **percentile rank within the cohort** instead of an absolute TPM.

    Computed on the biological clean_tpm_16_9_75 view. ``as_tpm=True`` (default)
    returns clean-TPM values, ``as_tpm=False`` the stored ``log1p`` values.

    Delegated to oncoref (pirlygenes#208); reads the cohort under its baked QC
    policy. Raises ``ValueError`` if the cohort has no per-sample data
    (summary-only cohorts have no vector — their coarse percentiles are in
    :func:`cancer_reference_expression`).
    """
    from oncoref.source_matrices import SourceMatrixError

    import oncoref

    from ..gene_sets_cancer import resolve_cancer_type

    code = resolve_cancer_type(cancer_type)
    try:
        # Gene-level percentiles are scope-independent (see
        # available_percentile_cohorts); no ``scope`` needed.
        df = oncoref.cohort_gene_percentiles(
            code, as_tpm=as_tpm, sample_qc="artifact", auto_fetch=True)
    except SourceMatrixError as err:
        raise ValueError(
            f"no percentile vector available for {code!r} — either it is a "
            f"summary-only cohort (no per-sample data; its coarse "
            f"p5/p10/p90/p95 are in cancer_reference_expression) or its "
            f"per-sample matrix could not be loaded. See "
            f"available_percentile_cohorts() for cohorts that ship one."
        ) from err
    return df.reset_index(drop=True)
