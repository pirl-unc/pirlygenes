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

"""Compatibility schema projection, source/microarray-proxy filtering,
cross-source pooling, and owner delegation predicates."""

from __future__ import annotations

from functools import lru_cache
from typing import Hashable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from ._reference_catalog import (
    _EMPTY_REFERENCE_SOURCE_COHORT,
    _oncoref_artifact_reference_code_set,
    _oncoref_summary_reference_code_set,
    _owner_physical_source_cohorts,
    _string_id_columns,
)


_REFERENCE_LONG_ID_COLUMNS = [
    "Ensembl_Gene_ID",
    "Symbol",
    "Proteoform_ID",
    "Member_Ensembl_Gene_IDs",
    "cancer_code",
    "source_cohort",
]
_REFERENCE_LONG_PROVENANCE_COLUMNS = [
    "source_project",
    "source_version",
    "n_samples",
    "n_detected",
    "processing_pipeline",
    "notes",
]
_REFERENCE_POOLED_PROVENANCE_COLUMNS = [
    "n_samples",
    "n_detected",
    "source_project",
    "processing_pipeline",
]
_REFERENCE_LONG_VALUE_COLUMNS = ["normalization", "expression", "q1", "q3"]


def _reference_compatibility_columns(
    *, include_provenance: bool, pool: bool
) -> list[str]:
    columns = list(_REFERENCE_LONG_ID_COLUMNS)
    if include_provenance:
        columns += (
            _REFERENCE_POOLED_PROVENANCE_COLUMNS
            if pool
            else _REFERENCE_LONG_PROVENANCE_COLUMNS
        )
    return columns + _REFERENCE_LONG_VALUE_COLUMNS


def _project_oncoref_reference_schema(
    delegated: pd.DataFrame,
    *,
    include_provenance: bool,
    pool: bool,
) -> pd.DataFrame:
    """Project oncoref's provenance superset onto pirlygenes' public schema."""
    columns = _reference_compatibility_columns(
        include_provenance=include_provenance,
        pool=pool,
    )
    out = delegated.copy()
    for column in columns:
        if column not in out.columns:
            out[column] = (
                np.nan
                if column in {"n_samples", "n_detected", "expression", "q1", "q3"}
                else pd.NA
            )
    out = out[columns]
    return _string_id_columns(
        out,
        "Ensembl_Gene_ID",
        "Symbol",
        "Proteoform_ID",
        "Member_Ensembl_Gene_IDs",
        "cancer_code",
        "source_cohort",
        "normalization",
    )


def _compatibility_availability_records(
    records: Iterable[dict], *, label: str
) -> list[dict]:
    out = []
    for record in records:
        adapted = dict(record)
        adapted["normalization"] = label
        out.append(adapted)
    return out


def _reference_compatibility_source_cohorts(
    source_kind: Optional[str | Iterable[str]],
    source_cohort: Optional[str | Iterable[str]],
) -> Optional[list[str] | str]:
    """Resolve pirlygenes source-kind semantics to exact cohort filters.

    Pirlygenes' cohort registry is the compatibility authority for ``kind``.
    Resolving kinds to cohort IDs before delegation preserves that public
    contract and ensures filtering occurs before oncoref pools source rows.

    ``source_cohort`` itself is exact. In particular, the generic Treehouse
    TCGA-samples cohort and the SARC-histology cohort are distinct upstream
    identities and are never expanded into each other. Exact deprecated IDs are
    canonicalized by oncoref; an explicitly empty selection returns a
    nonmatching sentinel so downstream callers and mocks consistently observe
    an empty source filter.
    """
    if source_cohort is None:
        delegated_filter = None
    else:
        requested = (
            [source_cohort]
            if isinstance(source_cohort, str)
            else list(source_cohort)
        )
        expanded = list(dict.fromkeys(
            cohort
            for value in requested
            for cohort in _owner_physical_source_cohorts(str(value))
        ))
        delegated_filter = (
            expanded[0]
            if isinstance(source_cohort, str) and len(expanded) == 1
            else expanded
        )
    if source_kind is None:
        if source_cohort is not None:
            requested = (
                [delegated_filter]
                if isinstance(delegated_filter, str)
                else delegated_filter
            )
            if not requested or not any(str(cohort) for cohort in requested):
                return [_EMPTY_REFERENCE_SOURCE_COHORT]
        return delegated_filter

    requested_kinds = (
        [source_kind] if isinstance(source_kind, str) else list(source_kind)
    )
    requested_kinds = {str(kind) for kind in requested_kinds if str(kind)}
    from ..gene_sets_cancer import cohort_registry_df

    registry = cohort_registry_df()
    matching = registry.loc[
        registry["kind"].astype(str).isin(requested_kinds), "cohort_id"
    ].astype(str).tolist()
    allowed = list(dict.fromkeys(
        cohort
        for value in matching
        for cohort in _owner_physical_source_cohorts(value)
    ))

    if delegated_filter is not None:
        requested = (
            [delegated_filter]
            if isinstance(delegated_filter, str)
            else delegated_filter
        )
        allowed_set = set(allowed)
        allowed = [cohort for cohort in requested if cohort in allowed_set]

    return allowed or [_EMPTY_REFERENCE_SOURCE_COHORT]


def _partition_reference_codes_by_owner_view(
    cancer_types: Optional[str | Iterable[str]],
) -> tuple[Optional[list[str]], list[str]]:
    """Split requests between the compatibility summary and artifact views.

    A code stays on the historical all-source summary view whenever that view
    can serve it. Only codes absent there are delegated to the canonical
    artifact view. This preserves source-union behavior while making future
    artifact-only cohorts visible without a cohort-name allowlist.
    """
    artifact_only = (
        _oncoref_artifact_reference_code_set()
        - _oncoref_summary_reference_code_set()
    )
    if cancer_types is None:
        return None, sorted(artifact_only)
    requested = (
        [cancer_types] if isinstance(cancer_types, str) else list(cancer_types)
    )
    return (
        [code for code in requested if str(code) not in artifact_only],
        [str(code) for code in requested if str(code) in artifact_only],
    )


def _artifact_record_matches_source_filter(
    record: dict,
    *,
    source_cohorts: Optional[str | Iterable[str]],
    exclude_microarray_proxy: bool,
) -> bool:
    if source_cohorts is not None:
        allowed = (
            {str(source_cohorts)}
            if isinstance(source_cohorts, str)
            else {str(value) for value in source_cohorts}
        )
        if str(record.get("source_cohort", "")) not in allowed:
            return False
    if exclude_microarray_proxy:
        source_text = " ".join(
            str(record.get(column, ""))
            for column in (
                "source_scale_class",
                "source_type",
                "processing_pipeline",
                "notes",
            )
        ).lower()
        if any(token in source_text for token in (
            "microarray", "tpm_proxy", "tpm-proxy", "tpm proxy",
        )):
            return False
    return True


def _reference_record_is_microarray_proxy(record: Mapping[Hashable, object]) -> bool:
    """Classify proxy-scale references from structured owner provenance.

    Used when filtering cached unfiltered summary slices or artifact-only
    responses locally without triggering a second upstream fetch. Prefers
    structured ``source_scale_class`` / ``source_type`` fields with a text
    fallback for older metadata.
    """
    scale = str(record.get("source_scale_class", "")).lower()
    source_type = str(record.get("source_type", "")).lower()
    text = " ".join(
        str(record.get(column, ""))
        for column in ("processing_pipeline", "notes")
    ).lower()
    return (
        scale == "microarray_tpm_proxy"
        or "microarray" in source_type
        or any(token in text for token in (
            "microarray", "tpm_proxy", "tpm-proxy", "tpm proxy",
        ))
    )


@lru_cache(maxsize=32)
def _oncoref_summary_microarray_proxy_pairs(
    cancer_codes: Optional[tuple[str, ...]],
) -> frozenset[tuple[str, str]]:
    """Return structured proxy identities from oncoref's compact manifest."""
    import oncoref

    availability = oncoref.cancer_reference_expression_availability(
        cancer_types=None if cancer_codes is None else list(cancer_codes),
        normalize="tpm_clean",
        sample_qc="all",
        reference_source="summary_rows_all",
        all_sources=True,
    )
    records = availability.loc[availability["available"].eq(True)].to_dict("records")
    return frozenset(
        (
            str(record.get("cancer_code", "")),
            str(record.get("source_cohort", "")),
        )
        for record in records
        if _reference_record_is_microarray_proxy(record)
    )


def _filter_delegated_microarray_proxy(
    frame: pd.DataFrame,
    attrs: dict,
    *,
    blocked_pairs: Iterable[tuple[str, str]] = (),
) -> tuple[pd.DataFrame, dict]:
    """Enforce proxy exclusion against public structured availability data."""
    availability = []
    blocked = set(blocked_pairs)
    for original in attrs.get("availability", []):
        record = dict(original)
        pair = (
            str(record.get("cancer_code", "")),
            str(record.get("source_cohort", "")),
        )
        if record.get("available") and (
            pair in blocked or _reference_record_is_microarray_proxy(record)
        ):
            record["available"] = False
            record["missing_reason"] = "microarray_proxy_excluded"
            blocked.add(pair)
        availability.append(record)

    out = frame
    if blocked and {"cancer_code", "source_cohort"} <= set(frame.columns):
        pairs = pd.Series(
            list(zip(
                frame["cancer_code"].astype(str),
                frame["source_cohort"].astype(str),
            )),
            index=frame.index,
        )
        out = frame.loc[~pairs.isin(blocked)].copy()

    adapted_attrs = dict(attrs)
    adapted_attrs["availability"] = availability
    adapted_attrs["missing_requests"] = [
        record for record in availability if not record.get("available")
    ]
    return out, adapted_attrs


def _pool_reference_compatibility_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Pool cached unfiltered summary/artifact slices into one row per gene ID.

    The local LRU cache fetches ``pool=False`` per-code slices so both pooled
    and unpooled queries reuse the same cached frames; pooling here combines
    per-source summary and artifact rows after ``gene_id_style='pirlygenes'``
    projection with one sample-weighted row per public gene ID.
    """
    if frame.empty:
        return frame.copy()

    keys = [
        column
        for column in ("cancer_code", "normalization", "Ensembl_Gene_ID")
        if column in frame.columns
    ]
    source_keys = [*keys, "source_cohort"]
    working = frame.copy()
    symbols = working.get("Symbol", pd.Series("", index=working.index))
    symbol_text = symbols.astype("string").fillna("").astype(str)
    # If a remapped legacy row carries its retired ENSG as Symbol, prefer the
    # companion row with a genuine display symbol before source de-duplication.
    working["_symbol_score"] = (
        symbol_text.ne("") & ~symbol_text.str.startswith("ENSG")
    ).astype(int)
    per_source = (
        working.sort_values("_symbol_score", ascending=False, kind="stable")
        .drop_duplicates(source_keys, keep="first")
    )

    expression = pd.to_numeric(per_source["expression"], errors="coerce")
    if "n_samples" in per_source.columns:
        weights = pd.to_numeric(per_source["n_samples"], errors="coerce")
    else:
        weights = pd.Series(1.0, index=per_source.index)
    weights = weights.fillna(1.0)
    valid = expression.notna() & weights.gt(0)
    per_source["_weighted_expression"] = expression.where(valid, 0.0) * weights.where(
        valid, 0.0
    )
    per_source["_effective_weight"] = weights.where(valid, 0.0)
    if "n_detected" in per_source.columns:
        per_source["_n_detected"] = pd.to_numeric(
            per_source["n_detected"], errors="coerce"
        ).fillna(0.0)
    else:
        per_source["_n_detected"] = 0.0

    grouped = per_source.groupby(keys, dropna=False, sort=False, observed=True)
    aggregates = grouped.agg(
        _weighted_expression=("_weighted_expression", "sum"),
        n_samples=("_effective_weight", "sum"),
        n_detected=("_n_detected", "sum"),
    ).reset_index()
    aggregates["expression"] = (
        aggregates["_weighted_expression"] / aggregates["n_samples"]
    ).where(aggregates["n_samples"].gt(0))
    aggregates = aggregates.drop(columns="_weighted_expression")

    base = (
        per_source.sort_values("_symbol_score", ascending=False, kind="stable")
        .drop_duplicates(keys, keep="first")
        .drop(columns=[
            "_symbol_score",
            "_weighted_expression",
            "_effective_weight",
            "_n_detected",
            "expression",
            "n_samples",
            "n_detected",
            "q1",
            "q3",
        ], errors="ignore")
    )
    out = base.merge(aggregates, on=keys, how="left", validate="one_to_one")
    from ..gene_canonicalization import canonical_gene_symbol

    out["Symbol"] = [
        canonical_gene_symbol(str(gene_id), fallback=str(symbol))
        for gene_id, symbol in zip(out["Ensembl_Gene_ID"], out["Symbol"])
    ]
    out["source_cohort"] = "POOLED"
    out["source_project"] = "pooled"
    out["processing_pipeline"] = "pooled_n_weighted"
    out["q1"] = np.nan
    out["q3"] = np.nan
    return out


def _filter_artifact_reference_source(
    frame: pd.DataFrame,
    *,
    source_cohorts: Optional[str | Iterable[str]],
    exclude_microarray_proxy: bool,
) -> pd.DataFrame:
    """Apply source-union filters to an artifact-only delegated result."""
    attrs = dict(frame.attrs)
    availability = []
    allowed_pairs = set()
    allowed_cohorts_by_code = {}
    for original in attrs.get("availability", []):
        record = dict(original)
        allowed = bool(record.get("available")) and (
            _artifact_record_matches_source_filter(
                record,
                source_cohorts=source_cohorts,
                exclude_microarray_proxy=exclude_microarray_proxy,
            )
        )
        if record.get("available") and not allowed:
            record["available"] = False
            record["missing_reason"] = "no_reference_artifact_matching_source_filter"
        if allowed:
            code = str(record.get("cancer_code", ""))
            cohort = str(record.get("source_cohort", ""))
            allowed_pairs.add((code, cohort))
            allowed_cohorts_by_code[code] = cohort
        availability.append(record)

    if frame.empty:
        out = frame.copy()
    elif "source_cohort" in frame.columns:
        pairs = pd.Series(
            list(zip(
                frame["cancer_code"].astype(str),
                frame["source_cohort"].astype(str),
            )),
            index=frame.index,
        )
        out = frame.loc[pairs.isin(allowed_pairs)].copy()
    else:
        # oncoref omits provenance columns from artifact output when
        # include_provenance=False. Pirlygenes keeps source_cohort as a stable
        # identity column, so recover it from the same availability record used
        # to decide whether the row is selectable.
        codes = frame["cancer_code"].astype(str)
        out = frame.loc[codes.isin(allowed_cohorts_by_code)].copy()
        out["source_cohort"] = (
            out["cancer_code"].astype(str).map(allowed_cohorts_by_code)
        )
    out.attrs.update(attrs)
    out.attrs["availability"] = availability
    out.attrs["missing_requests"] = [
        record for record in availability if not record.get("available")
    ]
    return out


def _artifact_sample_qc_by_code(codes: Sequence[str]) -> dict[str, str]:
    """Return each artifact's effective build-QC policy for raw recomputes."""
    import oncoref

    availability = oncoref.cancer_reference_expression_availability(
        cancer_types=codes,
        normalize="tpm_clean",
        sample_qc="artifact",
        reference_source="artifact",
    )
    valid = {"pass", "pass_or_warn", "all"}
    policies = {}
    for record in availability.loc[availability["available"]].to_dict("records"):
        policy = str(record.get("artifact_sample_qc", ""))
        if policy in valid:
            policies[str(record["cancer_code"])] = policy
    return policies


_ONCOREF_DELEGATED_MODE_LABELS = {
    "tpm": "tpm",
    "tpm_raw": "tpm",
    "TPM": "tpm",
    "tpm_clean": "tpm_clean",
    "TPM_clean": "tpm_clean",
    "tpm_clean_biological": "tpm_clean",
}


def is_default_oncoref_reference_delegate() -> bool:
    """Return whether ``oncoref.cancer_reference_expression`` is unmodified.

    Tests that monkeypatch ``oncoref.cancer_reference_expression`` bypass the
    delegated cache and multi-mode batching so mocks observe the exact
    per-mode call sequence.
    """
    import oncoref
    from oncoref import expression as oncoref_expression

    delegate = oncoref.cancer_reference_expression
    return (
        delegate is oncoref_expression.cancer_reference_expression
        and getattr(delegate, "__module__", "") == "oncoref.expression"
        and getattr(delegate, "__qualname__", "") == "cancer_reference_expression"
    )


def filter_cached_reference_genes(
    df: pd.DataFrame,
    genes: Sequence[str],
) -> pd.DataFrame:
    """Filter a cached pirlygenes-styled reference frame using oncoref's gene match rules."""
    if df.empty:
        return df.iloc[0:0].copy()
    from oncoref.gene_ids import is_ensembl_gene_id, resolve_ensembl_id, unversioned

    wanted = {str(g) for g in genes}
    wanted_unversioned = {unversioned(g) for g in wanted}
    wanted_resolved: set[str] = set()
    for gene in wanted:
        base = unversioned(gene)
        if is_ensembl_gene_id(base):
            resolved = unversioned(resolve_ensembl_id(base))
            wanted_unversioned.add(resolved)
            wanted_resolved.add(resolved)
    ids = df["Ensembl_Gene_ID"].astype(str)
    mask = ids.isin(wanted) | df["Symbol"].astype(str).isin(wanted)
    if wanted_resolved:
        ids_unversioned = ids.map(unversioned)
        mask |= ids_unversioned.isin(wanted_unversioned)
        # pirlygenes-styled rows can retain legacy ENSG IDs (e.g. PAXX); resolve
        # row IDs to canonical space so canonical ENSG queries still match.
        mask |= ids_unversioned.map(resolve_ensembl_id).isin(wanted_resolved)
    return df.loc[mask].reset_index(drop=True)
