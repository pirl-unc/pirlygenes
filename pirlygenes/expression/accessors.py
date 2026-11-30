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

"""Cancer reference expression matrices + lightweight normalization.

This module is the stable public facade for the curated cross-cohort
expression panels and lightweight normalization helpers shipped by
``pirlygenes``. Implementation lives in focused private submodules under
:mod:`pirlygenes.expression`:

* :mod:`._transforms` — column discovery, gene-row canonicalization, and
  composable normalization/filtering helpers.
* :mod:`._reference_catalog` — source-agnostic tumor reference registry,
  availability manifests, code resolution, and matched-normal marker panels.
* :mod:`._reference_compat` — compatibility schema projection, source and
  microarray-proxy filtering, cross-source pooling, and delegation predicates.
* :mod:`._reference_cache` — bounded in-process LRU cache and batched
  delegated reference fetchers.
* :mod:`._reference_expression` — :func:`cancer_reference_expression` and
  wide/long assembly.
* :mod:`._cohort_matrices` — unified canonical cohort expression matrices,
  representative per-sample vectors, and per-gene cohort percentiles.
* :mod:`._pan_cancer` — :func:`pan_cancer_expression`,
  :func:`cancer_expression`, :func:`cancer_enriched_genes`,
  :func:`hpa_cell_type_expression`, and :func:`estimate_signatures`.

Returned frames are always ``.copy()``'d from cached sources; callers can
mutate freely.
"""

from __future__ import annotations

from ..load_dataset import get_data as get_data
from ._cohort_matrices import (
    COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE,
    COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION,
    CohortExpressionMatrices,
    _ARTIFACT_METADATA_FILE as _ARTIFACT_METADATA_FILE,
    _COHORT_MATRICES_DIR as _COHORT_MATRICES_DIR,
    _COHORT_MATRIX_FILES as _COHORT_MATRIX_FILES,
    _COHORT_MATRIX_ID_COLS as _COHORT_MATRIX_ID_COLS,
    _OWNER_METADATA_UNAVAILABLE_ERRORS as _OWNER_METADATA_UNAVAILABLE_ERRORS,
    _apply_cohort_matrix_filters as _apply_cohort_matrix_filters,
    _artifact_metadata as _artifact_metadata,
    _bundle_subdir as _bundle_subdir,
    _canonicalize_matrix_rows as _canonicalize_matrix_rows,
    _canonicalize_source_cohort_ids as _canonicalize_source_cohort_ids,
    _cohort_expression_matrices_from_reference as _cohort_expression_matrices_from_reference,
    _cohort_matrices_present as _cohort_matrices_present,
    _cohort_matrices_root as _cohort_matrices_root,
    _cohort_matrices_usable as _cohort_matrices_usable,
    _cohort_value_cols as _cohort_value_cols,
    _drop_all_missing_cohort_columns as _drop_all_missing_cohort_columns,
    _drop_unmeasured_gene_rows as _drop_unmeasured_gene_rows,
    _filter_canonical_matrix_genes as _filter_canonical_matrix_genes,
    _filter_cohort_matrix_provenance as _filter_cohort_matrix_provenance,
    _load_precomputed_cohort_matrices as _load_precomputed_cohort_matrices,
    _object_column_index as _object_column_index,
    _pivot_expression_matrix as _pivot_expression_matrix,
    _refresh_cohort_matrix_provenance as _refresh_cohort_matrix_provenance,
    _select_cohort_columns as _select_cohort_columns,
    _select_cohort_matrix_rows as _select_cohort_matrix_rows,
    _shared_full_canonical_cohort_matrices as _shared_full_canonical_cohort_matrices,
    _shared_rebuilt_canonical_cohort_matrices as _shared_rebuilt_canonical_cohort_matrices,
    _valid_full_matrices as _valid_full_matrices,
    available_percentile_cohorts,
    available_representative_cohorts,
    build_canonical_cohort_expression_matrices,
    cohort_expression_matrices,
    cohort_expression_matrices_metadata,
    cohort_gene_percentiles,
    refresh_cohort_matrix_provenance,
    representative_cohort_samples,
)
from ._pan_cancer import (
    PAN_CANCER_ROLLUP_MEMBERS,
    _PAN_ANALYSIS_VALUE_COL_PREFIXES as _PAN_ANALYSIS_VALUE_COL_PREFIXES,
    _PAN_NORMALIZED_CACHE_MAXSIZE as _PAN_NORMALIZED_CACHE_MAXSIZE,
    _PAN_NORMALIZED_FRAME_CACHE as _PAN_NORMALIZED_FRAME_CACHE,
    _PAN_NORMALIZED_SUFFIXES as _PAN_NORMALIZED_SUFFIXES,
    _PAN_NORMALIZED_VALUE_COL_PREFIXES as _PAN_NORMALIZED_VALUE_COL_PREFIXES,
    _PAN_NORMALIZE_DEPENDENCIES as _PAN_NORMALIZE_DEPENDENCIES,
    _VALID_NORMALIZE_PAN as _VALID_NORMALIZE_PAN,
    _VALID_NORMALIZE_PAN_DISPLAY as _VALID_NORMALIZE_PAN_DISPLAY,
    _add_pan_normalized_value_cols as _add_pan_normalized_value_cols,
    _canonical_pan_normalize_token as _canonical_pan_normalize_token,
    _load_pan_rollup_frame as _load_pan_rollup_frame,
    _pan_analysis_value_cols as _pan_analysis_value_cols,
    _pan_computed_rollup_frame as _pan_computed_rollup_frame,
    _pan_normalized_col_name as _pan_normalized_col_name,
    _pan_public_col_name as _pan_public_col_name,
    _pan_reference_frame as _pan_reference_frame,
    _pan_source_reference_frame as _pan_source_reference_frame,
    _rename_pan_expression_columns_entity_first as _rename_pan_expression_columns_entity_first,
    _resolve_pan_normalize_modes as _resolve_pan_normalize_modes,
    cancer_enriched_genes,
    cancer_expression,
    estimate_signatures,
    hpa_cell_type_expression,
    pan_cancer_expression,
)
from ._reference_cache import (
    DelegatedReferenceExpressionCache,
    _DELEGATED_REFERENCE_CACHE as _DELEGATED_REFERENCE_CACHE,
    _derive_filtered_summary_from_cache as _derive_filtered_summary_from_cache,
    _fetch_delegated_artifact_frame as _fetch_delegated_artifact_frame,
    _fetch_delegated_summary_frame as _fetch_delegated_summary_frame,
    _prefetch_delegated_reference_modes as _prefetch_delegated_reference_modes,
    _reassemble_cached_entries as _reassemble_cached_entries,
)
from ._reference_catalog import (
    _EMPTY_REFERENCE_SOURCE_COHORT as _EMPTY_REFERENCE_SOURCE_COHORT,
    _HISTORICAL_REFERENCE_SOURCE_COHORTS as _HISTORICAL_REFERENCE_SOURCE_COHORTS,
    _REFERENCE_NORMALIZE_ALIASES as _REFERENCE_NORMALIZE_ALIASES,
    _REFERENCE_VALUE_COLUMNS as _REFERENCE_VALUE_COLUMNS,
    _SHARED_REFERENCE_DERIVATION_CACHE as _SHARED_REFERENCE_DERIVATION_CACHE,
    _T as _T,
    _build_available_references as _build_available_references,
    _filter_cancer_code as _filter_cancer_code,
    _has_cancer_reference as _has_cancer_reference,
    _is_nonphysical_reference_source_cohort as _is_nonphysical_reference_source_cohort,
    _load_available_reference_manifest as _load_available_reference_manifest,
    _load_cancer_expression_source_candidates as _load_cancer_expression_source_candidates,
    _load_cancer_reference_expression as _load_cancer_reference_expression,
    _oncoref_artifact_reference_code_set as _oncoref_artifact_reference_code_set,
    _oncoref_reference_code_set as _oncoref_reference_code_set,
    _oncoref_summary_reference_code_set as _oncoref_summary_reference_code_set,
    _oncoref_summary_source_cohort_set as _oncoref_summary_source_cohort_set,
    _owner_physical_source_cohorts as _owner_physical_source_cohorts,
    _pan_expression_codes as _pan_expression_codes,
    _reference_cohort_summaries as _reference_cohort_summaries,
    _reference_compatibility_genes as _reference_compatibility_genes,
    _reference_expr_value as _reference_expr_value,
    _reference_indices_by_code as _reference_indices_by_code,
    _reference_long_from_summary_frame as _reference_long_from_summary_frame,
    _reference_slice_by_codes as _reference_slice_by_codes,
    _registry_parent_codes as _registry_parent_codes,
    _resolve_cancer_types as _resolve_cancer_types,
    _resolve_expression_reference_code as _resolve_expression_reference_code,
    _resolve_expression_reference_code_from_lookups as _resolve_expression_reference_code_from_lookups,
    _resolve_reference_normalize_modes as _resolve_reference_normalize_modes,
    _shared_reference_derivation as _shared_reference_derivation,
    _string_id_columns as _string_id_columns,
    _validate_reference_format as _validate_reference_format,
    available_cancer_expression_references,
    cancer_code_sources as cancer_code_sources,
    cancer_expression_reference_status,
    cancer_expression_source_candidates,
    heme_tumor_up_vs_matched_normal,
    owner_percentile_artifacts_are_local,
    source_prefixed_references as source_prefixed_references,
    tumor_up_vs_matched_normal,
)
from ._reference_compat import (
    _ONCOREF_DELEGATED_MODE_LABELS as _ONCOREF_DELEGATED_MODE_LABELS,
    _REFERENCE_LONG_ID_COLUMNS as _REFERENCE_LONG_ID_COLUMNS,
    _REFERENCE_LONG_PROVENANCE_COLUMNS as _REFERENCE_LONG_PROVENANCE_COLUMNS,
    _REFERENCE_LONG_VALUE_COLUMNS as _REFERENCE_LONG_VALUE_COLUMNS,
    _REFERENCE_POOLED_PROVENANCE_COLUMNS as _REFERENCE_POOLED_PROVENANCE_COLUMNS,
    _artifact_record_matches_source_filter as _artifact_record_matches_source_filter,
    _artifact_sample_qc_by_code as _artifact_sample_qc_by_code,
    _compatibility_availability_records as _compatibility_availability_records,
    _filter_artifact_reference_source as _filter_artifact_reference_source,
    _filter_delegated_microarray_proxy as _filter_delegated_microarray_proxy,
    _oncoref_summary_microarray_proxy_pairs as _oncoref_summary_microarray_proxy_pairs,
    _partition_reference_codes_by_owner_view as _partition_reference_codes_by_owner_view,
    _pool_reference_compatibility_rows as _pool_reference_compatibility_rows,
    _project_oncoref_reference_schema as _project_oncoref_reference_schema,
    _reference_compatibility_columns as _reference_compatibility_columns,
    _reference_compatibility_source_cohorts as _reference_compatibility_source_cohorts,
    _reference_record_is_microarray_proxy as _reference_record_is_microarray_proxy,
    filter_cached_reference_genes,
    is_default_oncoref_reference_delegate,
)
from ._reference_expression import (
    _merge_reference_compatibility_attrs as _merge_reference_compatibility_attrs,
    _oncoref_reference_mode as _oncoref_reference_mode,
    _reference_wide_from_delegated_long as _reference_wide_from_delegated_long,
    cancer_reference_expression,
)
from ._transforms import (
    _VALUE_COL_PREFIXES as _VALUE_COL_PREFIXES,
    _VALUE_COL_SUFFIXES as _VALUE_COL_SUFFIXES,
    _apply_pipeline as _apply_pipeline,
    _default_value_cols as _default_value_cols,
    _resolve_id_col as _resolve_id_col,
    canonicalize_expression_gene_rows,
    filter_technical_rna,
    filter_to_genes,
    log1p_transform,
    log2_transform,
    normalize_to_housekeeping,
    technical_rna_gene_ids,
)


def clear_reference_expression_cache() -> None:
    """Clear pirlygenes' in-process reference and pan-cancer expression caches.

    Clears delegated ``oncoref`` reference expression slices, normalized
    pan-cancer expression base frames, compact owner availability lookups, and
    loaded precomputed cohort matrices. Call this in tests or tooling after
    modifying cached reference bundles on disk.
    """
    _DELEGATED_REFERENCE_CACHE.clear()
    _PAN_NORMALIZED_FRAME_CACHE.clear()
    _SHARED_REFERENCE_DERIVATION_CACHE.clear()
    _pan_reference_frame.cache_clear()
    _pan_source_reference_frame.cache_clear()
    _load_pan_rollup_frame.cache_clear()
    _oncoref_summary_reference_code_set.cache_clear()
    _oncoref_summary_source_cohort_set.cache_clear()
    _oncoref_artifact_reference_code_set.cache_clear()
    _oncoref_reference_code_set.cache_clear()
    _oncoref_summary_microarray_proxy_pairs.cache_clear()
    _owner_physical_source_cohorts.cache_clear()
    _load_available_reference_manifest.cache_clear()
    _load_precomputed_cohort_matrices.cache_clear()


__all__ = [
    # artifact contracts/builders
    "PAN_CANCER_ROLLUP_MEMBERS",
    "COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE",
    "COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION",
    "canonicalize_expression_gene_rows",
    "build_canonical_cohort_expression_matrices",
    "DelegatedReferenceExpressionCache",
    "clear_reference_expression_cache",
    "filter_cached_reference_genes",
    "is_default_oncoref_reference_delegate",
    "owner_percentile_artifacts_are_local",
    "refresh_cohort_matrix_provenance",
    # accessors
    "pan_cancer_expression",
    "cancer_reference_expression",
    "available_cancer_expression_references",
    "cancer_expression_reference_status",
    "cancer_expression_source_candidates",
    "representative_cohort_samples",
    "available_representative_cohorts",
    "cohort_gene_percentiles",
    "available_percentile_cohorts",
    "cohort_expression_matrices",
    "cohort_expression_matrices_metadata",
    "CohortExpressionMatrices",
    "tumor_up_vs_matched_normal",
    "heme_tumor_up_vs_matched_normal",
    "cancer_expression",
    "cancer_enriched_genes",
    "hpa_cell_type_expression",
    "estimate_signatures",
    # normalization
    "normalize_to_housekeeping",
    "log1p_transform",
    "log2_transform",
    "filter_technical_rna",
    "filter_to_genes",
    "technical_rna_gene_ids",
]
