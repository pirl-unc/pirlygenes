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

"""Source-agnostic tumor reference expression accessor
(:func:`cancer_reference_expression`) and delegated wide/long builders."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from ._reference_cache import (
    _fetch_delegated_artifact_frame,
    _fetch_delegated_summary_frame,
    _prefetch_delegated_reference_modes,
)
from ._reference_catalog import (
    _REFERENCE_VALUE_COLUMNS,
    _oncoref_reference_code_set,
    _reference_compatibility_genes,
    _resolve_cancer_types,
    _resolve_reference_normalize_modes,
    _string_id_columns,
    _validate_reference_format,
)
from ._reference_compat import (
    _artifact_sample_qc_by_code,
    _compatibility_availability_records,
    _filter_artifact_reference_source,
    _filter_delegated_microarray_proxy,
    _oncoref_summary_microarray_proxy_pairs,
    _partition_reference_codes_by_owner_view,
    _pool_reference_compatibility_rows,
    _project_oncoref_reference_schema,
    _reference_compatibility_columns,
    _reference_compatibility_source_cohorts,
)
from ._transforms import _accessor_attr


def _oncoref_reference_mode(
    *,
    cancer_types: Optional[str | Iterable[str]],
    genes: Optional[Iterable[str]],
    mode: str,
    include_provenance: bool,
    exclude_microarray_proxy: bool,
    source_kind: Optional[str | Iterable[str]],
    source_cohort: Optional[str | Iterable[str]],
    collapse_protein_identical: bool,
    collapse_cdna_identical: bool,
    pool: bool,
) -> pd.DataFrame:
    """Delegate one legacy normalization mode and adapt its labels/schema."""
    # Derive both historical log views from delegated linear summaries. Besides
    # keeping one deterministic transform, this ensures identical-locus collapse
    # and pooling happen in linear space before log1p.
    delegated_mode = (
        mode.removesuffix("_log1p") if mode.endswith("_log1p") else mode
    )
    requested_genes = (
        None
        if genes is None
        else ([genes] if isinstance(genes, str) else list(genes))
    )
    requested_source_cohort = (
        None
        if source_cohort is None
        else (
            source_cohort
            if isinstance(source_cohort, str)
            else list(source_cohort)
        )
    )
    compatibility_genes = _reference_compatibility_genes(requested_genes)
    delegated_source_cohort = _reference_compatibility_source_cohorts(
        source_kind,
        requested_source_cohort,
    )
    summary_codes, artifact_codes = _partition_reference_codes_by_owner_view(
        cancer_types
    )
    delegated_parts: list[pd.DataFrame] = []
    if summary_codes is None or summary_codes:
        delegated_parts.append(
            _fetch_delegated_summary_frame(
                summary_codes=summary_codes,
                compatibility_genes=compatibility_genes,
                delegated_mode=delegated_mode,
                include_provenance=include_provenance,
                pool=pool,
                delegated_source_cohort=delegated_source_cohort,
                exclude_microarray_proxy=exclude_microarray_proxy,
                collapse_cdna_identical=collapse_cdna_identical,
                collapse_protein_identical=collapse_protein_identical,
            )
        )

    if artifact_codes:
        if delegated_mode == "tpm":
            policies = _artifact_sample_qc_by_code(artifact_codes)
            artifact_groups: dict[str, list[str]] = {}
            for code in artifact_codes:
                # oncoref's strict-pass default is the conservative fallback
                # for legacy metadata without a recorded effective policy.
                artifact_groups.setdefault(policies.get(code, "pass"), []).append(code)
        else:
            artifact_groups = {"artifact": artifact_codes}

        for sample_qc, codes in artifact_groups.items():
            artifact = _fetch_delegated_artifact_frame(
                codes=codes,
                compatibility_genes=compatibility_genes,
                delegated_mode=delegated_mode,
                sample_qc=sample_qc,
                include_provenance=include_provenance,
                pool=pool,
                collapse_cdna_identical=collapse_cdna_identical,
                collapse_protein_identical=collapse_protein_identical,
            )
            artifact = _filter_artifact_reference_source(
                artifact,
                source_cohorts=delegated_source_cohort,
                exclude_microarray_proxy=exclude_microarray_proxy,
            )
            artifact_attrs = dict(artifact.attrs)
            sample_counts = {
                str(record.get("cancer_code", "")): record.get(
                    "n_reference_samples", np.nan
                )
                for record in artifact_attrs.get("availability", [])
            }
            if include_provenance and "n_samples" in artifact.columns:
                missing_samples = artifact["n_samples"].isna()
                artifact.loc[missing_samples, "n_samples"] = (
                    artifact.loc[missing_samples, "cancer_code"]
                    .astype(str)
                    .map(sample_counts)
                )
            artifact.attrs.update(artifact_attrs)
            delegated_parts.append(artifact)

    if delegated_parts:
        delegated = pd.concat(delegated_parts, ignore_index=True)
        attrs = dict(delegated_parts[0].attrs)
        attrs["availability"] = [
            record
            for part in delegated_parts
            for record in part.attrs.get("availability", [])
        ]
        attrs["missing_requests"] = [
            record
            for part in delegated_parts
            for record in part.attrs.get("missing_requests", [])
        ]
        sources = list(dict.fromkeys(
            str(part.attrs.get("reference_source", ""))
            for part in delegated_parts
            if part.attrs.get("reference_source")
        ))
        attrs["reference_source"] = "+".join(sources)
    else:
        delegated = pd.DataFrame(columns=[
            "cancer_code", "source_cohort", "expression", "q1", "q3",
        ])
        attrs = {"availability": [], "missing_requests": []}
    if exclude_microarray_proxy:
        summary_proxy_pairs = (
            _oncoref_summary_microarray_proxy_pairs(
                None if summary_codes is None else tuple(summary_codes)
            )
            if summary_codes is None or summary_codes
            else frozenset()
        )
        delegated, attrs = _filter_delegated_microarray_proxy(
            delegated,
            attrs,
            blocked_pairs=summary_proxy_pairs,
        )
    if pool:
        delegated = _pool_reference_compatibility_rows(delegated)
    label = _REFERENCE_VALUE_COLUMNS[mode][3]
    delegated = delegated.copy()
    compatibility_transforms: list[str] = []
    if compatibility_genes != requested_genes:
        compatibility_transforms.append(
            "legacy gene aliases expanded before delegated filtering"
        )
    if source_kind is not None:
        compatibility_transforms.append(
            "source-kind filter resolved through pirlygenes cohort registry"
        )
    if (
        requested_source_cohort is not None
        and delegated_source_cohort != requested_source_cohort
    ):
        compatibility_transforms.append(
            "source cohort resolved to oncoref physical identity"
        )
    if artifact_codes:
        compatibility_transforms.append(
            "artifact-only cohorts delegated through oncoref artifact view"
        )
        if delegated_mode == "tpm":
            compatibility_transforms.append(
                "raw TPM artifact-only cohorts use artifact-recorded sample QC"
            )
    if exclude_microarray_proxy:
        compatibility_transforms.append(
            "microarray proxies excluded using structured oncoref scale provenance"
        )
    if pool:
        compatibility_transforms.append(
            "source rows pooled after pirlygenes gene-ID projection"
        )
    if cancer_types is not None:
        allowed_codes = {str(code) for code in cancer_types}
        delegated_codes = set(delegated["cancer_code"].astype(str))
        availability_codes = {
            str(record.get("cancer_code", ""))
            for record in attrs.get("availability", [])
        }
        if (delegated_codes | availability_codes) - allowed_codes:
            compatibility_transforms.append(
                "cancer-type request constrained to pirlygenes aggregate semantics"
            )
        delegated = delegated.loc[
            delegated["cancer_code"].astype(str).isin(allowed_codes)
        ].copy()
        for attr_name in ("availability", "missing_requests"):
            attrs[attr_name] = [
                record
                for record in attrs.get(attr_name, [])
                if str(record.get("cancer_code", "")) in allowed_codes
            ]
    delegated["normalization"] = label
    # Collapse/pool in linear space before deriving the historical raw-log view.
    if mode.endswith("_log1p"):
        for column in ("expression", "q1", "q3"):
            delegated[column] = np.log1p(
                pd.to_numeric(delegated[column], errors="coerce")
            )
        source_label = "raw TPM" if mode == "tpm_log1p" else "clean TPM"
        compatibility_transforms.append(
            f"{mode} derived with numpy.log1p from delegated {source_label}"
        )
    if pool and include_provenance and "source_project" in delegated.columns:
        delegated.loc[
            delegated["source_cohort"].astype(str).eq("POOLED"),
            "source_project",
        ] = "pooled"

    out = _project_oncoref_reference_schema(
        delegated,
        include_provenance=include_provenance,
        pool=pool,
    )
    out.attrs.update(attrs)
    availability = _compatibility_availability_records(
        attrs.get("availability", []), label=label
    )
    missing = _compatibility_availability_records(
        attrs.get("missing_requests", []), label=label
    )
    out.attrs["availability"] = availability
    out.attrs["missing_requests"] = missing
    out.attrs["delegated_to"] = "oncoref.cancer_reference_expression"
    out.attrs["reference_backend"] = "oncoref"
    out.attrs["compatibility_transforms"] = compatibility_transforms
    return out


def _merge_reference_compatibility_attrs(
    out: pd.DataFrame, parts: Sequence[pd.DataFrame]
) -> None:
    if parts:
        out.attrs.update(parts[0].attrs)
    out.attrs["availability"] = [
        record for part in parts for record in part.attrs.get("availability", [])
    ]
    out.attrs["missing_requests"] = [
        record for part in parts for record in part.attrs.get("missing_requests", [])
    ]
    out.attrs["compatibility_transforms"] = list(dict.fromkeys(
        transform
        for part in parts
        for transform in part.attrs.get("compatibility_transforms", [])
    ))
    out.attrs["delegated_to"] = "oncoref.cancer_reference_expression"
    out.attrs["reference_backend"] = "oncoref"


def _reference_wide_from_delegated_long(
    long: pd.DataFrame,
    *,
    modes: Sequence[str],
    parts: Sequence[pd.DataFrame],
    requested_codes: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    # Resolve explicit requests before row-level source filtering so an empty
    # result retains its stable wide schema (for example CLL_TPM_clean even
    # when source_kind excludes CLL).  For the all-cohorts default, retain the
    # delegated availability/observed-code behavior.
    available_codes = list(dict.fromkeys(requested_codes or []))
    for part in parts:
        for record in part.attrs.get("availability", []):
            code = str(record.get("cancer_code", ""))
            if record.get("available") and code and code not in available_codes:
                available_codes.append(code)
    for code in long.get("cancer_code", pd.Series(dtype="string")).astype(str):
        if code and code not in available_codes:
            available_codes.append(code)

    wide = long[["Ensembl_Gene_ID", "Symbol"]].drop_duplicates().copy()
    keys = ["cancer_code", "normalization", "Ensembl_Gene_ID"]
    if long.duplicated(keys).any():
        raise ValueError(
            "wide reference output requires one source row per gene and cancer "
            "type; select a single source_cohort, use pool=True for comparable "
            "sources, or request format='long' to retain all sources"
        )
    for code in available_codes:
        for mode in modes:
            label = _REFERENCE_VALUE_COLUMNS[mode][3]
            column = f"{code}_{label}"
            values = long.loc[
                long["cancer_code"].astype(str).eq(code)
                & long["normalization"].astype(str).eq(label),
                ["Ensembl_Gene_ID", "expression"],
            ]
            wide = wide.merge(
                values.rename(columns={"expression": column}),
                on="Ensembl_Gene_ID",
                how="left",
            )
            if column not in wide.columns:
                wide[column] = np.nan
    wide = _string_id_columns(wide, "Ensembl_Gene_ID", "Symbol")
    _merge_reference_compatibility_attrs(wide, parts)
    return wide


def cancer_reference_expression(
    cancer_types: Optional[str | Iterable[str]] = None,
    genes: Optional[Iterable[str]] = None,
    normalize: str | Sequence[str] = "tpm_clean",
    *,
    format: str = "long",
    include_provenance: bool = True,
    exclude_microarray_proxy: bool = False,
    source_kind: Optional[str | Iterable[str]] = None,
    source_cohort: Optional[str | Iterable[str]] = None,
    collapse_protein_identical: bool = False,
    collapse_cdna_identical: bool = False,
    pool: bool = False,
) -> pd.DataFrame:
    """Source-agnostic tumor expression references delegated to oncoref.

    This compatibility wrapper preserves pirlygenes' normalization labels,
    long/wide schemas, source-union semantics, provenance projection, filters,
    pooling, and identical-locus options. Summary-backed codes retain the
    historical all-source view; codes available only through oncoref's
    canonical artifacts use that view automatically. Empirical rows and
    provenance come only from :func:`oncoref.cancer_reference_expression`; no
    local expression fallback is attempted. Delegation availability, missing
    requests, and deterministic compatibility transforms are exposed in
    ``DataFrame.attrs``.

    ``source_kind`` selects union members by processing-source kind (for example
    ``"treehouse"``, ``"geo"``, ``"target"``, or ``"cllmap"``). It is not
    the sample origin: Treehouse-reprocessed TCGA rows select under
    ``source_kind="treehouse"``, not a fabricated ``"tcga"`` kind. Use
    ``source_cohort=`` for exact cohort-level selection.

    Cross-cohort unions can mix assays and gene universes. Microarray-proxy TPM
    is not magnitude-comparable across platforms; pass
    ``exclude_microarray_proxy=True`` for a pipeline-homogeneous pool. A gene
    absent from one member remains unavailable for that member, never measured
    zero. Rows therefore retain ``(cancer_code, source_cohort)`` identity unless
    the caller explicitly requests ``pool=True``.

    Parameters
    ----------
    cancer_types
        Optional registry code, alias, or iterable. Computed aggregates expand
        to the union of their subtype rows: for example, ``"SARC"`` retains
        each sarcoma member's own ``cancer_code`` and ``source_cohort``.
    genes
        Optional gene-symbol or Ensembl-ID subset. Legacy aliases and retired
        Ensembl IDs supported by the pirlygenes/oncoref migration map resolve to
        the same canonical rows.
    normalize
        One mode or a sequence of ``"tpm"``, ``"tpm_clean"``,
        ``"tpm_log1p"``, or ``"tpm_clean_log1p"``. ``"clean_tpm"`` is an
        alias for ``"tpm_clean"``.
    format
        ``"long"`` returns one row per gene/cancer/source/normalization;
        ``"wide"`` returns one row per gene with columns such as
        ``CLL_TPM_clean``. If multiple sources supply the same gene/cancer
        value, select a single source or explicitly request ``pool=True``;
        ambiguous wide output raises ``ValueError`` instead of dropping sources.
    include_provenance
        Include source/sample/provenance columns in long-form output.
    exclude_microarray_proxy
        Exclude source rows whose magnitudes are microarray-derived TPM proxies.
    source_kind / source_cohort
        Optional processing-kind or exact-cohort filters; each accepts one value
        or an iterable.
    collapse_protein_identical / collapse_cdna_identical
        Sum identical loci once per ``(cancer_code, source_cohort)`` in linear
        space before any log transform. At most one collapse mode may be true.
        cDNA identity is the conservative read-recovery view; protein identity
        additionally combines protein-identical/cDNA-distinct loci.
    pool
        Collapse each source union to one n-sample-weighted row per
        ``(gene, cancer_code, normalization)``. Only cohorts that measured the
        gene contribute. ``source_cohort`` becomes ``"POOLED"``; ``q1`` and
        ``q3`` are ``NaN`` because quantiles cannot be reconstructed from cohort
        summaries. Pool only pipeline-comparable sources.

    Returns
    -------
    pd.DataFrame
        Defensive copy suitable for downstream mutation. ``attrs`` records the
        delegation target, availability, missing requests, and compatibility
        transforms.
    """
    modes = _resolve_reference_normalize_modes(normalize)
    _validate_reference_format(format)
    # Every mode is one delegated call. Materialize one-shot iterables once so
    # generators select the same request for every normalization stage.
    def materialize(value):
        return value if value is None or isinstance(value, str) else list(value)

    cancer_types = materialize(cancer_types)
    genes = materialize(genes)
    source_kind = materialize(source_kind)
    source_cohort = materialize(source_cohort)
    requested_codes = _resolve_cancer_types(
        cancer_types,
        expand_aggregates=True,
    )
    _prefetch_delegated_reference_modes(
        cancer_types=requested_codes,
        genes=genes,
        modes=modes,
        exclude_microarray_proxy=exclude_microarray_proxy,
        source_kind=source_kind,
        source_cohort=source_cohort,
        collapse_protein_identical=collapse_protein_identical,
        collapse_cdna_identical=collapse_cdna_identical,
    )
    ref_mode_fn = _accessor_attr(
        "_oncoref_reference_mode", _oncoref_reference_mode
    )
    parts = [
        ref_mode_fn(
            cancer_types=requested_codes,
            genes=genes,
            mode=mode,
            include_provenance=include_provenance,
            exclude_microarray_proxy=exclude_microarray_proxy,
            source_kind=source_kind,
            source_cohort=source_cohort,
            collapse_protein_identical=collapse_protein_identical,
            collapse_cdna_identical=collapse_cdna_identical,
            pool=pool,
        )
        for mode in modes
    ]
    if parts:
        long = pd.concat(parts, ignore_index=True)
    else:
        long = pd.DataFrame(columns=_reference_compatibility_columns(
            include_provenance=include_provenance,
            pool=pool,
        ))
    long = _string_id_columns(
        long,
        "Ensembl_Gene_ID",
        "Symbol",
        "Proteoform_ID",
        "Member_Ensembl_Gene_IDs",
        "cancer_code",
        "source_cohort",
        "normalization",
    )
    _merge_reference_compatibility_attrs(long, parts)
    if format == "long":
        return long
    # Retain stable columns for directly available cohorts eliminated by a
    # row-level filter, while omitting oncoref-only grouping nodes that
    # pirlygenes historically treated as exact, unavailable codes.
    reference_codes = _accessor_attr(
        "_oncoref_reference_code_set", _oncoref_reference_code_set
    )()
    wide_requested_codes = (
        None
        if requested_codes is None
        else [
            code for code in requested_codes
            if code in reference_codes
        ]
    )
    return _reference_wide_from_delegated_long(
        long,
        modes=modes,
        parts=parts,
        requested_codes=wide_requested_codes,
    )
