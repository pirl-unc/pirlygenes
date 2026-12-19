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

"""Source-agnostic tumor reference registry, code resolution, availability
manifests, and matched-normal marker panels."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from functools import lru_cache
from typing import Callable, Iterable, Optional, Sequence, TypeVar, cast

import numpy as np
import pandas as pd

from ..gene_names import get_alias_as_list, get_reverse_alias_as_list
from ..load_dataset import get_data
from ._transforms import _accessor_attr, filter_to_genes


# ---------- accessors: source-agnostic tumor references ----------


_REFERENCE_NORMALIZE_ALIASES = {
    "tpm": "tpm",
    "TPM": "tpm",
    "tpm_clean": "tpm_clean",
    "clean_tpm": "tpm_clean",
    "tpm_log1p": "tpm_log1p",
    "tpm_clean_log1p": "tpm_clean_log1p",
    "clean_tpm_log1p": "tpm_clean_log1p",
}
# oncoref currently normalizes explicitly empty filters to an empty set and
# then treats that set as though no filter was supplied.  Forward a guaranteed
# nonmatching cohort instead so pirlygenes retains its historical distinction
# between ``None`` (all sources) and ``[]`` (no sources).
_EMPTY_REFERENCE_SOURCE_COHORT = "__pirlygenes_explicit_empty_source_cohort__"
_REFERENCE_VALUE_COLUMNS = {
    "tpm": ("TPM_median", "TPM_q1", "TPM_q3", "TPM"),
    "tpm_clean": (
        "TPM_clean_median",
        "TPM_clean_q1",
        "TPM_clean_q3",
        "TPM_clean",
    ),
    "tpm_log1p": ("TPM_median", "TPM_q1", "TPM_q3", "TPM_log1p"),
    "tpm_clean_log1p": (
        "TPM_clean_median",
        "TPM_clean_q1",
        "TPM_clean_q3",
        "TPM_clean_log1p",
    ),
}


def _resolve_reference_normalize_modes(
    normalize: str | Sequence[str],
) -> list[str]:
    if isinstance(normalize, str):
        requested = [normalize]
    else:
        requested = list(normalize)
    out: list[str] = []
    for token in requested:
        if not isinstance(token, str):
            raise ValueError(
                "normalize must be a string or a sequence of strings; "
                f"got element {token!r}"
            )
        canonical = _REFERENCE_NORMALIZE_ALIASES.get(token)
        if canonical is None:
            canonical = _REFERENCE_NORMALIZE_ALIASES.get(token.lower())
        if canonical is None:
            raise ValueError(
                "normalize must contain one of "
                f"{tuple(_REFERENCE_NORMALIZE_ALIASES)!r}; got {token!r}"
            )
        if canonical not in out:
            out.append(canonical)
    return out


def _validate_reference_format(format: str) -> None:
    if format not in {"long", "wide"}:
        raise ValueError("format must be 'long' or 'wide'")


def _resolve_cancer_types(
    cancer_types: Optional[str | Iterable[str]],
    *,
    expand_aggregates: bool = False,
) -> list[str] | None:
    if cancer_types is None:
        return None
    from ..gene_sets_cancer import resolve_cancer_type

    if isinstance(cancer_types, str):
        requested = [cancer_types]
    else:
        requested = list(cancer_types)
    if not expand_aggregates:
        return [resolve_cancer_type(code) for code in requested]

    # Union view: a computed-aggregate code (the pan-sarcoma ``SARC`` grand
    # union, or the ``SARC_RMS`` / ``SARC_LPS`` histology rollups) expands to
    # the union of its member subtype codes. ``SARC_RMS`` / ``SARC_LPS`` are
    # aggregate-only (not registry codes), so the raw token is checked before
    # resolving; ``SARC`` resolves to itself and is also an aggregate. No
    # fabricated pooled stats — literature-curated members with no built shard
    # simply contribute no rows.
    from ..gene_sets_cancer import cohort_aggregates

    aggregates = cohort_aggregates()
    out: list[str] = []
    for code in requested:
        members = aggregates.get(str(code))
        if members is None:
            resolved = resolve_cancer_type(code)
            members = aggregates.get(resolved)
            if members is None:
                out.append(resolved)
                continue
        out.extend(members)
    return list(dict.fromkeys(out))


def _load_cancer_reference_expression() -> pd.DataFrame:
    # Read-only shared oncoref-owned view. All callers (_has_cancer_reference,
    # cancer_reference_summary, cancer_reference_expression) filter to a
    # cancer_code / gene slice and .copy() that subset before returning or
    # mutating, so the full-frame defensive copy is pure waste — and for this
    # multi-million-row table it dominated test-suite wall time (#278/#557).
    return _accessor_attr("get_data", get_data)(
        "cancer-reference-expression", copy=False
    )


# Identity-keyed memo of read-only views derived purely from the (shared,
# process-wide) reference frame. The frame is a singleton — get_data(copy=False)
# returns the same object every call — so any expression-value view computed
# from it is stable until the data reloads. The gene-independent availability
# manifest deliberately does not use this cache (#565).
_T = TypeVar("_T")
_SHARED_REFERENCE_DERIVATION_CACHE: dict[str, tuple[pd.DataFrame, object]] = {}


def _string_id_columns(df: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """Cast stable identifier columns to pandas string dtype in place."""
    for col in cols:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


def _shared_reference_derivation(
    key: str,
    builder: Callable[[pd.DataFrame], _T],
) -> _T:
    """Borrow a process-owned derivation of the shared reference frame.

    The cache is invalidated when the owning reference-frame object changes.
    Returned values can themselves be mutable and are shared across calls, so
    this is strictly an internal performance primitive: a public API must copy
    a cached value before exposing it to callers.
    """
    df = _accessor_attr(
        "_load_cancer_reference_expression", _load_cancer_reference_expression
    )()
    cached = _SHARED_REFERENCE_DERIVATION_CACHE.get(key)
    if cached is not None and cached[0] is df:
        return cast(_T, cached[1])
    value = builder(df)
    _SHARED_REFERENCE_DERIVATION_CACHE[key] = (df, value)
    return value


@lru_cache(maxsize=1)
def _oncoref_summary_reference_code_set() -> frozenset:
    """Reference codes served by oncoref's all-source summary view."""
    import oncoref

    availability = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean",
        sample_qc="all",
        reference_source="summary_rows_all",
        all_sources=True,
    )
    return frozenset(
        availability.loc[availability["available"], "cancer_code"].astype(str)
    )


@lru_cache(maxsize=1)
def _oncoref_summary_source_cohort_set() -> frozenset:
    """Physical source cohorts served by oncoref's all-source summary view."""
    import oncoref

    availability = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean",
        sample_qc="all",
        reference_source="summary_rows_all",
        all_sources=True,
    )
    return frozenset(
        availability.loc[
            availability["available"] & availability["source_cohort"].notna(),
            "source_cohort",
        ].astype(str)
    )


_HISTORICAL_REFERENCE_SOURCE_COHORTS = {
    # Published by the pre-1.8.174 owner registry as a derivation label. The
    # physical source is now canonical, but oncoref canonical_cohort_id() does
    # not yet retain this historical input alias (oncoref#479 follow-up).
    "SCLC_UCOLOGNE_2015_TF_DOMINANCE": "SCLC_UCOLOGNE_2015",
}


def _is_nonphysical_reference_source_cohort(source_cohort: object) -> bool:
    """Whether a registry cohort value describes evidence, not a matrix.

    Owner registry rows use stable placeholders for literature-only and
    computed references. They are valid exact public filter values, but must
    never be routed through a cancer code to an unrelated selected matrix.
    """
    cohort = str(source_cohort).strip().upper()
    return cohort == "LITERATURE_CURATED" or cohort.startswith("COMPUTED_")


@lru_cache(maxsize=None)
def _owner_physical_source_cohorts(source_cohort: str) -> tuple[str, ...]:
    """Resolve an owner registry source to its selected physical matrices.

    Current registry and matrix provenance use the same cohort ID. Preserve
    historical pirlygenes inputs first, then derive any other mismatched owner
    label through oncoref's public registry and selected-matrix metadata.
    """
    import oncoref
    from oncoref import canonical_cohort_id, source_matrices

    canonical = canonical_cohort_id(
        _HISTORICAL_REFERENCE_SOURCE_COHORTS.get(source_cohort, source_cohort)
    )
    if not str(canonical):
        return (str(canonical),)
    if _is_nonphysical_reference_source_cohort(canonical):
        return (str(canonical),)
    available = _oncoref_summary_source_cohort_set()
    if canonical in available:
        return (canonical,)

    registry = oncoref.cancer_type_registry()
    codes = registry.loc[
        registry["source_cohort"].fillna("").astype(str).eq(canonical),
        "code",
    ].astype(str)
    physical: list[str] = []
    for code in codes:
        try:
            info = source_matrices.cohort_info(code)
        except (KeyError, ValueError, source_matrices.SourceMatrixError):
            continue
        selected = canonical_cohort_id((info or {}).get("source_cohort", ""))
        if selected in available and selected not in physical:
            physical.append(selected)
    return tuple(physical) or (canonical,)


@lru_cache(maxsize=1)
def _oncoref_artifact_reference_code_set() -> frozenset:
    """Reference codes served by oncoref's canonical percentile artifacts."""
    import oncoref

    availability = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean",
        sample_qc="artifact",
        reference_source="artifact",
    )
    return frozenset(
        availability.loc[availability["available"], "cancer_code"].astype(str)
    )


@lru_cache(maxsize=1)
def _oncoref_reference_code_set() -> frozenset:
    """All codes loadable through the delegated compatibility accessor."""
    return frozenset(
        _oncoref_summary_reference_code_set()
        | _oncoref_artifact_reference_code_set()
    )


def _reference_indices_by_code() -> dict:
    """Cached ``{cancer_code: positional-row-index array}`` over the reference
    frame, so per-code slicing avoids a full-frame ``astype(str).isin`` scan."""
    return _shared_reference_derivation(
        "indices_by_code",
        lambda df: {
            str(code): idx
            for code, idx in df.groupby(
                df["cancer_code"].astype(str), sort=False
            ).indices.items()
        },
    )


def _reference_slice_by_codes(
    df: pd.DataFrame,
    codes: Sequence[str],
) -> pd.DataFrame:
    """Slice the shared summary through its cached positional cohort index.

    Tests and offline callers may pass an independent fixture frame; retain the
    ordinary boolean filter for those objects. Runtime callers pass the shared
    oncoref-owned singleton, where rebuilding a multi-million-row string mask on
    every noncanonical cohort-matrix request is avoidable.
    """
    if df is not _accessor_attr(
        "_load_cancer_reference_expression", _load_cancer_reference_expression
    )():
        return df[df["cancer_code"].astype(str).isin(codes)]

    index = _accessor_attr("_reference_indices_by_code", _reference_indices_by_code)()
    positions = [index[str(code)] for code in codes if str(code) in index]
    if not positions:
        return df.iloc[0:0]
    # The previous boolean mask preserved artifact row order. Keep that contract
    # even when aggregate expansion supplies codes in a different order.
    return df.iloc[np.sort(np.concatenate(positions))]


def _has_cancer_reference(code: str) -> bool:
    return code in _accessor_attr(
        "_oncoref_reference_code_set", _oncoref_reference_code_set
    )()


def _load_cancer_expression_source_candidates() -> pd.DataFrame:
    df = _accessor_attr("get_data", get_data)("cancer-expression-source-candidates")
    string_cols = [c for c in df.columns if c != "estimated_samples"]
    df[string_cols] = df[string_cols].fillna("")
    return _string_id_columns(df, "cancer_code")


def _pan_expression_codes() -> set[str]:
    df = _accessor_attr("get_data", get_data)(
        "pan-cancer-expression", copy=False
    )  # read-only: columns only (#278)
    return {
        str(col).removeprefix("FPKM_")
        for col in df.columns
        if str(col).startswith("FPKM_")
    }


def _registry_parent_codes(value) -> list[str]:
    if value is None:
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    return [
        part.strip()
        for part in text.replace(";", ",").split(",")
        if part.strip()
    ]


def _reference_cohort_summaries(
    refs: pd.DataFrame,
    pan_codes: set[str],
) -> dict[str, dict[str, object]]:
    summaries: dict[str, dict[str, object]] = {}
    for first in refs.drop_duplicates(subset=["cancer_code"]).to_dict("records"):
        code = str(first.get("cancer_code", ""))
        summaries[code] = {
            "source_project": first.get("source_project", ""),
            "source_cohort": first.get("source_cohort", ""),
            "n_samples": first.get("n_samples", np.nan),
            "processing_pipeline": first.get("processing_pipeline", ""),
        }
    for code in pan_codes - set(summaries):
        summaries[code] = {
            "source_project": "TCGA/HPA",
            "source_cohort": "TCGA_XENA_TOIL",
            "n_samples": np.nan,
            "processing_pipeline": "pan_cancer_expression_tpm_clean",
        }
    return summaries


def _resolve_expression_reference_code_from_lookups(
    code: str,
    *,
    registry: pd.DataFrame,
    reference_codes: AbstractSet[str],
    pan_codes: AbstractSet[str],
) -> str | None:
    """Return the packaged direct or parent expression reference for a code."""

    def visit(current: str, path: set[str]) -> str | None:
        if current in path:
            return None
        if current in reference_codes or current in pan_codes:
            return current
        if current not in registry.index:
            return None
        path.add(current)
        for parent in _registry_parent_codes(registry.loc[current, "parent_code"]):
            resolved = visit(parent, path)
            if resolved is not None:
                return resolved
        return None

    return visit(code, set())


def _resolve_expression_reference_code(code: str) -> str | None:
    """Return the packaged direct or parent expression reference for a code."""
    from ..gene_sets_cancer import cancer_type_registry

    registry = cancer_type_registry().set_index("code")
    reference_codes = _accessor_attr(
        "_oncoref_reference_code_set", _oncoref_reference_code_set
    )()
    pan_codes = _accessor_attr("_pan_expression_codes", _pan_expression_codes)()
    return _resolve_expression_reference_code_from_lookups(
        code,
        registry=registry,
        reference_codes=reference_codes,
        pan_codes=pan_codes,
    )


def _reference_expr_value(
    df: pd.DataFrame,
    mode: str,
) -> tuple[pd.Series, pd.Series, pd.Series, str]:
    median_col, q1_col, q3_col, label = _REFERENCE_VALUE_COLUMNS[mode]
    expr = pd.to_numeric(df[median_col], errors="coerce")
    q1 = pd.to_numeric(df[q1_col], errors="coerce")
    q3 = pd.to_numeric(df[q3_col], errors="coerce")
    if mode.endswith("_log1p"):
        expr = pd.Series(np.log1p(expr), index=expr.index, name=expr.name)
        q1 = pd.Series(np.log1p(q1), index=q1.index, name=q1.name)
        q3 = pd.Series(np.log1p(q3), index=q3.index, name=q3.name)
    return expr, q1, q3, label


def _reference_long_from_summary_frame(
    df: pd.DataFrame,
    *,
    cancer_types: Optional[str | Iterable[str]] = None,
    genes: Optional[Iterable[str]] = None,
    modes: Sequence[str] = ("tpm", "tpm_clean"),
) -> pd.DataFrame:
    """Project an oncoref-owned summary frame into pirlygenes long form.

    Canonical cohort matrices consume the already delegated raw summary frame
    supplied by :func:`_load_cancer_reference_expression`.  Keeping this small
    deterministic projection separate from the public oncoref call avoids a
    second multi-million-row load and lets tests inject a summary fixture while
    retaining a single empirical owner.
    """
    source = df
    codes = _resolve_cancer_types(cancer_types, expand_aggregates=True)
    if codes is not None:
        source = _reference_slice_by_codes(source, codes)
    # A wide column represents one physical source. Select it before gene
    # filtering, or a gene absent there can leak in from another study (#711).
    pairs = source[["cancer_code", "source_cohort"]].drop_duplicates()
    multiple = pairs["cancer_code"].duplicated(keep=False)
    if multiple.any():
        import oncoref

        codes_with_alternatives = pairs.loc[multiple, "cancer_code"].unique().tolist()
        owner = oncoref.cancer_reference_expression_availability(
            codes_with_alternatives, normalize="tpm_clean", sample_qc="all",
            reference_source="summary_rows", all_sources=False,
        )
        available = owner.loc[owner["available"]]
        if not available["cancer_code"].is_unique:
            raise ValueError("Multiple OncoRef selected sources for one matrix column")
        selected = available.set_index("cancer_code")["source_cohort"].to_dict()
        keep_pairs = pairs.loc[~multiple | pairs["source_cohort"].eq(
            pairs["cancer_code"].map(selected)
        )]
        if len(keep_pairs) != pairs["cancer_code"].nunique():
            raise ValueError("Missing OncoRef selected source for a multi-source matrix column")
        by_code = keep_pairs.set_index("cancer_code")["source_cohort"].to_dict()
        source = source.loc[source["source_cohort"].eq(source["cancer_code"].map(by_code))]
    if genes is not None:
        requested = [genes] if isinstance(genes, str) else list(genes)
        source = filter_to_genes(
            source,
            _reference_compatibility_genes(requested) or [],
        )

    id_columns = ["Ensembl_Gene_ID", "Symbol", "cancer_code", "source_cohort"]
    provenance_columns = [
        "source_project",
        "source_version",
        "n_samples",
        "n_detected",
        "processing_pipeline",
        "notes",
        "tumor_origin",
        "metastasis_site",
    ]
    keep = [
        column
        for column in id_columns + provenance_columns
        if column in source.columns
    ]
    parts: list[pd.DataFrame] = []
    for mode in modes:
        expression, q1, q3, label = _reference_expr_value(source, mode)
        part = source[keep].copy()
        part["normalization"] = label
        part["expression"] = expression
        part["q1"] = q1
        part["q3"] = q3
        parts.append(part)
    if not parts:
        return pd.DataFrame(
            columns=keep + ["normalization", "expression", "q1", "q3"]
        )
    return pd.concat(parts, ignore_index=True)


def owner_percentile_artifacts_are_local() -> bool:
    """Return whether OncoRef's percentile shards are already present locally.

    Checking local shard presence before querying OncoRef's artifact
    availability avoids triggering an unrelated bulk OncoRef archive download
    when only the compact availability/provenance manifest is needed.
    """
    import oncoref

    local_cohorts = getattr(
        oncoref, "locally_available_percentile_cohorts", None
    )
    if callable(local_cohorts):
        return bool(local_cohorts(include_recomputable=False))
    owner_bundle = getattr(oncoref, "data_bundle", None)
    item_is_local = getattr(owner_bundle, "item_is_local", None)
    if callable(item_is_local):
        return bool(item_is_local("cancer-reference-expression-percentiles"))
    return False


def available_cancer_expression_references() -> pd.DataFrame:
    """Packaged non-TCGA tumor reference cohorts available by cancer code.

    Returns one row per ``(cancer_code, source_cohort)`` with sample-count,
    processing provenance, and primary-vs-metastasis annotation. Within
    each cancer_code, rows are ordered with ``tumor_origin == 'primary'``
    first so consumers that take ``.iloc[0]`` get the canonical reference
    cohort. Downstream consumers can use this to decide which non-TCGA
    references are available without inspecting data files.

    This is a gene-independent manifest read. It combines oncoref's compact
    all-source summary availability with cohorts served only by locally
    installed canonical percentile artifacts, then adapts that union through
    pirlygenes' compatibility registry. It never loads the multi-million-row
    expression summary, never reads expression values, and never triggers a
    bulk OncoRef archive download when percentile shards are absent locally.
    A fresh ``.copy()`` keeps the historical mutation-safe contract.
    """
    return _load_available_reference_manifest(
        owner_percentile_artifacts_are_local()
    ).copy()


@lru_cache(maxsize=2)
def _load_available_reference_manifest(
    include_artifact_only: bool = True,
) -> pd.DataFrame:
    import oncoref

    from ..gene_sets_cancer import cohort_registry_df
    from .reference_manifest import build_reference_manifest
    from .source_cohort_origin import classify_source_cohort

    summary = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean",
        sample_qc="all",
        reference_source="summary_rows_all",
        all_sources=True,
    )
    if include_artifact_only:
        artifacts = oncoref.cancer_reference_expression_availability(
            normalize="tpm_clean",
            sample_qc="artifact",
            reference_source="artifact",
        )
        summary_codes = set(
            summary.loc[summary["available"], "cancer_code"].astype(str)
        )
        artifact_only = artifacts.loc[
            artifacts["available"]
            & ~artifacts["cancer_code"].astype(str).isin(summary_codes)
        ]
        availability = pd.concat([summary, artifact_only], ignore_index=True)
    else:
        availability = summary
    manifest = build_reference_manifest(
        availability,
        availability,
        cohort_registry_df(),
        classify_source_cohort,
    )
    return _build_available_references(manifest)


def _build_available_references(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "cancer_code",
        "source_cohort",
        "source_project",
        "source_version",
        "n_samples",
        "processing_pipeline",
        "tumor_origin",
        "metastasis_site",
    ]
    present = [c for c in keep if c in df.columns]
    out = df[present].drop_duplicates()
    # Sort so primary > mixed > metastasis > everything else within each
    # cancer_code; ties broken by source_cohort. Map through object so a
    # categorical origin column never needs a synthetic category or magic-value
    # fill just to express the ordering.
    origin_priority = {"primary": 0, "mixed": 1, "metastasis": 2}
    if "tumor_origin" in out.columns:
        unknown_origin_rank = len(origin_priority)
        out = out.assign(
            _origin_rank=(
                out["tumor_origin"]
                .astype(object)
                .map(lambda value: origin_priority.get(value, unknown_origin_rank))
            ),
        )
        out = out.sort_values(
            ["cancer_code", "_origin_rank", "source_cohort"],
        ).drop(columns="_origin_rank")
    else:
        out = out.sort_values(["cancer_code", "source_cohort"])
    return _string_id_columns(out.reset_index(drop=True), "cancer_code")


def source_prefixed_references() -> pd.DataFrame:
    """Source-prefixed cohort atoms (#292): the per-``(cancer_code,
    source_cohort)`` manifest annotated with ``kind`` (pipeline family, from the
    cohort registry) and an addressable ``cohort_atom = "<kind>:<cancer_code>"``
    (e.g. ``treehouse:NET_PANCREAS``, ``geo:SARC_DDLPS``, ``beataml:LAML_ELNfav``).

    A cancer category is the **union of its source-prefixed atoms across kinds**;
    :func:`available_cancer_expression_references` gives the per-(code, cohort)
    rows and this adds the addressable atom + kind so a consumer can keep the
    sources separate and slot a new pipeline (e.g. GDC) in as a parallel ``kind``.

    **Cross-source combining rule** — absolute TPMs are NOT comparable across
    pipelines (per-gene offsets ~0.3–4.4×, r≈0.99 only on rank): pool absolute
    clean-TPM **within** one kind/cohort; combine **across** kinds in rank /
    z-space (or a per-gene calibration), never average raw TPM across kinds.
    """
    from ..gene_sets_cancer import cohort_registry_df

    refs = _accessor_attr(
        "available_cancer_expression_references",
        available_cancer_expression_references,
    )()
    reg = cohort_registry_df()
    kind = dict(zip(reg["cohort_id"].astype(str), reg["kind"].astype(str)))
    out = refs.copy()
    out["kind"] = out["source_cohort"].astype(str).map(kind).fillna("other")
    out["cohort_atom"] = out["kind"] + ":" + out["cancer_code"].astype(str)
    return out


def cancer_code_sources(cancer_code: Optional[str] = None) -> dict:
    """Cross-source rollup (#292): ``{cancer_code: {kind: [cohort_id, ...]}}`` —
    which source kinds/cohorts back each cancer code. Pass a code (alias/synonym
    accepted) for just that one; ``None`` returns the whole map. This is the
    "category rolls up across sources" view: the keys of the inner dict are the
    parallel sources a code draws from."""
    spr = source_prefixed_references()
    if cancer_code is not None:
        from ..gene_sets_cancer import resolve_cancer_type
        code = resolve_cancer_type(cancer_code)
        spr = spr[spr["cancer_code"].astype(str) == str(code)]
    out: dict = {}
    for r in spr.to_dict("records"):
        out.setdefault(str(r["cancer_code"]), {}).setdefault(
            str(r["kind"]), []
        ).append(str(r["source_cohort"]))
    return out


def cancer_expression_source_candidates(
    cancer_types: Optional[str | Iterable[str]] = None,
) -> pd.DataFrame:
    """Candidate sources for missing or parent-backed expression references.

    The table is a planning/provenance surface, not an expression matrix. It
    records accession URLs, assay type, intended processing, gene-ID strategy,
    and current import status for registry codes whose direct observed cohort
    reference is still missing or should be refined.
    """
    df = _load_cancer_expression_source_candidates()
    codes = _resolve_cancer_types(cancer_types)
    if codes is not None:
        df = df[df["cancer_code"].astype(str).isin(codes)]
    return df.reset_index(drop=True)


def cancer_expression_reference_status(
    cancer_types: Optional[str | Iterable[str]] = None,
) -> pd.DataFrame:
    """Uniform expression-reference status for registry cancer codes.

    Returns one row per registry code with the packaged reference code used by
    :func:`cancer_expression`, direct/parent/TCGA status, and the best current
    acquisition candidate when a direct reference is not yet packaged.
    """
    from ..gene_sets_cancer import cancer_type_registry

    registry = cancer_type_registry()
    codes = _resolve_cancer_types(cancer_types)
    if codes is not None:
        registry = registry[registry["code"].astype(str).isin(codes)]

    candidates = _load_cancer_expression_source_candidates()
    candidate_first = (
        candidates.drop_duplicates(subset=["cancer_code"])
        .set_index("cancer_code")
        .to_dict(orient="index")
    )
    refs = _accessor_attr(
        "available_cancer_expression_references",
        available_cancer_expression_references,
    )()
    # Derive the code set from the already-loaded `refs` rather than
    # _reference_code_set() — the available-references view dedups by cohort but
    # retains every cancer_code, so this avoids a second reference-frame load.
    reference_codes = frozenset(refs["cancer_code"].astype(str))
    pan_codes = _accessor_attr("_pan_expression_codes", _pan_expression_codes)()
    reference_summaries = _reference_cohort_summaries(refs, pan_codes)
    registry_by_code = registry.set_index("code")

    def _text(value) -> str:
        if value is None or pd.isna(value):
            return ""
        return str(value)

    rows = []
    for reg in registry.to_dict("records"):
        code = str(reg["code"])
        reference_code = _resolve_expression_reference_code_from_lookups(
            code,
            registry=registry_by_code,
            reference_codes=reference_codes,
            pan_codes=pan_codes,
        )
        if code in reference_codes:
            status = "direct_reference"
        elif code in pan_codes:
            status = "tcga_pan_cancer"
        elif reference_code is not None:
            status = "parent_reference"
        else:
            status = "candidate_or_missing"

        ref_info = reference_summaries.get(reference_code, {}) if reference_code else {}
        candidate = candidate_first.get(code, {})
        rows.append({
            "cancer_code": code,
            "name": _text(reg.get("name", "")),
            "family": _text(reg.get("family", "")),
            "parent_code": _text(reg.get("parent_code", "")),
            "reference_status": status,
            "reference_code": reference_code or "",
            "reference_source_project": _text(ref_info.get("source_project", "")),
            "reference_source_cohort": _text(ref_info.get("source_cohort", "")),
            "reference_n_samples": ref_info.get("n_samples", np.nan),
            "candidate_status": _text(candidate.get("source_status", "")),
            "candidate_source_project": _text(candidate.get("source_project", "")),
            "candidate_source_cohort": _text(candidate.get("source_cohort", "")),
            "candidate_accession": _text(candidate.get("accession", "")),
            "candidate_url": _text(candidate.get("source_url", "")),
            "candidate_processing_plan": _text(candidate.get("processing_plan", "")),
        })
    return _string_id_columns(pd.DataFrame(rows).reset_index(drop=True), "cancer_code")


def _filter_cancer_code(df: pd.DataFrame, cancer_code: str | None) -> pd.DataFrame:
    if cancer_code is None:
        return df.reset_index(drop=True)
    from ..gene_sets_cancer import resolve_cancer_type

    code = resolve_cancer_type(cancer_code)
    return df[df["cancer_code"].astype(str).eq(code)].reset_index(drop=True)


def tumor_up_vs_matched_normal(cancer_code: str | None = None) -> pd.DataFrame:
    """Cancer-specific solid-tumor markers up vs matched normal tissue.

    The bundled table is a compact marker panel, not a full expression
    matrix. It includes one row per selected tumor-up gene with Ensembl ID,
    tumor TPM, matched-normal HPA nTPM, and broad normal-tissue guardrail
    columns used by downstream analysis packages.
    """
    return _filter_cancer_code(
        _accessor_attr("get_data", get_data)("tumor-up-vs-matched-normal"),
        cancer_code,
    )


def heme_tumor_up_vs_matched_normal(cancer_code: str | None = None) -> pd.DataFrame:
    """Heme analogue of :func:`tumor_up_vs_matched_normal`."""
    return _filter_cancer_code(
        _accessor_attr("get_data", get_data)("heme-tumor-up-vs-matched-normal"),
        cancer_code,
    )


def _reference_compatibility_genes(
    genes: Optional[Iterable[str]],
) -> Optional[list[str]]:
    """Normalize and expand symbols before oncoref applies its filter."""
    if genes is None:
        return None
    requested = [genes] if isinstance(genes, str) else list(genes)
    expanded: list[str] = []
    for gene in requested:
        # filter_to_genes(), used by the pre-delegation implementation, made
        # symbol filters whitespace- and case-insensitive. Resolve display
        # aliases from the original spelling, then normalize every candidate
        # because oncoref's symbol match is exact.
        token = str(gene).strip()
        for candidate in (
            token,
            *get_alias_as_list(token),
            *get_reverse_alias_as_list(token),
        ):
            normalized = str(candidate).strip().upper()
            if normalized and normalized not in expanded:
                expanded.append(normalized)
    return expanded
