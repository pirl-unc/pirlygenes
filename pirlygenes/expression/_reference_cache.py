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

"""Bounded in-process LRU cache and delegated owner fetch helpers for
reference expression slices."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from typing import Optional, Sequence

import pandas as pd

from ._reference_catalog import (
    _reference_compatibility_genes,
)
from ._reference_compat import (
    _ONCOREF_DELEGATED_MODE_LABELS,
    _partition_reference_codes_by_owner_view,
    _reference_compatibility_source_cohorts,
    filter_cached_reference_genes,
    is_default_oncoref_reference_delegate,
)
from ._transforms import _accessor_attr


class DelegatedReferenceExpressionCache:
    """Bounded in-process LRU cache for delegated ``oncoref`` reference queries.

    Caches unmodified ``oncoref.cancer_reference_expression`` slices by
    ``(view_kind, cancer_code, delegated_mode, sample_qc, genes_key, collapse_kind)``
    with strict size caps so memory stays bounded while eliminating repeated
    decompression and parsing of large multi-cohort summary shards across
    union, filter, pooling, log1p, and gene-subset queries.

    Stored DataFrames and ``attrs`` dictionaries are treated as read-only; every
    lookup returns fresh caller-owned copies.
    """

    def __init__(
        self,
        *,
        max_gene_entries: int = 512,
        max_full_entries: int = 8,
        max_filtered_entries: int = 128,
    ) -> None:
        self.max_gene_entries = max_gene_entries
        self.max_full_entries = max_full_entries
        self.max_filtered_entries = max_filtered_entries
        self._gene_entries: OrderedDict[tuple, tuple] = OrderedDict()
        self._full_entries: OrderedDict[tuple, tuple] = OrderedDict()
        self._filtered_entries: OrderedDict[tuple, tuple] = OrderedDict()

    def clear(self) -> None:
        """Drop all cached delegated reference entries."""
        self._gene_entries.clear()
        self._full_entries.clear()
        self._filtered_entries.clear()

    @staticmethod
    def _lru_get(store: OrderedDict, key: tuple):
        value = store.get(key)
        if value is not None:
            store.move_to_end(key)
        return value

    @staticmethod
    def _lru_put(store: OrderedDict, key: tuple, value: tuple, maxsize: int) -> None:
        store[key] = value
        store.move_to_end(key)
        while len(store) > maxsize:
            store.popitem(last=False)

    @staticmethod
    def _collapse_kind(
        collapse_cdna_identical: bool,
        collapse_protein_identical: bool,
    ) -> Optional[str]:
        if collapse_cdna_identical:
            return "cdna"
        if collapse_protein_identical:
            return "protein"
        return None

    @staticmethod
    def _genes_key(genes: Optional[Sequence[str]]) -> Optional[tuple[str, ...]]:
        if genes is None:
            return None
        return tuple(genes)

    @staticmethod
    def _source_cohort_key(
        source_cohort: Optional[str | Sequence[str]],
    ) -> Optional[tuple[str, ...]]:
        if source_cohort is None:
            return None
        if isinstance(source_cohort, str):
            return (source_cohort,)
        return tuple(str(v) for v in source_cohort)

    def get_code_entry(
        self,
        *,
        view_kind: str,
        code: str,
        delegated_mode: str,
        sample_qc: str,
        genes: Optional[Sequence[str]],
        collapse_kind: Optional[str],
    ) -> Optional[tuple[pd.DataFrame, list[dict], list[dict], dict]]:
        """Look up one unfiltered per-code entry, deriving gene subsets when cached."""
        genes_key = self._genes_key(genes)
        if genes_key is None:
            full_key = (view_kind, code, delegated_mode, sample_qc, collapse_kind)
            return self._lru_get(self._full_entries, full_key)

        exact_key = (
            view_kind,
            code,
            delegated_mode,
            sample_qc,
            genes_key,
            collapse_kind,
        )
        hit = self._lru_get(self._gene_entries, exact_key)
        if hit is not None:
            return hit

        if collapse_kind is not None:
            return None

        # Derive gene subset from a cached full-gene entry for the same code.
        full_key = (view_kind, code, delegated_mode, sample_qc, None)
        full_hit = self._lru_get(self._full_entries, full_key)
        if full_hit is not None:
            frame, avail, missing, base_attrs = full_hit
            return (
                filter_cached_reference_genes(frame, genes_key),
                avail,
                missing,
                base_attrs,
            )

        # Derive gene subset from a cached gene-superset entry for the same code.
        wanted_set = set(genes_key)
        for key, entry in reversed(self._gene_entries.items()):
            if (
                key[0] == view_kind
                and key[1] == code
                and key[2] == delegated_mode
                and key[3] == sample_qc
                and key[5] is None
                and wanted_set <= set(key[4])
            ):
                frame, avail, missing, base_attrs = entry
                return (
                    filter_cached_reference_genes(frame, genes_key),
                    avail,
                    missing,
                    base_attrs,
                )
        return None

    def store_unfiltered_response(
        self,
        *,
        view_kind: str,
        requested_codes: Sequence[str],
        delegated_modes: Sequence[str],
        sample_qc: str,
        genes: Optional[Sequence[str]],
        collapse_kind: Optional[str],
        response: pd.DataFrame,
    ) -> None:
        """Split a multi-code/multi-mode unfiltered response into per-code entries."""
        genes_key = self._genes_key(genes)
        base_attrs = {
            k: deepcopy(v)
            for k, v in response.attrs.items()
            if k not in {"availability", "missing_requests"}
        }
        empty_template = response.iloc[0:0].copy()

        avail_by_key: dict[tuple[str, str], list[dict]] = {}
        for record in response.attrs.get("availability", []):
            norm_mode = _ONCOREF_DELEGATED_MODE_LABELS.get(
                str(record.get("normalization", "")),
                delegated_modes[0] if len(delegated_modes) == 1 else "",
            )
            code = str(record.get("cancer_code", ""))
            avail_by_key.setdefault((norm_mode, code), []).append(dict(record))

        missing_by_key: dict[tuple[str, str], list[dict]] = {}
        for record in response.attrs.get("missing_requests", []):
            norm_mode = _ONCOREF_DELEGATED_MODE_LABELS.get(
                str(record.get("normalization", "")),
                delegated_modes[0] if len(delegated_modes) == 1 else "",
            )
            code = str(record.get("cancer_code", ""))
            missing_by_key.setdefault((norm_mode, code), []).append(dict(record))

        # Only store codes whose availability did not expand into unrelated codes
        # (protects oncoref-only grouping codes like CRC_MSI).
        requested_set = {str(code) for code in requested_codes}
        expanded_requested = {
            str(record.get("requested_code", ""))
            for record in response.attrs.get("availability", [])
            if str(record.get("cancer_code", "")) not in requested_set
        }

        frames_by_key: dict[tuple[str, str], pd.DataFrame] = {}
        if not response.empty:
            if len(delegated_modes) == 1:
                norm_series = pd.Series(
                    delegated_modes[0], index=response.index, dtype=object
                )
            else:
                norm_series = (
                    response["normalization"]
                    .astype(str)
                    .map(lambda value: _ONCOREF_DELEGATED_MODE_LABELS.get(value, value))
                )
            code_series = response["cancer_code"].astype(str)
            for key, idx in response.groupby(
                [norm_series, code_series], sort=False
            ).indices.items():
                if not isinstance(key, tuple) or len(key) != 2:
                    continue
                norm_mode, code = key
                frames_by_key[(str(norm_mode), str(code))] = (
                    response.iloc[idx].reset_index(drop=True)
                )

        for mode in delegated_modes:
            for code in requested_codes:
                code_str = str(code)
                if code_str in expanded_requested:
                    continue
                entry = (
                    frames_by_key.get((mode, code_str), empty_template),
                    avail_by_key.get((mode, code_str), []),
                    missing_by_key.get((mode, code_str), []),
                    base_attrs,
                )
                if genes_key is None:
                    full_key = (view_kind, code_str, mode, sample_qc, collapse_kind)
                    self._lru_put(
                        self._full_entries, full_key, entry, self.max_full_entries
                    )
                else:
                    gene_key = (
                        view_kind,
                        code_str,
                        mode,
                        sample_qc,
                        genes_key,
                        collapse_kind,
                    )
                    self._lru_put(
                        self._gene_entries, gene_key, entry, self.max_gene_entries
                    )

    def get_filtered_request(
        self,
        *,
        view_kind: str,
        codes: Sequence[str],
        delegated_mode: str,
        sample_qc: str,
        genes: Optional[Sequence[str]],
        source_cohort: Optional[str | Sequence[str]],
        exclude_microarray_proxy: bool,
        collapse_kind: Optional[str],
    ) -> Optional[pd.DataFrame]:
        """Look up an exact gene-filtered source-filtered delegated response."""
        genes_key = self._genes_key(genes)
        if genes_key is None:
            return None
        key = (
            view_kind,
            tuple(str(c) for c in codes),
            delegated_mode,
            sample_qc,
            genes_key,
            self._source_cohort_key(source_cohort),
            bool(exclude_microarray_proxy),
            collapse_kind,
        )
        hit = self._lru_get(self._filtered_entries, key)
        if hit is None:
            return None
        frame, attrs = hit
        out = frame.copy()
        out.attrs.update(deepcopy(attrs))
        return out

    def store_filtered_request(
        self,
        *,
        view_kind: str,
        codes: Sequence[str],
        delegated_mode: str,
        sample_qc: str,
        genes: Optional[Sequence[str]],
        source_cohort: Optional[str | Sequence[str]],
        exclude_microarray_proxy: bool,
        collapse_kind: Optional[str],
        response: pd.DataFrame,
    ) -> None:
        """Cache a gene-filtered source-filtered delegated response."""
        genes_key = self._genes_key(genes)
        if genes_key is None:
            return
        key = (
            view_kind,
            tuple(str(c) for c in codes),
            delegated_mode,
            sample_qc,
            genes_key,
            self._source_cohort_key(source_cohort),
            bool(exclude_microarray_proxy),
            collapse_kind,
        )
        self._lru_put(
            self._filtered_entries,
            key,
            (response.copy(), deepcopy(dict(response.attrs))),
            self.max_filtered_entries,
        )


_DELEGATED_REFERENCE_CACHE = DelegatedReferenceExpressionCache()


def _delegated_cache() -> DelegatedReferenceExpressionCache:
    return _accessor_attr(
        "_DELEGATED_REFERENCE_CACHE", _DELEGATED_REFERENCE_CACHE
    )


def _reassemble_cached_entries(
    entries: Sequence[tuple[pd.DataFrame, list[dict], list[dict], dict]],
) -> pd.DataFrame:
    """Combine cached per-code slices into one caller-owned DataFrame."""
    frames = [entry[0] for entry in entries]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    base_attrs = deepcopy(entries[0][3]) if entries else {}
    out.attrs.update(base_attrs)
    out.attrs["availability"] = [
        dict(record) for entry in entries for record in entry[1]
    ]
    out.attrs["missing_requests"] = [
        dict(record) for entry in entries for record in entry[2]
    ]
    return out


def _derive_filtered_summary_from_cache(
    *,
    summary_codes: Sequence[str],
    delegated_mode: str,
    compatibility_genes: Optional[Sequence[str]],
    delegated_source_cohort: Optional[str | Sequence[str]],
    exclude_microarray_proxy: bool,
    collapse_kind: Optional[str],
) -> Optional[pd.DataFrame]:
    """Derive a source-filtered summary view when all codes are cached unfiltered."""
    import oncoref

    cache = _delegated_cache()
    entries = []
    for code in summary_codes:
        entry = cache.get_code_entry(
            view_kind="summary",
            code=str(code),
            delegated_mode=delegated_mode,
            sample_qc="all",
            genes=compatibility_genes,
            collapse_kind=collapse_kind,
        )
        if entry is None:
            return None
        entries.append(entry)

    avail_df = oncoref.cancer_reference_expression_availability(
        cancer_types=list(summary_codes),
        normalize=delegated_mode,
        sample_qc="all",
        reference_source="summary_rows_all",
        source_cohort=delegated_source_cohort,
        exclude_microarray_proxy=exclude_microarray_proxy,
    )
    out = _reassemble_cached_entries(entries)
    if delegated_source_cohort is not None and "source_cohort" in out.columns:
        raw_cohorts = (
            [delegated_source_cohort]
            if isinstance(delegated_source_cohort, str)
            else list(delegated_source_cohort)
        )
        allowed_cohorts = {
            oncoref.resolve_cohort_id(str(v), strict=False) or str(v)
            for v in raw_cohorts
            if str(v)
        }
        out = out.loc[
            out["source_cohort"].astype(str).isin(allowed_cohorts)
        ].reset_index(drop=True)

    avail_records = avail_df.to_dict("records")
    missing_records = avail_df.loc[~avail_df["available"]].to_dict("records")
    out.attrs["availability"] = avail_records
    out.attrs["missing_requests"] = missing_records
    return out


def _fetch_delegated_summary_frame(
    *,
    summary_codes: Optional[list[str]],
    compatibility_genes: Optional[list[str]],
    delegated_mode: str,
    include_provenance: bool,
    pool: bool,
    delegated_source_cohort: Optional[str | list[str]],
    exclude_microarray_proxy: bool,
    collapse_cdna_identical: bool,
    collapse_protein_identical: bool,
) -> pd.DataFrame:
    """Delegate summary-rows lookup to oncoref with bounded caching when unmodified."""
    import oncoref

    def _call_oncoref(codes_arg, *, include_prov: bool) -> pd.DataFrame:
        return oncoref.cancer_reference_expression(
            cancer_types=codes_arg,
            genes=compatibility_genes,
            normalize=delegated_mode,
            format="long",
            # Local post-projection pooling needs per-source sample weights
            # even when the caller omits provenance from the final schema.
            include_provenance=include_prov,
            on_missing="empty",
            auto_fetch=False,
            sample_qc="all",
            reference_source="summary_rows_all",
            gene_id_style="pirlygenes",
            gene_universe="pirlygenes",
            # Resolve source kinds with pirlygenes' registry and forward exact
            # cohorts. This avoids inheriting gaps in oncoref's kind map.
            source_kind=None,
            source_cohort=delegated_source_cohort,
            exclude_microarray_proxy=exclude_microarray_proxy,
            pool=False,
            collapse_cdna_identical=collapse_cdna_identical,
            collapse_protein_identical=collapse_protein_identical,
        )

    if not is_default_oncoref_reference_delegate() or summary_codes is None:
        return _call_oncoref(summary_codes, include_prov=include_provenance or pool)

    collapse_kind = DelegatedReferenceExpressionCache._collapse_kind(
        collapse_cdna_identical, collapse_protein_identical
    )

    if delegated_source_cohort is not None or exclude_microarray_proxy:
        # Check individual studies before either cache. A readable sibling
        # can mask an invalid source in the single-row availability view.
        # Let the owner enforce explicit rejection vs implicit omission.
        availability = oncoref.cancer_reference_expression_availability(
            cancer_types=summary_codes,
            normalize=delegated_mode,
            sample_qc="all",
            reference_source="summary_rows_all",
            source_cohort=delegated_source_cohort,
            exclude_microarray_proxy=exclude_microarray_proxy,
            all_sources=True,
        )
        if availability["missing_reason"].eq("invalid_source_scale").any():
            return _call_oncoref(summary_codes, include_prov=True)
        derived = _derive_filtered_summary_from_cache(
            summary_codes=summary_codes,
            delegated_mode=delegated_mode,
            compatibility_genes=compatibility_genes,
            delegated_source_cohort=delegated_source_cohort,
            exclude_microarray_proxy=exclude_microarray_proxy,
            collapse_kind=collapse_kind,
        )
        if derived is not None:
            return derived
        cache = _delegated_cache()
        cached_filtered = cache.get_filtered_request(
            view_kind="summary",
            codes=summary_codes,
            delegated_mode=delegated_mode,
            sample_qc="all",
            genes=compatibility_genes,
            source_cohort=delegated_source_cohort,
            exclude_microarray_proxy=exclude_microarray_proxy,
            collapse_kind=collapse_kind,
        )
        if cached_filtered is not None:
            return cached_filtered
        fetched = _call_oncoref(summary_codes, include_prov=True)
        cache.store_filtered_request(
            view_kind="summary",
            codes=summary_codes,
            delegated_mode=delegated_mode,
            sample_qc="all",
            genes=compatibility_genes,
            source_cohort=delegated_source_cohort,
            exclude_microarray_proxy=exclude_microarray_proxy,
            collapse_kind=collapse_kind,
            response=fetched,
        )
        return fetched

    cache = _delegated_cache()
    cached_by_code: dict[str, tuple] = {}
    missing_codes: list[str] = []
    for code in summary_codes:
        code_str = str(code)
        hit = cache.get_code_entry(
            view_kind="summary",
            code=code_str,
            delegated_mode=delegated_mode,
            sample_qc="all",
            genes=compatibility_genes,
            collapse_kind=collapse_kind,
        )
        if hit is not None:
            cached_by_code[code_str] = hit
        else:
            missing_codes.append(code_str)

    if not missing_codes:
        return _reassemble_cached_entries(
            [cached_by_code[str(code)] for code in summary_codes]
        )

    fetched = _call_oncoref(missing_codes, include_prov=True)
    cache.store_unfiltered_response(
        view_kind="summary",
        requested_codes=missing_codes,
        delegated_modes=(delegated_mode,),
        sample_qc="all",
        genes=compatibility_genes,
        collapse_kind=collapse_kind,
        response=fetched,
    )
    if len(missing_codes) == len(summary_codes):
        return fetched

    entries = []
    for code in summary_codes:
        code_str = str(code)
        entry = cached_by_code.get(code_str)
        if entry is None:
            entry = cache.get_code_entry(
                view_kind="summary",
                code=code_str,
                delegated_mode=delegated_mode,
                sample_qc="all",
                genes=compatibility_genes,
                collapse_kind=collapse_kind,
            )
        if entry is None:
            # Fallback if an uncacheable oncoref-only grouping was mixed in.
            return _call_oncoref(summary_codes, include_prov=True)
        entries.append(entry)
    return _reassemble_cached_entries(entries)


def _fetch_delegated_artifact_frame(
    *,
    codes: list[str],
    compatibility_genes: Optional[list[str]],
    delegated_mode: str,
    sample_qc: str,
    include_provenance: bool,
    pool: bool,
    collapse_cdna_identical: bool,
    collapse_protein_identical: bool,
) -> pd.DataFrame:
    """Delegate artifact-only lookup to oncoref with bounded caching when unmodified."""
    import oncoref

    def _call_oncoref(codes_arg, *, include_prov: bool) -> pd.DataFrame:
        return oncoref.cancer_reference_expression(
            cancer_types=codes_arg,
            genes=compatibility_genes,
            normalize=delegated_mode,
            format="long",
            include_provenance=include_prov,
            on_missing="empty",
            auto_fetch=False,
            sample_qc=sample_qc,
            reference_source="artifact",
            gene_id_style="pirlygenes",
            gene_universe="pirlygenes",
            source_kind=None,
            source_cohort=None,
            exclude_microarray_proxy=False,
            pool=False,
            collapse_cdna_identical=collapse_cdna_identical,
            collapse_protein_identical=collapse_protein_identical,
        )

    if not is_default_oncoref_reference_delegate():
        return _call_oncoref(codes, include_prov=include_provenance or pool)

    collapse_kind = DelegatedReferenceExpressionCache._collapse_kind(
        collapse_cdna_identical, collapse_protein_identical
    )
    cache = _delegated_cache()
    cached_by_code: dict[str, tuple] = {}
    missing_codes: list[str] = []
    for code in codes:
        code_str = str(code)
        hit = cache.get_code_entry(
            view_kind="artifact",
            code=code_str,
            delegated_mode=delegated_mode,
            sample_qc=sample_qc,
            genes=compatibility_genes,
            collapse_kind=collapse_kind,
        )
        if hit is not None:
            cached_by_code[code_str] = hit
        else:
            missing_codes.append(code_str)

    if not missing_codes:
        return _reassemble_cached_entries(
            [cached_by_code[str(code)] for code in codes]
        )

    fetched = _call_oncoref(missing_codes, include_prov=True)
    cache.store_unfiltered_response(
        view_kind="artifact",
        requested_codes=missing_codes,
        delegated_modes=(delegated_mode,),
        sample_qc=sample_qc,
        genes=compatibility_genes,
        collapse_kind=collapse_kind,
        response=fetched,
    )
    if len(missing_codes) == len(codes):
        return fetched

    entries = []
    for code in codes:
        code_str = str(code)
        entry = cached_by_code.get(code_str)
        if entry is None:
            entry = cache.get_code_entry(
                view_kind="artifact",
                code=code_str,
                delegated_mode=delegated_mode,
                sample_qc=sample_qc,
                genes=compatibility_genes,
                collapse_kind=collapse_kind,
            )
        if entry is None:
            return _call_oncoref(codes, include_prov=True)
        entries.append(entry)
    return _reassemble_cached_entries(entries)


def _prefetch_delegated_reference_modes(
    *,
    cancer_types: Optional[list[str]],
    genes: Optional[str | list[str]],
    modes: Sequence[str],
    exclude_microarray_proxy: bool,
    source_kind: Optional[str | list[str]],
    source_cohort: Optional[str | list[str]],
    collapse_protein_identical: bool,
    collapse_cdna_identical: bool,
) -> None:
    """Batch multi-mode summary fetches so oncoref reuses its per-code shard cache."""
    if not is_default_oncoref_reference_delegate() or not cancer_types:
        return
    delegated_modes = list(
        dict.fromkeys(
            mode.removesuffix("_log1p") if mode.endswith("_log1p") else mode
            for mode in modes
        )
    )
    if len(delegated_modes) < 2:
        return
    requested_source_cohort = (
        None
        if source_cohort is None
        else (
            source_cohort
            if isinstance(source_cohort, str)
            else list(source_cohort)
        )
    )
    delegated_source_cohort = _reference_compatibility_source_cohorts(
        source_kind,
        requested_source_cohort,
    )
    if delegated_source_cohort is not None or exclude_microarray_proxy:
        return
    summary_codes, _artifact_codes = _partition_reference_codes_by_owner_view(
        cancer_types
    )
    if not summary_codes:
        return
    requested_genes = (
        None
        if genes is None
        else ([genes] if isinstance(genes, str) else list(genes))
    )
    compatibility_genes = _reference_compatibility_genes(requested_genes)
    collapse_kind = DelegatedReferenceExpressionCache._collapse_kind(
        collapse_cdna_identical, collapse_protein_identical
    )
    cache = _delegated_cache()
    missing_both = [
        str(code)
        for code in summary_codes
        if all(
            cache.get_code_entry(
                view_kind="summary",
                code=str(code),
                delegated_mode=mode,
                sample_qc="all",
                genes=compatibility_genes,
                collapse_kind=collapse_kind,
            )
            is None
            for mode in delegated_modes
        )
    ]
    if not missing_both:
        return

    import oncoref

    batched = oncoref.cancer_reference_expression(
        cancer_types=missing_both,
        genes=compatibility_genes,
        normalize=delegated_modes,
        format="long",
        include_provenance=True,
        on_missing="empty",
        auto_fetch=False,
        sample_qc="all",
        reference_source="summary_rows_all",
        gene_id_style="pirlygenes",
        gene_universe="pirlygenes",
        source_kind=None,
        source_cohort=None,
        exclude_microarray_proxy=False,
        pool=False,
        collapse_cdna_identical=collapse_cdna_identical,
        collapse_protein_identical=collapse_protein_identical,
    )
    cache.store_unfiltered_response(
        view_kind="summary",
        requested_codes=missing_both,
        delegated_modes=delegated_modes,
        sample_qc="all",
        genes=compatibility_genes,
        collapse_kind=collapse_kind,
        response=batched,
    )
