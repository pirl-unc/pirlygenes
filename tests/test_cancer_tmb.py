"""Delegated TMB values retain the owner’s median/mean/estimate distinctions."""

import math

import pandas as pd

from pirlygenes.gene_sets_cancer import cancer_tmb, cancer_tmb_df, resolve_cancer_type

_EXPECTED_COLS = [
    "cancer_code",
    "median_tmb_mut_mb",
    "n_samples",
    "source",
    "pmid_doi",
    "confidence",
    "notes",
    "estimate_type",
    "source_scope",
    "missing_reason",
]


def test_n_samples_present_for_small_cohort_estimates():
    """The cohort size behind each estimate is tracked in n_samples; the
    rare/weak-n entities added from the literature audit carry an explicit n
    (e.g. CRANIO n=3, HCL n=1) so low-precision estimates are transparent."""
    df = cancer_tmb_df().set_index("cancer_code")
    for code in ("CRANIO", "MTC", "HCL"):
        assert df.loc[code, "tmb_mut_mb"] > 0
        assert df.loc[code, "n_samples"] > 0
        assert df.loc[code, "confidence"] in {"high", "medium", "low"}


def test_schema_and_unique_codes():
    df = cancer_tmb_df()
    assert set(_EXPECTED_COLS) <= set(df.columns)
    assert {"tmb_mut_mb", "tmb_statistic", "mean_tmb_mut_mb", "estimate_tmb_mut_mb"} <= set(df.columns)
    codes = df["cancer_code"].astype(str)
    assert codes.is_unique
    # Every code must be a real registry code.
    for code in codes:
        assert resolve_cancer_type(code) is not None


def test_values_positive_and_plausible():
    df = cancer_tmb_df()
    vals = df.dropna(subset=["median_tmb_mut_mb"])["median_tmb_mut_mb"].astype(float)
    assert (vals > 0).all()
    # Median TMB by type should sit in a sane range (mut/Mb); the genuine high
    # end is the *ultramutated* subtypes — POLE-mutant endometrial (UCEC_POLE) is
    # >100 mut/Mb by definition — then UV-driven non-melanoma skin (BCC ~65,
    # cSCC ~45), melanoma ~13; pheo/retinoblastoma the low end (<0.1). The
    # ceiling still catches scale/typo errors (e.g. a 50000 fat-finger).
    assert vals.max() < 1000
    assert vals.min() >= 0.01


def test_every_value_is_cited():
    """A non-blank TMB value must carry a source + PMID/DOI; a blank value must
    be explicitly flagged confidence=none (an honest gap, not a silent absence)."""
    df = cancer_tmb_df()
    for row in df.itertuples():
        has_value = isinstance(row.tmb_mut_mb, float) and not math.isnan(
            row.tmb_mut_mb
        )
        if has_value:
            assert isinstance(row.source, str) and row.source.strip()
            assert isinstance(row.pmid_doi, str) and row.pmid_doi.strip()
            assert row.confidence in {"high", "medium", "low"}
        else:
            assert row.confidence == "none"
            assert isinstance(row.missing_reason, str) and row.missing_reason.strip()


def test_estimate_provenance_is_structured():
    df = cancer_tmb_df()
    allowed = {
        "published_median",
        "approximate_literature",
        "panel_inferred",
        "small_n",
        "order_of_magnitude",
        "unknown", "curated_estimate", "reported_summary",
        "approximate_capture_normalized", "sample_recomputed_median",
        "subtype_proxy", "published_mean", "broader_cohort_proxy",
    }
    assert set(df["estimate_type"].dropna()) <= allowed
    blanks = df[df["tmb_mut_mb"].isna()]
    assert set(blanks["estimate_type"]) == {"unknown"}
    assert blanks["missing_reason"].astype(str).str.len().gt(0).all()

    midgut = df.set_index("cancer_code").loc["NET_MIDGUT"]
    assert midgut["median_tmb_mut_mb"] == 1.05
    assert midgut["source_scope"] == "advanced_site_specific_cohort"

    # oncoref 1.8.190 replaces the former pooled-source gap with a direct,
    # source-backed rectal-NET median. Its new registry-aware helper also marks
    # the mixed BTC/NSCLC estimates as aggregate-source evidence.
    indexed = df.set_index("cancer_code")
    assert indexed.loc["NET_RECTAL", "median_tmb_mut_mb"] == 1.15
    assert indexed.loc["NET_RECTAL", "source_scope"] == "cancer_code_direct"
    assert indexed.loc["BTC", "median_tmb_mut_mb"] == 1.23
    assert indexed.loc["BTC", "source_scope"] == "aggregate_source"
    assert indexed.loc["NSCLC", "median_tmb_mut_mb"] == 8.0
    assert indexed.loc["NSCLC", "source_scope"] == "aggregate_source"


def test_accessor_map_omits_blanks():
    mapping = cancer_tmb()
    assert isinstance(mapping, dict)
    # Blank-value codes (no published median) are absent from the map.
    assert "STAD_MSI" not in mapping
    assert "CML" not in mapping
    # Well-established values are present.
    assert "SKCM" in mapping and "PRAD" in mapping


def test_accessor_resolves_aliases():
    # melanoma -> SKCM (high TMB), prostate -> PRAD (low TMB)
    assert cancer_tmb("melanoma") == cancer_tmb("SKCM")
    assert cancer_tmb("melanoma") > cancer_tmb("prostate")
    # A code with no curated value returns None rather than raising.
    assert cancer_tmb("STAD_MSI") is None


def test_skcm_is_highest_among_common_types():
    mapping = cancer_tmb()
    assert mapping["SKCM"] == max(
        mapping[c] for c in ("SKCM", "LUAD", "LUSC", "BLCA", "BRCA", "PRAD")
    )


def test_subtype_inherits_parent_tmb():
    """Molecular / histology subtypes with no curated row inherit the nearest
    ancestor's TMB by walking parent_code (default inherit=True)."""
    # subtypes with NO curated row inherit the parent: LUAD_KRAS/STK11 -> LUAD
    # (smoking, ~= parent), SCLC_ASCL1 -> SCLC, SARC_EPITH -> pan-SARC.
    assert cancer_tmb("LUAD_KRAS") == cancer_tmb("LUAD")
    assert cancer_tmb("SCLC_ASCL1") == cancer_tmb("SCLC")
    assert cancer_tmb("SARC_EPITH") == cancer_tmb("SARC")
    # but a subtype that genuinely DIFFERS gets its own cited row and overrides
    # the parent: LUAD_EGFR (never-smoker, lower) and SARC_CIC (CIC-driven, low).
    assert cancer_tmb("LUAD_EGFR", inherit=False) is not None
    assert 0 < cancer_tmb("LUAD_EGFR") < cancer_tmb("LUAD")
    assert cancer_tmb("SARC_CIC", inherit=False) is not None
    assert 0 < cancer_tmb("SARC_CIC") < cancer_tmb("SARC")
    # inherit=False is the strict direct-only lookup (no parent walk)
    assert cancer_tmb("LUAD_KRAS", inherit=False) is None
    # a top-level code with a genuinely blank value stays None even with inherit
    assert cancer_tmb("STAD_MSI") is None


def test_audited_stad_msi_gap_blocks_parent_inheritance():
    """A reviewed subtype gap must not borrow the pooled STAD median."""
    assert cancer_tmb("STAD") is not None
    assert cancer_tmb("STAD_MSI") is None
    assert cancer_tmb("STAD_MSI", inherit=False) is None

    row = cancer_tmb_df().set_index("cancer_code").loc["STAD_MSI"]
    assert pd.isna(row["median_tmb_mut_mb"])
    assert row["source_scope"] == "source_rejected_for_subtype_value"
    assert row["missing_reason"] == "no_supported_subtype_median"


def test_compatibility_map_preserves_typed_owner_values():
    import oncoref
    from pandas.testing import assert_frame_equal

    assert_frame_equal(cancer_tmb_df(), oncoref.cancer_tmb_df())
    assert cancer_tmb() == oncoref.cancer_tmb()
    rows = cancer_tmb_df().set_index("cancer_code")
    # This source is an approximation, so it must not become a published median.
    assert rows.loc["HCL", "tmb_statistic"] == "approximate"
    assert pd.isna(rows.loc["HCL", "median_tmb_mut_mb"])
    assert cancer_tmb("HCL") == rows.loc["HCL", "estimate_tmb_mut_mb"]
