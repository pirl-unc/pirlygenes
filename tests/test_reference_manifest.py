"""Regression fences for the lightweight reference-availability manifest."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import oncoref
import pandas as pd

from pirlygenes.expression import available_cancer_expression_references
from pirlygenes.expression import accessors


_ROOT = Path(__file__).resolve().parent.parent
_PUBLIC_COLUMNS = [
    "cancer_code",
    "source_cohort",
    "source_project",
    "source_version",
    "n_samples",
    "processing_pipeline",
    "tumor_origin",
    "metastasis_site",
]


def test_availability_never_loads_full_expression_frame(monkeypatch):
    accessors._load_available_reference_manifest.cache_clear()
    delegated_calls = []
    delegated = oncoref.cancer_reference_expression_availability
    monkeypatch.setattr(
        oncoref,
        "cancer_reference_expression_availability",
        lambda **kwargs: delegated_calls.append(kwargs) or delegated(**kwargs),
    )
    monkeypatch.setattr(
        accessors,
        "_load_cancer_reference_expression",
        lambda: (_ for _ in ()).throw(
            AssertionError("availability loaded the full expression frame")
        ),
    )
    monkeypatch.setattr(
        accessors,
        "_cohort_matrices_root",
        lambda: (_ for _ in ()).throw(
            AssertionError("availability consulted the local cohort matrices")
        ),
    )

    result = available_cancer_expression_references()

    assert not result.empty
    assert result.shape[1] == 8
    assert result.columns.tolist() == _PUBLIC_COLUMNS
    assert delegated_calls[:2] == [
        {
            "normalize": "tpm_clean",
            "sample_qc": "all",
            "reference_source": "summary_rows_all",
            "all_sources": True,
        },
        {
            "normalize": "tpm_clean",
            "sample_qc": "artifact",
            "reference_source": "artifact",
        },
    ]
    assert all(
        call.get("all_sources") is True
        for call in delegated_calls
        if call.get("reference_source") == "summary_rows_all"
    )


def test_availability_keys_match_summary_plus_artifact_only_union():
    summary = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean",
        sample_qc="all",
        reference_source="summary_rows_all",
        all_sources=True,
    )
    artifacts = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean",
        sample_qc="artifact",
        reference_source="artifact",
    )
    result = available_cancer_expression_references()

    summary_keys = set(map(
        tuple,
        summary[["cancer_code", "source_cohort"]]
        .astype(str)
        .itertuples(index=False, name=None),
    ))
    summary_codes = {code for code, _ in summary_keys}
    artifact_only_keys = set(map(
        tuple,
        artifacts.loc[
            artifacts["available"]
            & ~artifacts["cancer_code"].astype(str).isin(summary_codes),
            ["cancer_code", "source_cohort"],
        ].astype(str).itertuples(index=False, name=None),
    ))
    actual_keys = set(map(
        tuple,
        result[["cancer_code", "source_cohort"]]
        .astype(str)
        .itertuples(index=False, name=None),
    ))
    assert actual_keys == summary_keys | artifact_only_keys


def test_wide_matrix_provenance_matches_selected_sources_within_availability():
    provenance = accessors._canonicalize_source_cohort_ids(
        pd.read_parquet(
            accessors._cohort_matrices_root()
            / accessors._COHORT_MATRIX_FILES["provenance"],
            columns=["cancer_code", "source_cohort"],
        )
    )
    result = available_cancer_expression_references()

    expected_keys = set(
        map(tuple, provenance.astype(str).itertuples(index=False, name=None))
    )
    actual_keys = set(map(
        tuple,
        result[["cancer_code", "source_cohort"]]
        .astype(str)
        .itertuples(index=False, name=None),
    ))
    selected = oncoref.cancer_reference_expression_availability(
        normalize="tpm_clean", sample_qc="all",
        reference_source="summary_rows", all_sources=False,
    )
    selected_keys = set(
        selected.loc[selected["available"], ["cancer_code", "source_cohort"]]
        .astype(str).itertuples(index=False, name=None)
    )
    assert provenance["cancer_code"].is_unique
    assert expected_keys == selected_keys
    assert expected_keys <= actual_keys
    assert ("NUTM", "TREEHOUSE_POLYA_25_01") in actual_keys - expected_keys
    assert not any("TCGA_SUBSET" in cohort for _, cohort in actual_keys)


def test_availability_preserves_the_complete_public_manifest():
    result = available_cancer_expression_references().copy()
    for column in result:
        result[column] = result[column].map(
            lambda value: "<NA>" if pd.isna(value) else str(value)
        )
    payload = result.to_csv(index=False, lineterminator="\n").encode()

    # Captured from the compact owner manifest with its canonical cohort IDs.
    # This pins every public value and row order, while the readable cohort-label
    # test below makes the most drift-prone compatibility cases explicit.
    expected = (
        _ROOT / "tests" / "data" / "reference-availability.sha256"
    ).read_text().strip()
    assert hashlib.sha256(payload).hexdigest() == expected


def test_availability_keeps_compatibility_only_and_recent_cohort_labels():
    result = available_cancer_expression_references()
    keys = set(map(
        tuple,
        result[["cancer_code", "source_cohort"]]
        .astype(str)
        .itertuples(index=False, name=None),
    ))
    expected = {
        (code, "TREEHOUSE_POLYA_25_01_MBL_SUBGROUP_MARKERS")
        for code in ("MBL_G3", "MBL_G4", "MBL_SHH", "MBL_WNT")
    }
    expected.update({
        ("BRCA_TNBC", "TREEHOUSE_POLYA_25_01_TCGA_BRCA_TNBC"),
        ("MTC", "GSE32662_PRINGLE_2012_MTC"),
        ("NUTM", "TREEHOUSE_POLYA_25_01"),
        ("NUTM", "UNC_NUTM1"),
        ("NEC_MERKEL", "GSE235092_MERKEL_2024"),
        ("ACINIC", "GSE294016_BARTL_2025_SGC"),
        ("SARC_CHON", "GSE299759_MEIJER_2026"),
        ("SARC_CHOR", "GSE239531_VANOOST_2024"),
        ("SARC_PEC", "GSE328026_PECOMA_2026"),
        ("SARC_ESS_HG", "GSE85383_YOSHIDA_2017_ESS"),
        ("SARC_ESS_LG", "GSE85383_YOSHIDA_2017_ESS"),
        ("HCL", "ZENODO_14917813_BOHN_2026_HCL"),
        ("BCC", "GSE125285_BCC_CSCC"),
        ("cSCC", "GSE125285_BCC_CSCC"),
        ("GBC", "GSE139682_GBC"),
        ("EPN", "GSE141460_GOJO_2020_EPN"),
        ("CRANIO", "OPENPBTA_V23_CBTN_CRANIO"),
        ("DIPG", "OPENPBTA_V23_DIPG_H3K27"),
        ("VSCC", "SRP449588_VSCC_2024"),
    })
    assert expected <= keys
    tnbc = result.loc[result["cancer_code"].eq("BRCA_TNBC")]
    assert len(tnbc) == 1
    assert int(tnbc.iloc[0]["n_samples"]) == 157

    ess = result.loc[
        result["cancer_code"].astype(str).isin({"SARC_ESS_HG", "SARC_ESS_LG"})
    ]
    assert set(ess["source_project"].astype(str)) == {"GEO"}
    assert ess["source_version"].astype(str).str.startswith(
        "GSE85383/GPL22303; unit=TPM proxy;"
    ).all()
    assert ess["source_version"].astype(str).str.contains(
        "clean_tpm_profile=treehouse_polya_25_01_median_v1",
        regex=False,
    ).all()
    assert set(ess["tumor_origin"].astype(str)) == {"primary"}
    assert set(ess["processing_pipeline"].astype(str)) == {
        "GPL22303 series-matrix log2 intensity with GPL13497 symbol bridge "
        "to TPM proxy; Ensembl 112"
    }

    pecoma = result.loc[
        result["cancer_code"].astype(str).eq("SARC_PEC")
        & result["source_cohort"].astype(str).eq("GSE328026_PECOMA_2026")
    ]
    assert len(pecoma) == 1
    # Structured source metadata is owned and exposed by oncoref. Keep the
    # compact pirlygenes compatibility manifest stable at its historical eight
    # columns while using the owner API for richer provenance.
    pecoma_source = oncoref.cancer_reference_expression_source_metadata(
        "SARC_PEC",
        source_cohort="GSE328026_PECOMA_2026",
    )
    assert pecoma_source["source_pmid"] == "PMID:42331846"


def test_availability_returns_a_defensive_copy():
    first = available_cancer_expression_references()
    expected = available_cancer_expression_references().iloc[0]["source_cohort"]
    first.loc[0, "source_cohort"] = "MUTATED"

    second = available_cancer_expression_references()

    assert second.iloc[0]["source_cohort"] == expected


def test_availability_sorts_categorical_origins_without_a_fill_sentinel():
    source = pd.DataFrame(
        {
            "cancer_code": ["AAA"] * 4,
            "source_cohort": ["unknown", "met", "mixed", "primary"],
            "tumor_origin": pd.Categorical(
                [pd.NA, "metastasis", "mixed", "primary"],
                categories=["primary", "mixed", "metastasis"],
            ),
        }
    )

    result = accessors._build_available_references(source)

    assert result["source_cohort"].tolist() == [
        "primary",
        "mixed",
        "met",
        "unknown",
    ]


def test_fresh_process_availability_peak_rss_stays_below_one_gb():
    code = """
import sys
from pathlib import Path
from pirlygenes.expression import available_cancer_expression_references

assert sys.gettrace() is None, 'memory probe inherited coverage/debug tracing'
result = available_cancer_expression_references()
assert not result.empty
assert result.shape[1] == 8
if sys.platform.startswith('linux'):
    # getrusage().ru_maxrss retains the forked pytest parent's historical
    # high-water mark across exec on Linux. VmHWM belongs to this executable's
    # new memory map and therefore measures the intended fresh process.
    status = Path('/proc/self/status').read_text().splitlines()
    peak_kib = next(line for line in status if line.startswith('VmHWM:')).split()[1]
    peak_bytes = int(peak_kib) * 1024
else:
    import resource
    peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(peak_bytes)
"""
    env = os.environ.copy()
    # Do not make coverage/debug instrumentation part of the measured workload.
    for name in tuple(env):
        if name.startswith(("COV_CORE_", "COVERAGE_")):
            env.pop(name)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    peak_bytes = int(completed.stdout.strip().splitlines()[-1])
    assert peak_bytes < 1_000_000_000, (
        f"availability used {peak_bytes / 1e9:.2f} GB peak RSS; it must remain "
        "a gene-independent manifest read"
    )


def test_availability_cold_offline_skips_artifact_download(tmp_path, monkeypatch):
    """Cold availability reads must not download OncoRef's bulk archive (#654)."""
    from oncoref import data_bundle as oncoref_data_bundle

    empty_owner_cache = tmp_path / "empty-oncoref"
    empty_owner_cache.mkdir()
    monkeypatch.setenv("CANCERDATA_BUNDLED_DATA", str(empty_owner_cache))
    monkeypatch.setenv("OPENVAX_OFFLINE", "1")
    delegated_calls = []
    delegated = oncoref.cancer_reference_expression_availability
    monkeypatch.setattr(
        oncoref,
        "cancer_reference_expression_availability",
        lambda **kwargs: delegated_calls.append(kwargs) or delegated(**kwargs),
    )
    monkeypatch.setattr(
        oncoref_data_bundle,
        "ensure_local",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("availability triggered bulk OncoRef download")
        ),
    )
    accessors._load_available_reference_manifest.cache_clear()
    try:
        assert accessors.owner_percentile_artifacts_are_local() is False
        result = available_cancer_expression_references()
        assert not result.empty
        assert result.columns.tolist() == _PUBLIC_COLUMNS
        assert delegated_calls == [
            {
                "normalize": "tpm_clean",
                "sample_qc": "all",
                "reference_source": "summary_rows_all",
                "all_sources": True,
            }
        ]
    finally:
        accessors._load_available_reference_manifest.cache_clear()
