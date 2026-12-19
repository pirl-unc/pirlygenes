"""Unified cohort normalization-matrices object (#319): one object bundling the
tpm / clean_tpm / clean_tpm_biological stages so a consumer can't re-normalize
inconsistently."""

import json

import oncoref
import pytest
from oncoref import data_bundle as oncoref_data_bundle

from pirlygenes.expression import (
    COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE,
    COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION,
    CohortExpressionMatrices,
    cohort_expression_matrices,
    cohort_expression_matrices_metadata,
)
from pirlygenes.expression import accessors
from pirlygenes.version import DATA_VERSION


def _write_current_metadata(root):
    (root / "metadata.json").write_text(json.dumps({
        "artifact_type": COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE,
        "canonical_gene_ids": True,
        "schema_version": COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION,
        "pirlygenes_data_version": DATA_VERSION,
        "built_from": {
            "data_version": oncoref_data_bundle.DATA_VERSION,
            "package": "oncoref",
            "package_version": oncoref.__version__,
        },
        "tables": {
            "tpm": {"file": "tpm.parquet", "rows": 3},
            "clean_tpm": {"file": "clean_tpm.parquet", "rows": 3},
            "provenance": {"file": "provenance.parquet", "rows": 2},
        },
    }))


def _disable_precomputed_matrices(monkeypatch, tmp_path):
    accessors._load_precomputed_cohort_matrices.cache_clear()
    from pathlib import Path
    root = Path(tmp_path)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root / "missing")


def _install_fake_reference(monkeypatch, fake):
    """Install a delegated long-form accessor over an old-summary fixture."""
    import pandas as pd

    def fake_accessor(
        cancer_types=None,
        genes=None,
        normalize="tpm_clean",
        *,
        format="long",
        include_provenance=True,
        **_kwargs,
    ):
        assert format == "long"
        df = fake.copy()
        if cancer_types is not None:
            codes = [cancer_types] if isinstance(cancer_types, str) else list(cancer_types)
            df = df[df["cancer_code"].astype(str).isin(map(str, codes))]
        if genes is not None:
            requested = [genes] if isinstance(genes, str) else list(genes)
            requested = {str(gene) for gene in requested}
            df = df[
                df["Ensembl_Gene_ID"].astype(str).isin(requested)
                | df["Symbol"].astype(str).isin(requested)
            ]
        modes = [normalize] if isinstance(normalize, str) else list(normalize)
        mode_columns = {
            "tpm": ("TPM_median", "TPM_q1", "TPM_q3", "TPM"),
            "tpm_clean": (
                "TPM_clean_median",
                "TPM_clean_q1",
                "TPM_clean_q3",
                "TPM_clean",
            ),
        }
        parts = []
        for mode in modes:
            median, q1, q3, label = mode_columns[mode]
            columns = [
                "Ensembl_Gene_ID", "Symbol", "cancer_code", "source_cohort",
            ]
            if include_provenance:
                columns.extend([
                    "source_project", "source_version", "n_samples",
                    "n_detected", "processing_pipeline", "notes",
                ])
            part = df[[col for col in columns if col in df.columns]].copy()
            part["Proteoform_ID"] = part["Ensembl_Gene_ID"]
            part["Member_Ensembl_Gene_IDs"] = part["Ensembl_Gene_ID"]
            part["normalization"] = label
            part["expression"] = pd.to_numeric(df[median], errors="coerce")
            part["q1"] = pd.to_numeric(df[q1], errors="coerce")
            part["q3"] = pd.to_numeric(df[q3], errors="coerce")
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    # The shared derivation cache still uses the frame identity to invalidate
    # rebuilt canonical matrices; values now come through the delegated accessor.
    monkeypatch.setattr(accessors, "_load_cancer_reference_expression", lambda: fake)
    monkeypatch.setattr(accessors, "cancer_reference_expression", fake_accessor)
    accessors._SHARED_REFERENCE_DERIVATION_CACHE.clear()
    accessors._load_precomputed_cohort_matrices.cache_clear()


def test_matrices_bundle_three_stages_and_provenance():
    v = cohort_expression_matrices("CLL", genes=["MS4A1", "MALAT1", "RPL13A"])
    assert isinstance(v, CohortExpressionMatrices)
    for frame in (v.tpm, v.clean_tpm, v.clean_tpm_biological):
        assert {"Ensembl_Gene_ID", "Symbol"} <= set(frame.columns)
    # biological matrix drops the censored genes (MALAT1 technical, RPL13A ribo),
    # keeps real biology (MS4A1)
    bio = set(v.clean_tpm_biological["Symbol"])
    assert "MS4A1" in bio
    assert "MALAT1" not in bio and "RPL13A" not in bio
    # tpm/clean_tpm keep all requested genes (technical included)
    assert {"MS4A1", "MALAT1", "RPL13A"} <= set(v.clean_tpm["Symbol"])
    # provenance records the cohort + pipeline (native unit)
    assert "source_cohort" in v.provenance.columns
    assert "processing_pipeline" in v.provenance.columns
    assert len(v.provenance) >= 1


def test_matrices_metadata_matches_current_data_contract():
    """The materialized matrices must match current pirlygenes/oncoref data.

    ``built_from.package_version`` records the wheel that built the artifact; it
    need not equal the running wheel when oncoref publishes an unrelated,
    data-preserving code release.
    """
    metadata = cohort_expression_matrices_metadata()
    if not metadata:
        pytest.skip("cohort matrices artifact not present in this checkout/cache")
    assert metadata.get("pirlygenes_data_version") == DATA_VERSION, (
        "cohort matrices metadata pirlygenes_data_version="
        f"{metadata.get('pirlygenes_data_version')!r} != "
        f"DATA_VERSION={DATA_VERSION!r}; regenerate the matrices "
        "(scripts/generate_cohort_expression_matrices.py) after bumping DATA_VERSION"
    )
    assert metadata.get("artifact_type") == (
        COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE
    )
    assert metadata.get("schema_version") == (
        COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION
    )
    assert metadata["built_from"]["package"] == "oncoref"
    assert metadata["built_from"]["package_version"]
    assert metadata["built_from"]["data_version"] == (
        oncoref_data_bundle.DATA_VERSION
    )


def test_matrices_metadata_is_a_defensive_copy():
    first = cohort_expression_matrices_metadata()
    first["built_from"]["package"] = "mutated"

    assert cohort_expression_matrices_metadata()["built_from"]["package"] == (
        "oncoref"
    )


def test_matrices_clean_differs_from_tpm_for_technical_gene():
    """clean_tpm_16_9_75 changes the technical gene's value vs plain TPM (the whole
    point of having both stages in one object)."""
    v = cohort_expression_matrices("CLL", genes=["MS4A1", "MALAT1"])
    tpm = dict(zip(v.tpm["Symbol"], v.tpm["CLL"]))
    clean = dict(zip(v.clean_tpm["Symbol"], v.clean_tpm["CLL"]))
    # MALAT1 (polyA-bias technical) is suppressed under clean_tpm_16_9_75
    assert clean["MALAT1"] != tpm["MALAT1"]


def test_matrices_include_cmn_and_ifs_from_the_owner_manifest():
    matrices = cohort_expression_matrices(["CMN", "SARC_IFS"], genes=["TP53"])

    assert {"CMN", "SARC_IFS"} <= set(matrices.tpm.columns)
    assert {"CMN", "SARC_IFS"} <= set(matrices.clean_tpm.columns)
    sources = set(matrices.provenance["source_cohort"].astype(str))
    assert "GSE11482_GADD_2010_CMN" in sources
    assert "TREEHOUSE_POLYA_25_01" in sources
    assert "TREEHOUSE_RIBOD_25_01" not in sources


def test_nutm_matrix_matches_selected_unc_summary():
    matrices = cohort_expression_matrices("NUTM", genes=["TP53", "PRAME"])
    assert matrices.provenance["source_cohort"].tolist() == ["UNC_NUTM1"]
    assert matrices.provenance["n_samples"].tolist() == [3]
    for mode, table in [("tpm", matrices.tpm), ("tpm_clean", matrices.clean_tpm)]:
        owner = oncoref.cancer_reference_expression(
            "NUTM", genes=["TP53", "PRAME"], normalize=mode, sample_qc="all",
            reference_source="summary_rows", format="long",
        )
        wanted = owner.set_index("Symbol")["expression"]
        actual = table.set_index("Symbol")["NUTM"]
        for symbol in ("TP53", "PRAME"):
            assert actual[symbol] == pytest.approx(wanted[symbol], abs=1e-6)


def test_aggregate_code_expands_in_matrices():
    """An aggregate code (SARC) expands to its subtype cohorts in the matrices."""
    v = cohort_expression_matrices("SARC", genes=["TP53"])
    cohort_cols = [c for c in v.tpm.columns if c not in ("Ensembl_Gene_ID", "Symbol")]
    assert any(c.startswith("SARC_") for c in cohort_cols)


def test_matrices_canonicalize_before_pivoting_symbol_drift(monkeypatch, tmp_path):
    import pandas as pd

    fake = pd.DataFrame(
        [
            {
                "Ensembl_Gene_ID": "ENSG00000141510",
                "Symbol": "old_tp53_alias",
                "cancer_code": "AAA",
                "source_cohort": "S1",
                "source_project": "fixture",
                "source_version": "fixture-v1",
                "TPM_median": 1.0,
                "TPM_q1": 1.0,
                "TPM_q3": 1.0,
                "TPM_clean_median": 10.0,
                "TPM_clean_q1": 10.0,
                "TPM_clean_q3": 10.0,
                "n_samples": 1,
                "n_detected": 1,
                "processing_pipeline": "fixture",
                "notes": "",
            },
            {
                "Ensembl_Gene_ID": "ENSG00000141510",
                "Symbol": "TP53",
                "cancer_code": "AAA",
                "source_cohort": "S1",
                "source_project": "fixture",
                "source_version": "fixture-v2",
                "TPM_median": 2.0,
                "TPM_q1": 2.0,
                "TPM_q3": 2.0,
                "TPM_clean_median": 20.0,
                "TPM_clean_q1": 20.0,
                "TPM_clean_q3": 20.0,
                "n_samples": 1,
                "n_detected": 1,
                "processing_pipeline": "fixture",
                "notes": "",
            },
        ]
    )
    _install_fake_reference(monkeypatch, fake)
    _disable_precomputed_matrices(monkeypatch, tmp_path)

    v = cohort_expression_matrices()

    assert v.tpm["Ensembl_Gene_ID"].tolist() == ["ENSG00000141510"]
    assert v.tpm["AAA"].iloc[0] == 3.0
    assert v.clean_tpm["AAA"].iloc[0] == 30.0


def test_matrices_ignore_unobserved_inherited_categories():
    """Owning-cache vocabularies must not create phantom cohort combinations."""
    import pandas as pd

    long = pd.DataFrame(
        {
            "Ensembl_Gene_ID": ["ENSG00000141510", "ENSG00000141510"],
            "Symbol": ["TP53", "TP53"],
            "cancer_code": pd.Categorical(
                ["AAA", "BBB"], categories=["AAA", "BBB", "UNUSED"]
            ),
            "source_cohort": pd.Categorical(
                ["S1", "S2"], categories=["S1", "S2", "UNUSED_SOURCE"]
            ),
            "normalization": pd.Categorical(
                ["TPM", "TPM"], categories=["TPM", "TPM_clean", "UNUSED_MODE"]
            ),
            "expression": [1.0, 2.0],
            "q1": [0.5, 1.5],
            "q3": [1.5, 2.5],
            "n_detected": [1, 1],
        }
    )

    canonical = accessors._canonicalize_matrix_rows(long)
    wide = accessors._pivot_expression_matrix(
        canonical,
        "TPM",
        ["Ensembl_Gene_ID"],
    )

    assert len(canonical) == 2
    assert set(zip(
        canonical["cancer_code"].astype(str),
        canonical["source_cohort"].astype(str),
    )) == {("AAA", "S1"), ("BBB", "S2")}
    assert wide.columns.tolist() == ["Ensembl_Gene_ID", "Symbol", "AAA", "BBB"]


def _fixture_row(ensg, code, version, tpm):
    return {
        "Ensembl_Gene_ID": ensg, "Symbol": ensg, "cancer_code": code,
        "source_cohort": "S1", "source_project": "fixture",
        "source_version": version, "TPM_median": tpm, "TPM_q1": tpm,
        "TPM_q3": tpm, "TPM_clean_median": tpm, "TPM_clean_q1": tpm,
        "TPM_clean_q3": tpm, "n_samples": 1, "n_detected": 1,
        "processing_pipeline": "fixture", "notes": "",
    }


def test_matrices_protein_coding_and_coverage_filters(monkeypatch, tmp_path):
    import pandas as pd

    # TP53 (protein_coding) in both cohorts; MALAT1 (lncRNA) in one cohort only.
    fake = pd.DataFrame([
        _fixture_row("ENSG00000141510", "AAA", "v1", 1.0),
        _fixture_row("ENSG00000141510", "BBB", "v1", 1.0),
        _fixture_row("ENSG00000251562", "AAA", "v1", 5.0),
    ])
    _install_fake_reference(monkeypatch, fake)

    _disable_precomputed_matrices(monkeypatch, tmp_path)
    pc = cohort_expression_matrices(protein_coding=True)
    assert pc.clean_tpm["Ensembl_Gene_ID"].tolist() == ["ENSG00000141510"]

    accessors._SHARED_REFERENCE_DERIVATION_CACHE.clear()
    _disable_precomputed_matrices(monkeypatch, tmp_path)
    cov = cohort_expression_matrices(min_cohort_coverage=1.0)
    # only TP53 is measured in every cohort
    assert cov.clean_tpm["Ensembl_Gene_ID"].tolist() == ["ENSG00000141510"]


def test_matrices_reject_invalid_min_cohort_coverage():
    import pytest

    with pytest.raises(ValueError, match="min_cohort_coverage"):
        cohort_expression_matrices("CLL", min_cohort_coverage=-0.1)
    with pytest.raises(ValueError, match="min_cohort_coverage"):
        cohort_expression_matrices("CLL", min_cohort_coverage=1.1)


def test_matrices_precomputed_artifact_fast_path(tmp_path, monkeypatch):
    import pandas as pd

    pd.DataFrame(
        {
            "Ensembl_Gene_ID": ["ENSG00000141510", "ENSG00000251562"],
            "Symbol": ["TP53", "MALAT1"],
            "CLL": [10.0, 20.0],
            "PRAD": [30.0, None],
        }
    ).to_parquet(tmp_path / "tpm.parquet", index=False)
    pd.DataFrame(
        {
            "Ensembl_Gene_ID": ["ENSG00000141510", "ENSG00000251562"],
            "Symbol": ["TP53", "MALAT1"],
            "CLL": [1.0, 2.0],
            "PRAD": [3.0, None],
        }
    ).to_parquet(tmp_path / "clean_tpm.parquet", index=False)
    pd.DataFrame(
        [
            {
                "cancer_code": "CLL",
                "source_cohort": "S1",
                "processing_pipeline": "fixture",
                "n_samples": 2,
            },
            {
                "cancer_code": "PRAD",
                "source_cohort": "S2",
                "processing_pipeline": "fixture",
                "n_samples": 3,
            },
        ]
    ).to_parquet(tmp_path / "provenance.parquet", index=False)
    _write_current_metadata(tmp_path)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: tmp_path)
    # When the artifact is usable, NEITHER fallback may run: not the canonical
    # rebuild, not the from-reference builder.
    for name in (
        "_shared_rebuilt_canonical_cohort_matrices",
        "_cohort_expression_matrices_from_reference",
    ):
        monkeypatch.setattr(
            accessors, name,
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("slow path used")),
        )

    v = cohort_expression_matrices("CLL", genes=["TP53"])

    assert v.tpm.columns.tolist() == ["Ensembl_Gene_ID", "Symbol", "CLL"]
    assert v.tpm["Ensembl_Gene_ID"].tolist() == ["ENSG00000141510"]
    assert v.clean_tpm["CLL"].tolist() == [1.0]
    assert v.provenance["source_cohort"].tolist() == ["S1"]


def test_matrices_precomputed_gene_filter_drops_empty_cohorts(tmp_path, monkeypatch):
    import pandas as pd

    pd.DataFrame(
        {
            "Ensembl_Gene_ID": ["ENSG00000141510"],
            "Symbol": ["TP53"],
            "CLL": [10.0],
            "PRAD": [None],
        }
    ).to_parquet(tmp_path / "tpm.parquet", index=False)
    pd.DataFrame(
        {
            "Ensembl_Gene_ID": ["ENSG00000141510"],
            "Symbol": ["TP53"],
            "CLL": [1.0],
            "PRAD": [None],
        }
    ).to_parquet(tmp_path / "clean_tpm.parquet", index=False)
    pd.DataFrame(
        [
            {"cancer_code": "CLL", "source_cohort": "S1",
             "processing_pipeline": "fixture", "n_samples": 2},
            {"cancer_code": "PRAD", "source_cohort": "S2",
             "processing_pipeline": "fixture", "n_samples": 3},
        ]
    ).to_parquet(tmp_path / "provenance.parquet", index=False)
    _write_current_metadata(tmp_path)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: tmp_path)

    v = cohort_expression_matrices(genes=["TP53"])

    assert v.tpm.columns.tolist() == ["Ensembl_Gene_ID", "Symbol", "CLL"]
    assert v.provenance["source_cohort"].tolist() == ["S1"]


# ---------------------------------------------------------------------------
# Unified-path robustness + equivalence
#
# The canonical path slices a request out of the *full* canonical matrices.
# That full matrix comes from the precomputed artifact when present, and is
# otherwise rebuilt from the reference; both feed the *same* filter, so the two
# must return identical results. The tests below pin that equivalence, exercise
# every fallback/corruption branch, and lock the gene-filter edge cases.
# ---------------------------------------------------------------------------

# Real ENSG IDs so canonicalization / biotype lookups resolve against the
# offline authority. TP53/ACTB are protein_coding; MALAT1 is a lncRNA.
TP53 = "ENSG00000141510"
ACTB = "ENSG00000075624"
MALAT1 = "ENSG00000251562"


def _ref_row(ensg, symbol, code, version, tpm, clean):
    return {
        "Ensembl_Gene_ID": ensg, "Symbol": symbol, "cancer_code": code,
        "source_cohort": f"{code}_SRC", "source_project": "fixture",
        "source_version": version, "TPM_median": tpm, "TPM_q1": tpm,
        "TPM_q3": tpm, "TPM_clean_median": clean, "TPM_clean_q1": clean,
        "TPM_clean_q3": clean, "n_samples": 4, "n_detected": 4,
        "processing_pipeline": "fixture", "notes": "",
    }


# Use real registry codes so explicit cancer_types resolve; the monkeypatched
# reference makes these the only data, independent of the bundled cohorts.
COHORT_A = "CLL"
COHORT_B = "PRAD"


def _synthetic_reference():
    """A reference frame with multiple cohorts, cross-version symbol drift on
    one ENSG, a coding + non-coding gene, and a gene present in only one
    cohort — enough surface for canonicalization, coverage, and biotype paths."""
    import pandas as pd

    return pd.DataFrame([
        # TP53: same ENSG, two symbols across versions in COHORT_A (symbol
        # drift), also present in COHORT_B. Canonicalization collapses the drift.
        _ref_row(TP53, "old_tp53_alias", COHORT_A, "v1", 1.0, 11.0),
        _ref_row(TP53, "TP53", COHORT_A, "v2", 2.0, 12.0),
        _ref_row(TP53, "TP53", COHORT_B, "v2", 4.0, 14.0),
        # ACTB: coding, both cohorts.
        _ref_row(ACTB, "ACTB", COHORT_A, "v2", 5.0, 15.0),
        _ref_row(ACTB, "ACTB", COHORT_B, "v2", 6.0, 16.0),
        # MALAT1: non-coding, COHORT_A only (drives coverage + biology filters).
        _ref_row(MALAT1, "MALAT1", COHORT_A, "v2", 7.0, 17.0),
    ])


def test_public_builder_returns_defensive_copies(monkeypatch, tmp_path):
    """Caller mutation must not poison the shared rebuild cache or fallback."""
    import pandas as pd

    _install_fake_reference(monkeypatch, _synthetic_reference())
    first = accessors.build_canonical_cohort_expression_matrices()
    expected = tuple(frame.copy() for frame in first)

    first[0].loc[:, COHORT_A] = -1.0
    first[1].loc[:, COHORT_A] = -1.0
    first[2].loc[:, "source_cohort"] = "POISONED"

    second = accessors.build_canonical_cohort_expression_matrices()
    for actual, original, mutated in zip(second, expected, first):
        pd.testing.assert_frame_equal(actual, original)
        assert actual is not mutated

    _disable_precomputed_matrices(monkeypatch, tmp_path)
    fallback = cohort_expression_matrices(COHORT_A)
    assert not fallback.tpm[COHORT_A].eq(-1.0).any()
    assert not fallback.clean_tpm[COHORT_A].eq(-1.0).any()
    assert "POISONED" not in set(fallback.provenance["source_cohort"])


def test_fallback_slices_shared_rebuild_without_public_full_copy(
    monkeypatch, tmp_path,
):
    """A missing artifact must not clone both full matrices per query."""
    _install_fake_reference(monkeypatch, _synthetic_reference())
    _disable_precomputed_matrices(monkeypatch, tmp_path)
    monkeypatch.setattr(
        accessors,
        "build_canonical_cohort_expression_matrices",
        lambda: (_ for _ in ()).throw(AssertionError("public copy path used")),
    )

    first = cohort_expression_matrices(COHORT_A, genes=[TP53])
    second = cohort_expression_matrices(COHORT_B, genes=[ACTB])

    assert first.tpm[COHORT_A].tolist() == [3.0]
    assert second.tpm[COHORT_B].tolist() == [6.0]


def _write_artifact_from_rebuild(root, monkeypatch, fake):
    """Materialize the precomputed artifact exactly as the generator does — as
    the serialized output of ``build_canonical_cohort_expression_matrices`` over
    ``fake`` —
    so artifact and rebuild are the same data through two code paths."""
    _install_fake_reference(monkeypatch, fake)
    tpm, clean, prov = accessors.build_canonical_cohort_expression_matrices()
    root.mkdir(parents=True, exist_ok=True)
    tpm.to_parquet(root / "tpm.parquet", index=False)
    clean.to_parquet(root / "clean_tpm.parquet", index=False)
    prov.to_parquet(root / "provenance.parquet", index=False)
    _write_current_metadata(root)
    return tpm, clean, prov


def _normalize(df):
    cols = sorted(df.columns)
    keys = [c for c in ("Ensembl_Gene_ID", "Symbol") if c in cols]
    out = df[cols]
    if keys:
        out = out.sort_values(keys)
    return out.reset_index(drop=True)


def _assert_matrices_equal(a, b, *, check_provenance=True):
    import pandas as pd

    for attr in ("tpm", "clean_tpm", "clean_tpm_biological"):
        pd.testing.assert_frame_equal(
            _normalize(getattr(a, attr)), _normalize(getattr(b, attr)),
            check_dtype=False, check_like=True, rtol=1e-9, atol=1e-9,
        )
    if check_provenance:
        pa = a.provenance.sort_values(list(a.provenance.columns)).reset_index(drop=True)
        pb = b.provenance.sort_values(list(b.provenance.columns)).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            pa,
            pb,
            check_dtype=False,
            check_categorical=False,
            check_like=True,
        )


def test_matrices_normalize_public_column_label_dtype():
    import pandas as pd

    matrix = pd.DataFrame(
        [["ENSG00000141510", "TP53", 1.0]],
        columns=pd.Index(["Ensembl_Gene_ID", "Symbol", "CLL"], dtype="string"),
    )
    provenance = pd.DataFrame(
        [["CLL", "fixture", 1]],
        columns=pd.Index(
            ["source_cohort", "processing_pipeline", "n_samples"],
            dtype="string",
        ),
    )

    matrices = CohortExpressionMatrices(matrix, matrix.copy(), matrix.copy(), provenance)

    assert matrices.tpm.columns.dtype == object
    assert matrices.clean_tpm.columns.dtype == object
    assert matrices.clean_tpm_biological.columns.dtype == object
    assert matrices.provenance.columns.dtype == object


_FILTER_CASES = [
    dict(),
    dict(cancer_types=COHORT_A),
    dict(cancer_types=[COHORT_A, COHORT_B]),
    dict(genes=["TP53"]),
    dict(genes=["TP53", "ACTB", "MALAT1"]),
    dict(cancer_types=COHORT_A, genes=["TP53", "MALAT1"]),
    dict(cancer_types=COHORT_B, genes=["MALAT1"]),       # gene absent in COHORT_B
    dict(protein_coding=True),
    dict(genes=["TP53", "MALAT1"], protein_coding=True),
    dict(min_cohort_coverage=1.0),
    dict(min_cohort_coverage=0.5),
    dict(cancer_types=[COHORT_A, COHORT_B], min_cohort_coverage=1.0),
]


@pytest.mark.parametrize("kwargs", _FILTER_CASES)
def test_artifact_path_equals_rebuild_path(tmp_path, monkeypatch, kwargs):
    """The gold invariant: for any filter combination, slicing the precomputed
    artifact returns exactly what rebuilding from the reference returns."""
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)

    # Artifact present → fast path.
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    from_artifact = cohort_expression_matrices(**kwargs)

    # Artifact absent → rebuild fallback (same reference + same filter).
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root / "absent")
    accessors._SHARED_REFERENCE_DERIVATION_CACHE.clear()
    from_rebuild = cohort_expression_matrices(**kwargs)

    _assert_matrices_equal(from_artifact, from_rebuild)


@pytest.mark.parametrize("cancer_types,genes", [
    ("CLL", ["MS4A1"]),
    ("CLL", ["MS4A1", "MALAT1", "RPL13A"]),
    ("PRAD", ["KLK3", "AR", "FOXA1"]),
    ("SARC", ["TP53"]),
])
def test_artifact_matches_from_reference_oracle_current_symbols(cancer_types, genes):
    """For current (non-retired) symbols, the artifact slice agrees with the
    independent from-reference builder on the real bundle — cross-checking the
    'slice the full matrix' path against 'filter during the pivot'."""
    fast = cohort_expression_matrices(cancer_types, genes=genes)
    oracle = accessors._cohort_expression_matrices_from_reference(
        cancer_types, genes=genes, canonicalize_genes=True)
    # The delegated compatibility boundary canonicalizes the historical
    # Treehouse DDLPS/WDLPS source label, so SARC provenance now matches the
    # precomputed artifact as exactly as the expression matrices do.
    _assert_matrices_equal(fast, oracle)


def test_canonical_path_resolves_retired_synonym():
    """The canonical path resolves a retired NCBI synonym to its current gene
    (GNB2L1 → RACK1, ENSG00000204628). This is intentionally richer than the
    plain ``filter_to_genes`` symbol match."""
    v = cohort_expression_matrices("CLL", genes=["GNB2L1"])
    assert "ENSG00000204628" in set(v.tpm["Ensembl_Gene_ID"])


@pytest.mark.parametrize("cancer_types", ["CLL", "PRAD", ["CLL", "PRAD"]])
def test_cohort_only_matrix_drops_unmeasured_genes(cancer_types):
    """Narrowing to a cohort (no gene filter) must return only genes measured in
    that cohort — matching the from-reference pivot — not the full all-cohort
    gene union padded with NaN (#474 review, P2a)."""
    fast = cohort_expression_matrices(cancer_types)
    oracle = accessors._cohort_expression_matrices_from_reference(
        cancer_types, canonicalize_genes=True)
    _assert_matrices_equal(fast, oracle)
    # Every returned gene is measured in at least one selected cohort.
    cohort_cols = [c for c in fast.tpm.columns
                   if c not in ("Ensembl_Gene_ID", "Symbol")]
    assert fast.tpm[cohort_cols].notna().any(axis=1).all()


def test_full_matrix_keeps_entire_gene_union(tmp_path, monkeypatch):
    """With no cancer_types and no genes, the matrix is the full canonical matrix
    (no row pruning) — the narrowing prune must not fire on the unfiltered
    request."""
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    full = cohort_expression_matrices()
    # All three synthetic genes survive (TP53, ACTB, MALAT1), both cohorts.
    assert set(full.tpm["Ensembl_Gene_ID"]) == {TP53, ACTB, MALAT1}
    assert sorted(c for c in full.tpm.columns
                  if c not in ("Ensembl_Gene_ID", "Symbol")) == [COHORT_A, COHORT_B]


def test_cohort_only_matrix_excludes_single_cohort_gene(tmp_path, monkeypatch):
    """MALAT1 lives only in COHORT_A; a COHORT_B-only matrix must not carry it."""
    v = _fast_matrices(tmp_path, monkeypatch, cancer_types=COHORT_B)
    assert MALAT1 not in set(v.tpm["Ensembl_Gene_ID"])
    assert {TP53, ACTB} <= set(v.tpm["Ensembl_Gene_ID"])


# ---------- fallback / corruption robustness ----------

def test_missing_one_parquet_falls_back_to_rebuild(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "clean_tpm.parquet").unlink()  # incomplete artifact

    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    assert accessors._cohort_matrices_usable(root) is False
    v = cohort_expression_matrices(genes=["TP53"])      # must not raise
    assert "ENSG00000141510" in set(v.tpm["Ensembl_Gene_ID"])


def test_corrupt_parquet_falls_back_to_rebuild(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "tpm.parquet").write_bytes(b"not a parquet file")  # corrupt

    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    # Corrupt artifact must not raise — and must warn so the slow fallback is
    # observable rather than a silent performance cliff.
    with pytest.warns(RuntimeWarning, match="could not be read"):
        v = cohort_expression_matrices(genes=["TP53"])
    assert "ENSG00000141510" in set(v.tpm["Ensembl_Gene_ID"])


def test_corrupt_provenance_parquet_falls_back_to_rebuild(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "provenance.parquet").write_bytes(b"not a parquet file")  # corrupt

    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    with pytest.warns(RuntimeWarning, match="could not be read") as record:
        v = cohort_expression_matrices(genes=["TP53"])
    assert all(
        "Owner expression provenance metadata" not in str(w.message)
        for w in record
    )
    assert "ENSG00000141510" in set(v.tpm["Ensembl_Gene_ID"])


def test_schema_invalid_artifact_falls_back_to_rebuild(tmp_path, monkeypatch):
    import pandas as pd

    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    # Drop the id columns from tpm.parquet → schema-invalid.
    bad = pd.DataFrame({"AAA": [1.0], "BBB": [2.0]})
    bad.to_parquet(root / "tpm.parquet", index=False)

    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    with pytest.warns(RuntimeWarning, match="schema"):
        v = cohort_expression_matrices(genes=["TP53"])      # must not raise
    assert "ENSG00000141510" in set(v.tpm["Ensembl_Gene_ID"])


def test_noncanonical_metadata_rejected(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "metadata.json").write_text('{"canonical_gene_ids": false}\n')
    assert accessors._cohort_matrices_usable(root) is False


def test_stale_metadata_rejected_and_falls_back_to_rebuild(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "metadata.json").write_text(json.dumps({
        "artifact_type": COHORT_EXPRESSION_MATRICES_ARTIFACT_TYPE,
        "canonical_gene_ids": True,
        "schema_version": COHORT_EXPRESSION_MATRICES_SCHEMA_VERSION,
        "pirlygenes_data_version": "stale-data-version",
    }))

    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    monkeypatch.setattr(
        accessors,
        "_load_precomputed_cohort_matrices",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("stale precomputed artifact was read")
        ),
    )

    assert accessors._cohort_matrices_usable(root) is False
    rebuilt = cohort_expression_matrices(genes=["TP53"])
    assert rebuilt.tpm["Ensembl_Gene_ID"].tolist() == [TP53]


@pytest.mark.parametrize(
    ("field", "stale_value"),
    [
        ("package", "another-owner"),
        ("data_version", "stale-owner-data"),
    ],
)
def test_stale_owner_metadata_rejected(
    tmp_path,
    monkeypatch,
    field,
    stale_value,
):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    metadata = json.loads((root / "metadata.json").read_text())
    metadata["built_from"][field] = stale_value
    (root / "metadata.json").write_text(json.dumps(metadata))

    assert accessors._cohort_matrices_usable(root) is False


def test_owner_wheel_version_is_provenance_not_cache_compatibility(
    tmp_path,
    monkeypatch,
):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    metadata = json.loads((root / "metadata.json").read_text())
    metadata["built_from"]["package_version"] = "older-wheel-same-data"
    (root / "metadata.json").write_text(json.dumps(metadata))

    assert accessors._cohort_matrices_usable(root) is True


def test_unversioned_metadata_rejected(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "metadata.json").write_text('{"canonical_gene_ids": true}\n')
    assert accessors._cohort_matrices_usable(root) is False


def test_malformed_metadata_rejected(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "metadata.json").write_text("{ not valid json")
    assert accessors._cohort_matrices_usable(root) is False


def test_non_object_metadata_rejected(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "metadata.json").write_text("[]")
    assert accessors._cohort_matrices_usable(root) is False


def test_absent_metadata_rejected(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    (root / "metadata.json").unlink()
    assert accessors._cohort_matrices_usable(root) is False


# ---------- gene-filter edge cases (on the fast path) ----------

def _fast_matrices(tmp_path, monkeypatch, **kwargs):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    accessors._load_precomputed_cohort_matrices.cache_clear()
    return cohort_expression_matrices(**kwargs)


def test_empty_gene_list_yields_no_rows(tmp_path, monkeypatch):
    v = _fast_matrices(tmp_path, monkeypatch, genes=[])
    assert v.tpm.empty
    assert v.clean_tpm.empty
    assert v.clean_tpm_biological.empty


def test_unknown_gene_yields_no_rows(tmp_path, monkeypatch):
    v = _fast_matrices(tmp_path, monkeypatch, genes=["NOT_A_REAL_GENE_XYZ"])
    assert v.tpm.empty


def test_duplicate_and_whitespace_genes_dedupe(tmp_path, monkeypatch):
    v = _fast_matrices(tmp_path, monkeypatch, genes=["TP53", " tp53 ", "TP53"])
    assert v.tpm["Ensembl_Gene_ID"].tolist() == [TP53]


def test_gene_filter_drops_cohorts_with_no_data(tmp_path, monkeypatch):
    # MALAT1 only exists in COHORT_A, so selecting it must drop COHORT_B's column.
    v = _fast_matrices(tmp_path, monkeypatch, genes=["MALAT1"])
    cohort_cols = [c for c in v.tpm.columns if c not in ("Ensembl_Gene_ID", "Symbol")]
    assert cohort_cols == [COHORT_A]
    assert set(v.provenance["source_cohort"]) == {f"{COHORT_A}_SRC"}


# ---------- provenance / column hygiene ----------

def test_provenance_never_exposes_cancer_code(tmp_path, monkeypatch):
    v = _fast_matrices(tmp_path, monkeypatch)
    assert "cancer_code" not in v.provenance.columns
    assert list(v.provenance.columns) == [
        "source_cohort", "processing_pipeline", "n_samples"]


def test_canonicalize_collapses_symbol_drift_on_fast_path(tmp_path, monkeypatch):
    # COHORT_A carried TP53 under two symbols across versions; the baked artifact
    # must hold a single canonical row summing both (1.0 + 2.0 = 3.0).
    v = _fast_matrices(tmp_path, monkeypatch, cancer_types=COHORT_A, genes=["TP53"])
    assert v.tpm["Ensembl_Gene_ID"].tolist() == [TP53]
    assert v.tpm[COHORT_A].iloc[0] == 3.0


# ---------- caching / invalidation ----------

def test_rebuild_memoized_on_reference_identity(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: tmp_path / "absent")

    calls = {"n": 0}
    real = accessors._reference_long_from_summary_frame

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(accessors, "_reference_long_from_summary_frame", counting)
    accessors._SHARED_REFERENCE_DERIVATION_CACHE.clear()

    cohort_expression_matrices(genes=["TP53"])
    first = calls["n"]
    cohort_expression_matrices(genes=["ACTB"])          # same reference frame
    assert calls["n"] == first                       # rebuild served from memo


# ---------- canonicalize_genes=False opt-out ----------

def test_canonicalize_false_uses_reference_not_artifact(tmp_path, monkeypatch):
    fake = _synthetic_reference()
    root = tmp_path / "matrices"
    _write_artifact_from_rebuild(root, monkeypatch, fake)
    _install_fake_reference(monkeypatch, fake)
    monkeypatch.setattr(accessors, "_cohort_matrices_root", lambda: root)
    # The artifact must NOT be consulted for the non-canonical path.
    monkeypatch.setattr(
        accessors, "_shared_full_canonical_cohort_matrices",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("artifact used")),
    )
    v = cohort_expression_matrices(COHORT_A, genes=["TP53"], canonicalize_genes=False)
    assert TP53 in set(v.tpm["Ensembl_Gene_ID"])


def test_canonicalize_false_reuses_cached_cohort_positions(monkeypatch):
    """A narrow opt-out request must not rescan the full shared summary."""
    fake = _synthetic_reference()
    _install_fake_reference(monkeypatch, fake)
    expected_positions = {
        str(code): positions
        for code, positions in fake.groupby("cancer_code", sort=False).indices.items()
    }
    calls = []
    monkeypatch.setattr(
        accessors,
        "_reference_indices_by_code",
        lambda: calls.append(True) or expected_positions,
    )

    long = accessors._reference_long_from_summary_frame(
        fake,
        cancer_types=COHORT_A,
    )

    assert calls == [True]
    assert set(long["cancer_code"]) == {COHORT_A}


@pytest.mark.parametrize("canonical", [True, False])
def test_matrix_source_selection_precedes_gene_filtering(monkeypatch, tmp_path, canonical):
    import pandas as pd

    tp53 = "ENSG00000141510"
    egfr = "ENSG00000146648"
    alternative = {"source_cohort": "TREEHOUSE_POLYA_25_01"}
    selected = {"source_cohort": "UNC_NUTM1"}
    fake = pd.DataFrame([
        {**_fixture_row(tp53, "NUTM", "v1", 42.0), **alternative},
        {**_fixture_row(egfr, "NUTM", "v1", 8.0), **alternative},
        {**_fixture_row(tp53, "NUTM", "v1", 3.0), **selected},
    ])
    _install_fake_reference(monkeypatch, fake)
    _disable_precomputed_matrices(monkeypatch, tmp_path)
    matrix = cohort_expression_matrices("NUTM", canonicalize_genes=canonical)
    assert matrix.tpm["NUTM"].tolist() == [3.0]
    assert matrix.clean_tpm["NUTM"].tolist() == [3.0]
    assert matrix.provenance["source_cohort"].tolist() == ["UNC_NUTM1"]
    assert cohort_expression_matrices("NUTM", genes=[egfr], canonicalize_genes=canonical).tpm.empty
