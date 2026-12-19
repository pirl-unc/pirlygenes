"""Tests for pirlygenes.coverage (cohort-level patient coverage of a gene set).

Uses a synthetic per-sample matrix written to a tmp cache — never real
patient/clinical data.

The synthetic cohort uses **real** Ensembl gene ids / symbols (TP53, EGFR,
MYC) so the symbol→ENSG resolution path is exercised end-to-end: a gene-set
given as symbols is resolved to ENSGs, and the cohort matrix is matched on
ENSG only (symbols are never a join key)."""

import pandas as pd
import pytest

from pirlygenes import cohorts, coverage

# Real ENSGs so a symbol-only panel resolves through pyensembl and then matches
# the matrix on ENSG. TPM hand-chosen so coverage is deterministic at 25:
#   TP53 > 25 in s1, s2     (covers 2/4)
#   EGFR > 25 in s2, s3     (adds s3 -> 3/4)
#   MYC  > 25 in s1         (adds nothing new)
# greedy plateau = 3/4 = 75%.
_TP53 = "ENSG00000141510"
_EGFR = "ENSG00000146648"
_MYC = "ENSG00000136997"
_SYNTH = pd.DataFrame(
    {
        "Ensembl_Gene_ID": [_TP53, _EGFR, _MYC],
        "Symbol": ["TP53", "EGFR", "MYC"],
        "s1": [100.0, 1.0, 80.0],
        "s2": [60.0, 90.0, 2.0],
        "s3": [3.0, 40.0, 1.0],
        "s4": [0.0, 0.0, 0.0],
    }
)


@pytest.fixture
def synth_source(tmp_path, monkeypatch):
    """Expose one synthetic matrix through the owner-reader boundary."""
    cohort = cohorts.Cohort("SYNTH", "SYNTH", "synth")
    available = {"SYNTH": cohort}
    monkeypatch.setattr(
        cohorts,
        "available_cohorts",
        lambda source_id: available if source_id == "synth" else {},
    )
    monkeypatch.setattr(
        cohorts,
        "cohorts_for_source",
        lambda source_id: available if source_id == "synth" else {},
    )
    monkeypatch.setattr(cohorts, "all_available_cohorts", lambda: available)
    monkeypatch.setattr(
        cohorts,
        "read_per_sample",
        lambda requested: _SYNTH.copy(),
    )
    return tmp_path


def _symbol_csv(tmp_path):
    p = tmp_path / "panel.csv"
    p.write_text("Symbol\nTP53\nEGFR\nMYC\n")
    return p


def _ensg_csv(tmp_path):
    p = tmp_path / "panel_ensg.csv"
    p.write_text(f"Ensembl_Gene_ID\n{_TP53}\n{_EGFR}\n{_MYC}\n")
    return p


# --- resolve_gene_set ------------------------------------------------------

def test_resolve_named_panels():
    label, ensgs = coverage.resolve_gene_set("cta")
    assert label == "CTA" and len(ensgs) > 50
    assert all(str(e).startswith("ENSG") for e in ensgs)

    label, ensgs = coverage.resolve_gene_set("lineage:PRAD")
    assert label == "lineage:PRAD"
    assert ensgs and all(str(e).startswith("ENSG") for e in ensgs)

    label, ensgs = coverage.resolve_gene_set("lineage:SARC_MMNST")
    assert label == "lineage:SARC_MMNST"
    assert "ENSG00000185664" in ensgs  # PMEL: expected high
    assert "ENSG00000108946" not in ensgs  # PRKAR1A: contrastive low evidence


def test_resolve_csv_path_ensg(tmp_path):
    """An ENSG-column CSV resolves to exactly those (unversioned) ids."""
    label, ensgs = coverage.resolve_gene_set(str(_ensg_csv(tmp_path)))
    assert ensgs == {_TP53, _EGFR, _MYC}


def test_resolve_csv_path_symbols(tmp_path):
    """A symbol-column CSV resolves each symbol to its ENSG (lookup only)."""
    label, ensgs = coverage.resolve_gene_set(str(_symbol_csv(tmp_path)))
    assert ensgs == {_TP53, _EGFR, _MYC}


@pytest.mark.parametrize("text,expected", [
    (f"{_TP53}\n{_EGFR}\n", {_TP53, _EGFR}),
    (f"{_TP53}\n", {_TP53}),
    ("TP53\nEGFR\n", {_TP53, _EGFR}),
    ("Symbol\nTP53\nEGFR\n", {_TP53, _EGFR}),
    ("", set()),
])
def test_plain_gene_lists_preserve_first_record(tmp_path, text, expected):
    path = tmp_path / "panel.txt"
    path.write_text(text)
    assert coverage.resolve_gene_set(str(path))[1] == expected


def test_gene_panel_tsv_with_identifiers_and_symbols(tmp_path):
    path = tmp_path / "panel.tsv"
    path.write_text(f"Ensembl_Gene_ID\tSymbol\n{_TP53}.5\tTP53\n{_EGFR}\tEGFR\n")
    assert coverage.resolve_gene_set(str(path))[1] == {_TP53, _EGFR}


def test_patient_percentages_exclude_missing_measurements(synth_source, tmp_path, monkeypatch):
    matrix = _SYNTH.copy()
    matrix.loc[matrix.Ensembl_Gene_ID.eq(_TP53), "s4"] = float("nan")
    monkeypatch.setattr(cohorts, "read_per_sample", lambda cohort: matrix.copy())
    counts = coverage.patient_coverage(str(_ensg_csv(tmp_path)), source_id="synth",
                                       thresholds=(25,), threshold_mode="tpm")
    row = counts.set_index("Ensembl_Gene_ID").loc[_TP53]
    assert row.n_samples == 4
    assert row.n_available == 3
    assert row.n_gt25 == 2
    assert row.pct_gt25 == pytest.approx(66.67)


def test_resolve_unknown_raises():
    with pytest.raises(ValueError):
        coverage.resolve_gene_set("definitely-not-a-panel")


# --- matrix + greedy + counts ----------------------------------------------

def test_cohort_matrix_filters_to_panel(synth_source):
    cohort = cohorts.cohorts_for_source("synth")["SYNTH"]
    mat = coverage.cohort_matrix(cohort, ensgs={_TP53, _EGFR})
    assert set(mat.index) == {_TP53, _EGFR}  # ENSG-indexed
    assert mat.shape == (2, 4)
    # symbol display map carried in attrs, never used as a join key
    assert mat.attrs["symbols"][_TP53] == "TP53"


def test_greedy_coverage_plateau(synth_source):
    cohort = cohorts.cohorts_for_source("synth")["SYNTH"]
    mat = coverage.cohort_matrix(cohort, ensgs={_TP53, _EGFR, _MYC})
    order, cum, n = coverage.greedy_coverage(mat, threshold=25)
    assert n == 4
    assert cum[-1] == pytest.approx(0.75)  # 3 of 4 patients
    assert mat.index[order[0]] == _TP53  # most-covering gene first


def test_patient_coverage_counts(synth_source, tmp_path):
    df = coverage.patient_coverage(str(_symbol_csv(tmp_path)), source_id="synth",
                                   thresholds=(25,), threshold_mode="tpm")
    a = df[df.Ensembl_Gene_ID == _TP53].iloc[0]
    assert a.n_samples == 4 and a.n_gt25 == 2 and a.pct_gt25 == 50.0
    assert a.Symbol == "TP53"  # symbol carried for display
    assert a.threshold_mode == "tpm"
    assert a.source_cohort == "synth"
    assert a.source_scale_class == "unknown"
    # MYC is >25 in one sample, so it is retained (any_hit), not dropped.
    assert _MYC in set(df.Ensembl_Gene_ID)


def test_auto_uses_percentile_when_source_comparability_is_unknown(
    synth_source, tmp_path,
):
    df = coverage.patient_coverage(
        str(_symbol_csv(tmp_path)),
        source_id="synth",
        thresholds=(90,),
    )
    assert df.attrs["threshold_mode"] == "percentile"
    assert set(df["threshold_mode"]) == {"percentile"}
    assert "n_p90" in df and "n_gt90" not in df
    by_gene = df.set_index("Ensembl_Gene_ID")
    assert by_gene.loc[_TP53, "n_p90"] == 1
    assert by_gene.loc[_EGFR, "n_p90"] == 2
    assert _MYC not in by_gene.index


def test_auto_uses_tpm_for_owner_marked_comparable_source(
    synth_source, tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        coverage,
        "_coverage_source_metadata",
        lambda available: {
            "SYNTH": {
                "source_cohort": "SYNTH_SOURCE",
                "source_type": "synthetic-rnaseq",
                "source_scale_class": "linear_rnaseq_tpm",
                "linear_tpm_comparable": True,
                "normalization": "tpm_clean",
            }
        },
    )
    df = coverage.patient_coverage(
        str(_symbol_csv(tmp_path)),
        source_id="synth",
        thresholds=(25,),
    )
    assert df.attrs["threshold_mode"] == "tpm"
    assert "n_gt25" in df


def test_explicit_tpm_rejects_owner_marked_proxy(
    synth_source, tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        coverage,
        "_coverage_source_metadata",
        lambda available: {
            "SYNTH": {
                "source_cohort": "SYNTH_PROXY",
                "source_type": "microarray",
                "source_scale_class": "microarray_tpm_proxy",
                "linear_tpm_comparable": False,
                "normalization": "tpm_clean",
            }
        },
    )
    with pytest.raises(ValueError, match="use threshold_mode='percentile'"):
        coverage.patient_coverage(
            str(_symbol_csv(tmp_path)),
            source_id="synth",
            thresholds=(25,),
            threshold_mode="tpm",
        )


def test_owner_scale_metadata_drives_auto_mode():
    selected = {
        "ACC": cohorts.Cohort("ACC", "ACC", "treehouse-polya-25-01"),
        "MTC": cohorts.Cohort("MTC", "MTC", "gse32662-mtc"),
    }
    metadata = coverage._coverage_source_metadata(selected)
    assert metadata["ACC"]["source_scale_class"] == "linear_rnaseq_tpm"
    assert metadata["ACC"]["linear_tpm_comparable"] is True
    assert metadata["MTC"]["source_scale_class"] == "microarray_tpm_proxy"
    assert metadata["MTC"]["linear_tpm_comparable"] is False
    assert coverage._resolve_threshold_mode("auto", metadata) == "percentile"


@pytest.mark.parametrize("value", [0, 101, 95.5])
def test_percentile_threshold_validation(value):
    with pytest.raises(ValueError):
        coverage.Threshold("percentile", value)


# --- CLI dispatch ----------------------------------------------------------

def test_cli_patient_coverage(synth_source, tmp_path):
    from pirlygenes.cli import main as cli_main
    out = tmp_path / "out"
    rc = cli_main([
        "plot", "patient-coverage", "--gene-set", str(_symbol_csv(tmp_path)),
        "--source", "synth", "--threshold-mode", "tpm",
        "--threshold", "25", "--out", str(out),
    ])
    assert rc == 0
    assert (out / "panel_csv_patient_counts.csv").exists()
    assert (out / "panel_csv_stacked_coverage_t25.png").exists()


def test_cli_patient_coverage_percentile(synth_source, tmp_path):
    from pirlygenes.cli import main as cli_main
    out = tmp_path / "out"
    rc = cli_main([
        "plot", "patient-coverage", "--gene-set", str(_symbol_csv(tmp_path)),
        "--source", "synth", "--threshold-mode", "percentile",
        "--threshold", "90", "--out", str(out),
    ])
    assert rc == 0
    assert (out / "panel_csv_stacked_coverage_p90.png").exists()


def test_render_loads_each_cohort_once(
    synth_source, tmp_path, monkeypatch,
):
    original = coverage.cohort_matrix
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0].code)
        return original(*args, **kwargs)

    monkeypatch.setattr(coverage, "cohort_matrix", counted)
    coverage.render(
        str(_symbol_csv(tmp_path)),
        source_id="synth",
        threshold_mode="tpm",
        threshold=25,
        out_dir=tmp_path / "out",
    )
    assert calls == ["SYNTH"]


def test_cli_bad_gene_set_returns_2(tmp_path):
    from pirlygenes.cli import main as cli_main
    rc = cli_main([
        "plot", "patient-coverage", "--gene-set", "nope", "--out", str(tmp_path),
    ])
    assert rc == 2


def test_cli_plot_no_action_returns_2():
    from pirlygenes.cli import main as cli_main
    assert cli_main(["plot"]) == 2


@pytest.mark.parametrize("absent, unknown", [(False, 0), (True, 4)])
def test_render_preserves_measured_zero_and_unresolved_panels(synth_source, tmp_path, absent, unknown):
    panel = _ensg_csv(tmp_path)
    if absent:
        panel.write_text(panel.read_text() + "ENSG00000185686\n")
    result = coverage.render(
        str(panel), source_id="synth", threshold_mode="tpm",
        threshold=100, thresholds=(100,), out_dir=tmp_path / "out",
    )
    assert result["counts"].empty
    assert result["n_cohorts"] == 1
    paths = result["paths"]
    assert {"stacked_bar", "coverage_curves", "coverage_csv"} <= paths.keys()
    summary = pd.read_csv(paths["coverage_csv"]).iloc[0]
    assert summary.cancer_code == "SYNTH"
    assert summary.n_samples == 4
    assert summary.n_hit == summary.observed_pct == 0
    assert summary.n_unknown == unknown
    assert summary.upper_pct == 100 * unknown / 4


def test_panel_coverage_uses_sample_cutoffs_and_positive_evidence():
    from pirlygenes import panel_coverage

    panel = [[25, 25, 25, 25], [float("nan"), 0, float("nan"), 0]]
    result = panel_coverage(panel, [25, 26, 26, float("inf")], inclusive=True)
    assert (result.n_hit, result.n_unknown, result.n_samples) == (1, 2, 4)
    assert result.observed_pct == 25 and result.upper_pct == 75
    with pytest.raises(ValueError, match="sample-aligned"):
        panel_coverage(panel, [25])
