import pytest

import pirlygenes
from pirlygenes.gene_canonicalization import validate_canonical_gene_table


def test_cancer_type_gene_sets_returns_role_mapping_and_driver_helpers():
    prad_sets = pirlygenes.cancer_type_gene_sets("PRAD")
    assert isinstance(prad_sets, dict)
    assert "driver" in prad_sets
    assert "AR" in prad_sets["driver"].values()
    assert prad_sets == pirlygenes.cancer_type_gene_sets("prostate")

    skcm_drivers = pirlygenes.cancer_driver_gene_symbols("SKCM")
    assert "BRAF" in skcm_drivers or "TP53" in skcm_drivers
    assert len(skcm_drivers) == len(set(skcm_drivers))

    pan_drivers = pirlygenes.cancer_driver_gene_symbols()
    assert {"TP53", "AR", "BRCA1", "BRCA2"} <= set(pan_drivers)
    pan_ids = pirlygenes.cancer_driver_gene_ids()
    assert all(eid.startswith("ENSG") and "." not in eid for eid in pan_ids)


def test_gene_sets_public_accessors_and_immune_escape_panel():
    categories = pirlygenes.gene_set_categories()
    assert {
        "MHC1_presentation",
        "MHC2_presentation",
        "Interferon_response",
        "Immune_escape",
        "Oncogenes",
        "Tumor_suppressors",
        "DNA_repair",
    } <= set(categories)

    mhc1 = set(pirlygenes.gene_set_symbols("MHC1_presentation"))
    assert {"HLA-A", "HLA-B", "HLA-C", "B2M", "TAP1", "TAP2", "NLRC5"} <= mhc1

    mhc2 = set(pirlygenes.gene_set_symbols("MHC2_presentation"))
    assert {"CIITA", "CD74", "HLA-DRA", "HLA-DRB1", "HLA-DPA1", "HLA-DPB1"} <= mhc2

    immune_escape = set(pirlygenes.immune_escape_gene_symbols())
    assert {
        "HLA-A",
        "B2M",
        "TAP1",
        "NLRC5",
        "CIITA",
        "HLA-DRA",
        "JAK1",
        "JAK2",
        "STAT1",
        "IFNGR1",
        "IFNGR2",
        "CASP8",
        "SERPINB9",
        "APLNR",
    } <= immune_escape
    assert len(pirlygenes.immune_escape_gene_ids()) == len(immune_escape)

    # Every row in gene-sets.csv uses canonical unversioned Ensembl gene IDs
    report = validate_canonical_gene_table(
        pirlygenes.gene_sets_df(),
        context_cols=["Category"],
    )
    assert report.n_invalid_ids == 0

    with pytest.raises(ValueError, match="Unknown gene-set category"):
        pirlygenes.gene_sets_df("Not_A_Real_Category")


def test_normal_parenchyma_background_panels_and_canonical_ids():
    panels = pirlygenes.host_organ_background_panels()
    assert set(panels) == {
        "liver_hepatocyte",
        "lung_alveolar",
        "brain_cns",
        "pancreas_exocrine",
        "skeletal_muscle",
        "adipose",
    }

    # Adult liver hepatocyte panel excludes oncofetal AFP
    assert {"ALB", "APOB", "HP", "FGA", "FGB", "SERPINA1", "CYP3A4"} <= set(
        panels["liver_hepatocyte"]
    )
    assert "AFP" not in panels["liver_hepatocyte"]

    assert {"SFTPA1", "SFTPB", "SFTPC", "AGER"} <= set(panels["lung_alveolar"])
    assert {"MBP", "PLP1", "SNAP25", "GFAP", "AQP4"} <= set(panels["brain_cns"])
    assert {"PRSS1", "PNLIP", "CPA1", "AMY2A"} <= set(panels["pancreas_exocrine"])
    assert {"ACTA1", "MYH1", "CKM", "MB"} <= set(panels["skeletal_muscle"])
    assert {"ADIPOQ", "PLIN1", "FABP4", "LEP"} <= set(panels["adipose"])

    liver_syms = pirlygenes.normal_parenchyma_gene_symbols("liver_hepatocyte")
    assert liver_syms == panels["liver_hepatocyte"]
    liver_ids = pirlygenes.normal_parenchyma_gene_ids("liver_hepatocyte")
    assert len(liver_ids) == len(liver_syms)
    assert all(eid.startswith("ENSG") and "." not in eid for eid in liver_ids)

    report = validate_canonical_gene_table(
        pirlygenes.normal_parenchyma_markers_df(),
        context_cols=["Organ"],
    )
    assert report.n_invalid_ids == 0

    with pytest.raises(ValueError, match="Unknown host organ"):
        pirlygenes.normal_parenchyma_markers_df("spleen_nonexistent")
