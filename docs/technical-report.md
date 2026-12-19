# Cohort expression and cancer–testis antigen coverage

Pirlygenes 6.5.3 · 19 December 2026
OncoRef 1.67.29 · reference data 5.23.33

## Selecting an expression source

[OncoRef](https://github.com/pirl-unc/oncoref) owns the expression summaries
and per-sample matrices. Its registry lists 156 source and cancer code pairs
across 144 codes. Ten codes have multiple sources. The
[long expression view](reference-expression-parity.md) retains those studies
separately. Each column in `cohort_expression_matrices()` uses the selected
summary source for its cancer code in both normalization stages. Selection
precedes gene filtering so a second study cannot supply a missing value.

The NUTM column uses the three UNC tumors. The separate Treehouse sample
remains available in the long view. After gene identifier canonicalization,
all 77,268 NUTM values in each stage agreed with the corresponding UNC
summary within numerical tolerance.

## Counting panel hits

`pirlygenes plot patient-coverage` writes a sparse gene table and a cohort
coverage table. The latter keeps cohorts with zero observed hits. The
`panel_coverage` function counts a sample once if any measured gene clears
the threshold. A negative requires a valid cutoff and a complete panel.
Otherwise a sample without a hit is unresolved.

The denominator includes every sample in the cohort. The observed fraction
is the lower bound. Adding all unresolved samples to the numerator gives
the upper bound. This range describes missing data, not sampling uncertainty.
Per-gene percentages use the measured denominator for that gene.

## Interpreting the CTA landscape

The [cancer–testis antigen (CTA) analysis](../analyses/cta_patient_counts.py)
uses all samples and merges coding-sequence equivalents before computing
percentiles over each source's measured genes. It uses a strict threshold
for clean transcripts per million (TPM) and includes ties at percentile
cutoffs. Run `python analyses/cta_patient_counts.py --tables-only` to
regenerate counts, sample unions and the TMB source table.

For tumor mutational burden (TMB), `cta_tmb_sources.csv` records the assay,
statistic, source scope, citation and plot membership. Each primary point
requires a source-checked median for that code without inheritance. The
colorectal aggregate uses the [published 4.5 mutations per megabase](https://jgo.amegroups.org/article/view/21425/html).
We exclude the pooled sarcoma code because the cited series covers a subset.
A separate sensitivity plot includes proxy and nonmedian estimates. The
assays differ, and expression cohorts can overlap with their subtypes.
These exploratory plots do not apply a minimum sample count or establish
patient-level associations.

The December run included 10,799 distinct sample columns, 338 CTA groups
and 90 cohort views. Of these, 65 had eligible medians and 70 qualified
for the mixed sensitivity analysis. At the 95th percentile, seven cohorts
had zero observed hits. NUTM had three measured negatives. All samples
in the other six cohorts had incomplete panels, so their true fractions
could range from zero to 100%.
