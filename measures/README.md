# Measurements before and after MHQ1

Run from the repository root. Use one output directory per run.

```bash
python measures/run.py outputs/demo/age/cohort.csv - outputs/marker_example --demo --parent --jobs 3
python measures/run.py outputs/study/age/cohort.csv data outputs/marker_study --parent --jobs 4
```

The first command generates an independent synthetic example. The second requires approved inputs. Both analyse 86 physiological and biochemical measures, 2,923 measured protein assays and 251 NMR measures. The full driver uses `--parent` to reconstruct the original 175-outcome screen. Only the 70 objective outcomes enter Table 9. Omitting the flag computes those 70 directly with the original 175-test adjustment.

## Measurements and matching

[measurements.csv](../definitions/measurements.csv) defines the estimand, visit dates and reporting scope for each measurement. [measurement_columns.csv](../definitions/measurement_columns.csv) lists the corresponding wide measurement fields, named `fFIELD_INSTANCE_ARRAY`. Include rows marked `study_slot=True`. The original field 22409 was available at visit 2 only. The 105 parent-only outcomes require the additional columns marked `parent only`. Dates use ISO format. Other fields contain numeric values, except that any recorded urine range flag excludes that result. The cohort supplies recorded sex, the date of MHQ1, baseline date and sample eligibility. Baseline assays come from the two blood files in the [data guide](../docs/inputs.md).

[traits.py](traits.py) implements field-level recoding and eligibility. It uses clinical chemistry reportability codes, sampling month for vitamin D, creatinine for other urinary markers, sex-specific standardisation for three hormones, and natural log of one plus the measurement for five markers. It selects the earliest eligible subsequent visit per outcome. Spirometry manoeuvres are paired with the quality code in the same visit and array slot. The maximum positive value among accepted attempts is used separately for FEV₁ and FVC. Later volumes in Tables 9 and 10 are expressed in mL. The FEV₁/FVC ratio remains dimensionless.

## Statistical models

[fit.R](fit.R) uses [regression.R](regression.R) to fit ordinary least squares models with HC3 standard errors, pointwise 95% intervals and Wald F tests. Earlier measurements are standardised within each model's sample and PAA in years is the outcome. Each model adjusts for age at measurement, the interval and the remaining core and measurement-specific covariates. Single-marker models use observed measurements. The protein clock's KNN imputation is separate.

Subsequent performance models use one full-cohort standard deviation of PAA as the exposure and adjust for age at MHQ1 and time to measurement. Four repeated online tests additionally adjust for earlier performance and its interval to MHQ1. Prospective memory uses a proportional odds model with higher categories indicating greater difficulty. `OR` and its interval are exponentiated. Its standard error is on the log-odds scale.

Sensitivity models compare restricted and extended adjustments on the same complete cases. The extended model adds PHQ-9, GAD-7, neuroticism and categorical self-rated health. Earlier measures enter these comparisons if they pass their primary threshold. The 70-test threshold identifies follow-up outcomes for refitting. Interpretation retains the original 175 tests.

## Output map

| File | Contents |
| --- | --- |
| `T04.csv`, `T05.csv`, `T06.csv` | Main, restricted and extended estimates. A failed HC3 fit remains in the denominator with its reason. |
| `physical.csv`, `protein.csv`, `nmr.csv` | Primary models. The latter two supply the enrichment analysis. |
| `platform_pairs.csv` | Nine routine biochemistry and NMR pairs with assay-specific samples and transformations |
| `subclasses.csv` | Fourteen lipoprotein subclasses with seven concentrations and five relative measures each |
| `parent_screen_qc.csv` | Status and eligibility of the 175 initial outcomes when the parent screen runs |
| `T09.csv` | Seventy objective outcomes with both corrections. `p_bonf` uses 175 and `p_bonf_70` uses 70. |
| `T10.csv` | Twenty-two pairs, each with and without the earlier measurement on identical participants. Both models include both intervals and subsequent height where indicated. Each specification uses 22 tests. |
| `counts.csv` | Number of tests, valid estimates, main hits, positive hits and hits retained across all three specifications |

`beta_std` uses the standard deviations of the exposure and outcome in the model sample. `beta_outcome_sd` divides the coefficient by the outcome standard deviation, preserving the full-cohort PAA unit for Fig. 4c. Matching adjusts for earlier levels and does not directly estimate individual rates of change.
