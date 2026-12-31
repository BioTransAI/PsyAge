# Molecular age at blood collection

This module generates the results behind Fig. 3, Extended Data Fig. 3 and Supplementary Table 8. It fits 12 proteomic clocks and five NMR clocks in participants outside the entire PsyAge cohort. Their raw predictions, in years, enter separate regressions of subsequent psychosocial age acceleration (PAA).

## Run from the repository root

Install the project dependencies and PyTorch. The analysis used Python 3.11, scikit-learn 1.5.2 and PyTorch 2.8.0 on CPU. The following examples assume that the PsyAge scoring step has written the indicated cohort CSV. Substitute its actual location as needed.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python clocks/run.py outputs/demo/age/cohort.csv . outputs/demo/clocks --demo
python clocks/check.py outputs/demo/clocks
```

The demo ignores the middle argument. It creates independent synthetic training records and generates assay values in memory for a subset of the synthetic survey cohort. The simulation uses a fixed seed, synthetic age and synthetic PAA to exercise the main and matched regressions. No participant records, reference model weights or study effect sizes enter the simulation. Demo tuning uses eight protein penalties, two metabolic lasso splits and at most two neural network epochs. The resulting predictions test execution only. A small CPU run generally takes seconds.

For an authorized analysis, supply three input files and a full scored cohort. Keep the inputs and every generated file inside the approved computing environment.

```bash
python clocks/run.py outputs/study/age/cohort.csv data/blood outputs/study/clocks
python clocks/check.py outputs/study/clocks
```

The full run reads all 2,923 assays into memory. Allow at least 16 GB of available memory, with additional space for input parsing and model fitting. CPU training of the three neural networks on the complete cohort can take much longer than the demo. The optional `--device cuda` changes the training backend and may change the estimates.

## Input contract

Supply UTF-8 CSV files with one row per unique positive integer `eid`. Use blank cells for missing values. Matching is by ID and training order is ascending numeric ID. The cohort contains the full eligible scoring population, including people without blood data. Pass the unfiltered output from the scoring step to preserve training separation.

| File | Required columns in addition to `eid` |
| --- | --- |
| Scored cohort | `age`, `pred_age` (tenfold out-of-fold prediction), `paa` (years), `fold` (0–9), `draw_age`, `interval` (years from blood draw to MHQ1), `sample_ok`, `sex`, `ethnicity`, `town_index`, `education`, `income`, `employment`, `smoking`, `alcohol`, `bmi`, `physical_activity`, `region`, `phq9`, `gad7`, `neuroticism`, `self_health` |
| `training.csv` | All other eligible baseline candidates. Supply `withdrawn` (0 if retained), `sex` (31), `genetic_sex` (22001), `birth_year` (34), `birth_month` (52) and `base_date` (53, instance 0, YYYY-MM-DD). Any overlap with the scoring cohort raises an error. |
| `proteins.csv` | Baseline NPX for both populations. Use the 2,916 assays in [protein_panels.tsv](protein_panels.tsv) plus `pcolce`, `amy2b`, `ctss`, `cst1`, `npm1`, `glipr1` and `tacstd2`. Names are lowercased and dots and hyphens become underscores. Retain missing NPX values. |
| `metabolites.csv` | Released baseline concentrations for both populations. Use the 107 fields in [nmr_panels.tsv](nmr_panels.tsv) in the indicated units. Headers may be integers or prefixed by `f`, for example `f23460`. A wider file with all 251 measures is also accepted. |

Apply the current withdrawal list before preparing any study files. The training step checks the withdrawal flag, requires two nonmissing concordant sex codes (0 or 1), and computes baseline age in calendar months divided by 12. Participants need no MHQ1 record to enter training. Health status does not determine training eligibility.

## Fitting and assessment

- Protein assignments follow Supplementary Table 2 of [Oh et al., Nature Medicine (2025)](https://doi.org/10.1038/s41591-025-03798-1). The supplied mapping contains assay identifiers and organ assignments. The overall panel includes every reference assay, including those with a blank organ cell. Participants with more than 1,000 missing assays are excluded. After that exclusion, reference assays with at most 20% missingness across eligible participants enter the shared transform.
- The protein means, population standard deviations and KNN donors come from training participants. Distances use the mean squared standardized difference across jointly observed proteins. Each missing value uses the unweighted mean of the nearest donors observed for that assay, with the donor count set to the integer part of the square root of the training size. Each fivefold lasso search uses 100 penalties from 0.001 to 10. On the rising part of the normalized negative mean squared error curve, the point closest to 0.95 determines the final penalty.
- NMR assignments follow [the MULTI consortium, Nature Communications (2025)](https://doi.org/10.1038/s41467-025-59964-z). Complete measurements are required separately for each panel. Inputs use training-range scaling. Metabolic and hepatic lasso penalties are the geometric mean across 50 random 80% training subsets, each using the geometric mean of ten fold-specific MAE minimizers from 17 log-spaced penalties between 10⁻⁶ and 10². The endocrine, immune and digestive networks have 128 and 64 ReLU units, Adam with learning rate and weight decay of 0.0001, absolute error loss and batches of 64. Five folds with internal early stopping (30 epochs of patience, maximum 1,500 epochs) determine the median epoch count for refitting.
- Accuracy uses each clock's scored sample. Common-sample comparisons require all available clocks from one platform and the out-of-fold PsyAge estimate. Molecular ages are compared against age at blood collection and PsyAge against age at MHQ1. Association analyses additionally require `sample_ok=1` and a positive interval.
- Each regression includes one molecular age, core covariates, time to MHQ1 and the five-level factor formed by pairing consecutive scoring folds. The outcome is PAA in years. HC3 standard errors, Wald F tests and Bonferroni correction use a family of 17 clocks. Only main associations with unrounded adjusted P below 0.05 proceed to paired restricted and extended regressions. Both use the same complete cases. The extended model adds PHQ-9, GAD-7, neuroticism and categorical self-rated health.

## Output and checks

| Output | Interpretation |
| --- | --- |
| `T08.csv` | Combined table of performance, regressions and platform-specific comparisons. |
| `performance.csv` | Training, scored and analysis counts, MAE, Pearson correlation, R², RMSE and tuning details for all 17 clocks. |
| `associations.csv` | Regression estimates, intervals, standard errors, degrees of freedom and adjusted P values. |
| `common_sample.csv` | Thirteen protein-platform rows and six NMR-platform rows, each including PsyAge. |
| `protein_qc.csv` | Missing counts, denominator and eligibility for each assay. |
| `predictions.csv.gz` | Participant-level model predictions. Keep this file private. |
| `models/*.npz` | Seventeen parameter files with a source tag, ordered features, scales and learned parameters. No participant IDs, reference donors or predictions are stored in these files. |

The manuscript table has 17 main rows, 11 restricted rows, 11 extended rows and 19 common-sample rows. The exact counts depend on the input release and fitted models. Use `python clocks/check.py outputs/study/clocks --reference` to check the manuscript row counts, training and scoring samples, whole-proteome model size, qualifying panels and common-sample sizes of 13,598 and 80,293. Standard checks also test participant separation, the KNN donor restriction, multiplicity and model dimensions.

Each saved model is reloaded and its predictions checked during fitting. For standalone inference with **complete** feature records, use the normalized column names listed above. From the repository root, load a model as follows.

```python
from clocks.molecular_models import predict_saved

ages = predict_saved("outputs/demo/clocks/models/protein_Lung.npz", frame)
```

Here `frame` is a pandas DataFrame with complete input columns in NPX units. For missing protein measurements the original training reference is required for KNN, so the parameter files alone cannot reproduce that transformation. Keep models trained on controlled data private pending the applicable disclosure review.
