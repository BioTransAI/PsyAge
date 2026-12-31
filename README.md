# PsyAge

*Psychosocial age reflects prior health and is associated with near-term mortality*

[Study design](#study-design) · [Analysis guide](#analysis-guide) · [Scoring example](#scoring-example) · [Full example](#full-example) · [Study reproduction](#study-reproduction) · [Citation](#citation)

**PsyAge estimates chronological age from 60 questionnaire responses** about mental health, life experiences, behaviour and well-being. We developed it in 152,498 UK Biobank participants who completed the first online Mental Health Questionnaire (MHQ1).

Among people of the same age, those with older psychosocial profiles had older proteomic and metabolic ages in blood collected about 7.6 years earlier. They also had lower lung function at follow-up, even after accounting for earlier lung function. The association with mortality was strongest in the first two years after MHQ1 and weakened substantially after adjustment for a single question about previous life-threatening illness.

> **Try PsyAge without UK Biobank access.** [Score eight simulated questionnaires](#scoring-example) in Python or [run the full analysis example](#full-example) with Python and R. All example records and the bundled CatBoost model come from simulations. The performance estimates in the next section refer to the UK Biobank study.

## Study design

The questionnaire provides a common time point for comparing health measurements made years apart. Only questionnaire responses enter the PsyAge model.

| Before MHQ1 | At MHQ1 | After MHQ1 |
| --- | --- | --- |
| Physiological measurements, plasma proteins and metabolites | 60 responses across 12 domains, with age at questionnaire completion as the training target | Repeat physical and cognitive assessments, brain MRI, hospital admissions and deaths |
| [Individual markers](measures/README.md) · [Molecular ages](clocks/README.md) | [Questionnaire items](definitions/items.csv) · [Age estimation](psyage/train.py) | [Paired assessments](measures/README.md) · [MRI](imaging/README.md) · [Clinical outcomes](clinical/README.md) |

### Age prediction

We compared ten algorithms using the same five development folds and evaluated 100 configurations per algorithm. CatBoost had the lowest pooled mean absolute error (MAE). We refitted the selected model on the development set, evaluated it in the holdout set and used TreeSHAP to estimate the contribution of each response.

| CatBoost evaluation | Participants | MAE (years) | Pearson’s *r* |
| --- | ---: | ---: | ---: |
| Development, fivefold cross-validation | 121,998 | 5.61 | 0.466 |
| Held-out evaluation | 30,500 | 5.62 | 0.463 |

### Psychosocial age acceleration

For the association analyses, we kept the selected settings and divided the full cohort into ten new folds. Each participant received a prediction from a model fitted without their fold. We regressed these predictions on chronological age at MHQ1.

**Psychosocial age acceleration (PAA)** is the difference, in years, between a person's predicted age and the fitted mean prediction for people of that chronological age. Positive values indicate an older profile than expected for age. The association models also adjust for chronological age.

<details>
<summary><strong>Worked example</strong> · How a 71-year-old can have a predicted age of 67.82 and positive PAA</summary>

In the [full simulation](#full-example), record `345` has a chronological age of 71 years. The model predicts 67.82 years. The fitted mean prediction at age 71 is 65.59 years, so PAA is **67.82 − 65.59 = +2.23 years**. The predicted age is lower than 71 but higher than the average prediction for someone aged 71.

To inspect this calculation, run the full example and read the row with `eid = 345` in `outputs/demo/age/cohort.csv`. The columns `age`, `pred_age`, `paa` and `paa_z` give chronological age, out-of-fold prediction, the residual in years and the standardised residual. The fitted intercept and slope are in `outputs/demo/age/calibration.json`.

</details>

## Analysis guide

Each row links the manuscript to the relevant code or module guide. The outputs in `tables/` correspond to Supplementary Tables 1–13. They contain analysis results in CSV format. Final figure layouts are outside the scope of this repository.

| Manuscript | Analyses and code | Output |
| --- | --- | --- |
| Fig. 1 · Extended Data Fig. 1 | [Cohort selection and response coding](psyage/cohort.py), [model comparison](psyage/learners.py), [holdout evaluation, SHAP and PAA](psyage/train.py) | T01–T03 |
| Fig. 2 · Extended Data Fig. 2 | [Earlier measurements](measures/README.md) covering 86 physiological and biochemical traits, 2,923 protein assays and 251 NMR measures | T04–T06 |
| Fig. 2d · Supplementary Data 1 | [Functional enrichment](enrichment/README.md) of associated proteins and metabolites, with assay-specific reference sets | T07 |
| Fig. 3 · Extended Data Fig. 3 | [12 proteomic and 5 metabolic clocks](clocks/README.md) trained in participants outside the PsyAge cohort | T08 |
| Fig. 4 | [Later cognitive and physical function](measures/README.md), including 22 paired outcomes with and without adjustment for earlier measurements | T09–T10 |
| Supplementary Table 11 | [Brain MRI](imaging/README.md) covering 870 imaging measures after MHQ1 | T11 |
| Fig. 5a,b · Extended Data Fig. 4 | [First inpatient records](clinical/hospital.R) and comparisons of prior hospital diagnoses with self-reported illness | T12 |
| Fig. 5c,d · Extended Data Fig. 4 | [All-cause mortality](clinical/mortality.R) during days 1–730 and later follow-up, with a separate landmark analysis | T13 |

## Scoring example

Use a Linux x86-64 environment with Python 3.11. No GPU, R installation or UK Biobank account is needed for this example. Clone the repository or open an extracted copy of the source archive.

```bash
git clone https://github.com/BioTransAI/UKB-PsyAge.git
cd UKB-PsyAge
```

Create a Python environment in the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. Scoring takes a few seconds after installation.

```bash
mkdir -p outputs
python -m psyage.predict models/demo examples/responses.csv outputs/predictions.csv
```

The first two rows should match these [expected predictions](examples/expected_predictions.csv) to six decimal places.

| eid | psyage_years | imputed | source |
| --- | ---: | ---: | --- |
| SIM-001 | 68.856911 | 1 | synthetic demonstration |
| SIM-002 | 56.192638 | 0 | synthetic demonstration |

`imputed` counts missing answers filled with training medians. This command returns a predicted age. Estimating PAA requires the cohort-level procedure described [above](#psychosocial-age-acceleration).

<details>
<summary><strong>Input format, missing answers and model files</strong></summary>

- [responses.csv](examples/responses.csv) contains a unique row identifier (`eid`) and all 60 fields in the [item dictionary](definitions/items.csv). Supply the original response codes. Leave missing answers blank.
- The [scoring code](psyage/predict.py) validates responses and [reverses](psyage/cohort.py) the two happiness items (20458 and 20459). A record may have up to six missing answers. The command stops if any record exceeds this limit or if the output file already exists.
- The [example model](models/demo/age.cbm) contains six trees fitted to 720 simulated records. Its [specification](models/demo/spec.json) gives the field order, imputation medians and file checksums. Use this model to test the software. Its predictions have no clinical interpretation.
- The [study settings](definitions/selected.json) include the 749-tree CatBoost configuration selected in development. Fitted study weights are excluded. See the [model guide](models/README.md) for saving and applying a locally fitted model.

</details>

## Full example

Continue in the same Python environment. The complete example also requires R, four R packages and CPU PyTorch. With R installed and `Rscript` on your path, the commands below install missing packages, run six tests and start the simulation. See [software versions and system requirements](docs/environment.md).

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
Rscript -e '
  pkgs <- c("data.table", "MASS", "nnet", "survival")
  missing <- setdiff(pkgs, rownames(installed.packages()))
  if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")
'
python -m unittest tests.test_ages enrichment.test_enrichment
python run.py demo --out outputs/demo --jobs 3
```

The run takes about one minute on the test CPU. It generates 905 artificial records, retains 900 after eligibility checks and splits them into 720 development and 180 holdout records. The example uses one configuration per algorithm, shorter molecular clock training and artificial annotation sets. The demonstration uses CatBoost for scoring even if another algorithm performs better on the simulated data.

| Look in `outputs/demo/` | What to check |
| --- | --- |
| `completed.json` | Run mode, Python version and elapsed time for each stage |
| `age/T03.csv` | Development and holdout performance for all ten algorithms |
| `age/cohort.csv` | Tenfold predictions and PAA for the 900 simulated participants |
| `tables/T01.csv` through `tables/T13.csv` | The 13 analysis tables |
| `clinical/mortality_effects.csv` | Early, later and landmark estimates under each adjustment set |

For a repeat run, choose a new output directory. The [pipeline](run.py) leaves previous runs intact.

## Study reproduction

Analysing participant records requires [approved UK Biobank access](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/). Prepare the harmonised survey, biomarker, imaging and linkage files according to the [input guide](docs/inputs.md). The [enrichment module](enrichment/README.md) reads only the mapping and annotation columns from Supplementary Data 1.

Choose one of the two modes in the approved analysis environment. The paths below are examples.

```bash
# Repeat the full development search and subsequent analyses
python run.py search --data data --out outputs/study --jobs 4

# Alternatively, refit the ten selected configurations and run the subsequent analyses
python run.py fixed --data data --out outputs/refit --jobs 4
```

In `search` mode, a different winning configuration stops the run before holdout evaluation. Review the input release, cohort selection and software versions if this occurs. Both modes generate new tenfold PsyAge predictions and fit all 17 molecular clocks. Keep the data, fitted models and participant-level outputs in the approved research environment.

<details>
<summary><strong>Check the research results against the manuscript</strong></summary>

Run these checks on the research output. For a fixed-configuration run, substitute `outputs/refit` for `outputs/study`.

```bash
python scripts/check_study.py outputs/study
python clocks/check.py outputs/study/clocks --reference
```

The checks compare cohort counts, model performance, effect estimates and multiple-testing corrections with the study summaries. The clock checks also inspect the dimensions and provenance of the locally fitted models. Neither command changes the estimates. Data releases and participant withdrawals can affect agreement.

</details>

## Data and model availability

The repository contains no UK Biobank participant records, individual predictions from the study or models fitted to participant data. It includes the study field definitions, model configurations and selected aggregate values used for [reproduction checks](scripts/check_study.py).

The [questionnaire generator](psyage/synthetic.py) uses fixed random seeds to simulate birth months, assessment dates and responses with age-related differences, skipped questions and missing values. The [measurement](measures/synthetic.py), [blood](clocks/run.py), [imaging](imaging/run.py), [clinical](clinical/demo.py) and [enrichment](enrichment/run.py) modules generate their own synthetic inputs. No individual-level UK Biobank data were used to generate the examples.

## Citation

**PsyAge contributors.** *PsyAge analysis code*. Version 1.0.0. [BioTransAI/UKB-PsyAge](https://github.com/BioTransAI/UKB-PsyAge).

See [CITATION.cff](CITATION.cff) for citation metadata. When reporting an analysis, include the commit identifier used. The [MIT licence](LICENSE) covers the original code. Data and third-party annotations remain subject to their respective terms.

For software questions, [open an issue](https://github.com/BioTransAI/UKB-PsyAge/issues) with the command, software versions and a reproducible example using synthetic records.
