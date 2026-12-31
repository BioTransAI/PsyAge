# PsyAge

**Psychosocial age reflects prior health and is associated with near-term mortality**

This repository accompanies the study of 60 responses to the first UK Biobank Mental Health Questionnaire (MHQ1). It contains a portable implementation of the analyses behind Figures 1–5, Extended Data Figures 1–4, Supplementary Tables 1–13 and Supplementary Data 1.

**The example model and every example record are synthetic.** The code can be run offline after installation. The repository contains no UK Biobank participant records or fitted study weights. An approved analysis requires access to the study inputs described in the [data guide](docs/inputs.md).

## Quick start

Use Linux on an x86-64 CPU. The scoring example needs Python only. The complete example also uses R and CPU PyTorch. No GPU is required. Run commands from the repository root.

### 1. Create the Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Score eight example questionnaires

```bash
mkdir -p outputs
python -m psyage.predict models/demo examples/responses.csv outputs/predictions.csv
```

Compare the output with [expected_predictions.csv](examples/expected_predictions.csv). The first example has one missing answer and a predicted age of approximately 68.856911 years. A typical run takes a few seconds. Supply original response codes. The script handles the two reversed items and checks that no row has more than six missing answers. It refuses to overwrite an existing output.

### 3. Run all analyses on synthetic inputs

Install PyTorch and the four R packages below. A working R installation with its recommended packages usually includes MASS, nnet and survival. The [environment notes](docs/environment.md) give the original and tested versions, system requirements and troubleshooting steps.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
Rscript -e 'p <- c("data.table","MASS","nnet","survival"); missing <- setdiff(p, rownames(installed.packages())); if(length(missing)) install.packages(missing, repos="https://cloud.r-project.org")'
python -m unittest tests.test_ages enrichment.test_enrichment
python run.py demo --out outputs/demo --jobs 3
```

The end-to-end example took about one minute on the test CPU with three workers. Choose a fresh output directory for a repeat run. A successful run writes `completed.json` and 13 CSV tables in `outputs/demo/tables/`. Other files include diagnostic results, cohort counts and locally trained example models. The CSV tables hold analytical results. The journal page layouts and illustrations are outside the scope of the code.

| Example check | Expected |
| --- | ---: |
| Eligible questionnaires out of 905 generated | 900 |
| Development and holdout | 720 and 180 |
| Questionnaire items and domains | 60 and 12 |
| Physiological, protein and NMR tests | 86, 2,923 and 251 |
| Enrichment tests in 18 artificial libraries | 72 |
| Molecular age models and common-sample comparisons | 17 and 19 |
| Objective outcomes from the parent screen | 70 of 175 |
| Pairs and model estimates | 22 and 44 |
| Brain MRI model fits | 2,610 |
| Candidate inpatient conditions and eligible synthetic conditions | 49 and 1 |
| Mortality estimates and joint or contrast tests | 36 and 24 |

The simulated effect sizes, event frequencies and prediction accuracy have no clinical interpretation. The demo keeps the study's age splits and multiplicity rules. It uses one inexpensive configuration per learner, shorter clock training and a separate artificial enrichment example. On synthetic data the lowest-error learner can differ from CatBoost. The demo still applies CatBoost to illustrate the paper's scoring procedure.

## What each analysis produces

| Manuscript location | Question | Implementation |
| --- | --- | --- |
| Fig. 1, Extended Data Fig. 1, Tables 1–3 | How well do the responses estimate age, and which items contribute most? | [Eligibility and coding](psyage/cohort.py), [learners](psyage/learners.py), [training and SHAP](psyage/train.py) |
| Fig. 2, Extended Data Fig. 2, Tables 4–6 | Which earlier measurements differ with subsequent psychosocial age acceleration? | [Single-marker models and cross-platform comparisons](measures/README.md) |
| Fig. 2d, Table 7, Supplementary Data 1 | Which annotations are over-represented among associated markers? | [Enrichment](enrichment/README.md) |
| Fig. 3, Extended Data Fig. 3, Table 8 | How do molecular ages at blood collection relate to later questionnaire age? | [Molecular clocks](clocks/README.md) |
| Fig. 4, Tables 9–10 | Do differences in later performance persist after adjustment for earlier values? | [Follow-up and paired models](measures/README.md) |
| Table 11 | Which subsequent brain measurements are associated with the age residual? | [Imaging](imaging/README.md) |
| Fig. 5, Extended Data Fig. 4, Tables 12–13 | How do earlier illness and follow-up time affect associations with hospital records and mortality? | [Clinical endpoints](clinical/README.md) |

## Reproduce the study in an approved environment

Prepare the harmonised inputs in [docs/inputs.md](docs/inputs.md). Individual-level access is controlled by [UK Biobank](https://www.ukbiobank.ac.uk/use-our-data/apply-for-access/). Keep inputs, analysis outputs, model parameters and participant-level predictions within the authorised environment pending disclosure review. The commands below assume the example directory layout.

```bash
python run.py search --data data --out outputs/study --jobs 4
python scripts/check_study.py outputs/study
python clocks/check.py outputs/study/clocks --reference
```

- **search** evaluates 100 distinct configurations for each of ten learners on the same five development folds. It uses pooled mean absolute error (MAE) to select a configuration. If the selected age model differs from the study configuration, the script saves the development results and stops before holdout evaluation. Inspect cohort eligibility, data release and software versions.
- **fixed** refits the ten [selected configurations](definitions/selected.json) and reproduces the holdout evaluation, item contributions, scoring and downstream analyses. Replace `search` with `fixed` and use a fresh output folder to skip the 1,000-configuration search. The 17 blood-based clocks still undergo full training.
- The [study checks](scripts/check_study.py) compare selected aggregate outputs against reported counts, estimates, directions and correction families. These checks do not alter results. A new release of the source data, withdrawals or numerical differences can change the estimates.

### Two distinct age estimates

The 121,998-person development fit was evaluated in 30,500 held-out participants. This model is the one used for item attribution. Its portable form contains a CatBoost file and a JSON file specifying the input order and development medians.

For the association analyses, all 152,498 participants received a prediction from one of ten refits that excluded their own fold. The code regresses these predictions on age at MHQ1 with an intercept. **PAA** denotes the residual in years. The standardised exposure uses the sample standard deviation of the entire scored cohort. Age is also included in the association models. A single saved development model cannot reproduce those out-of-fold residuals. See [model use](models/README.md).

## Synthetic data and research use

The [simulation code](psyage/synthetic.py) draws artificial birth months, visit dates, covariates and responses using fixed random seeds, with designed exclusions, age gradients and missing answers. The eight example rows are taken from this simulation and assigned labels SIM-001 through SIM-008. The [measurements](measures/synthetic.py), [molecular assays](clocks/run.py), [MRI visits](imaging/run.py), [events](clinical/demo.py) and [annotation tests](enrichment/run.py) are generated in their respective modules to exercise matching, transformations and statistical procedures.

No individual-level UK Biobank data were used to create the synthetic examples. None of the identifiers links to a study participant. No network request or transfer of research data is part of the pipeline. This software is intended for research.

## Citation and licence

Version 1.0.0. See [CITATION.cff](CITATION.cff) for machine-readable citation details and [LICENSE](LICENSE) for the MIT licence on the original code. Access to UK Biobank data, source annotations and third-party materials remains subject to their respective terms. See [provenance and software notes](docs/environment.md).
