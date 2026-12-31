# Software and provenance

## Environment

The example was tested on x86-64 Linux using Python 3.11.18, R 4.5.0, data.table 1.17.0, MASS 7.3-65, nnet 7.3-20, survival 3.8-3 and CPU PyTorch 2.8.0. The manuscript used R 4.2.3 and survival 3.7-0 for mortality. The pinned age-model libraries reproduce the recorded training environment, including NumPy 1.26.4, pandas 2.2.3, SciPy 1.14.1, scikit-learn 1.5.2, PyArrow 18.1.0, CatBoost 1.2.8, LightGBM 4.6.0 and xgboost-cpu 3.2.0. Other supporting package versions reflect the tested distribution. See [requirements.txt](../requirements.txt).

Allow approximately 5–15 minutes for installation with a broadband connection and available binary packages. Time depends on PyTorch download speed and whether R packages need compilation. For the demo, 4 GB of available memory, 3 GB free disk space for the environment and ordinary CPU storage are practical starting points. Full cohort analysis requires substantially more resources. Plan for at least 16 GB free RAM for blood-based modelling, additional memory for other jobs and several GB of protected local temporary storage. The example fit time is not an estimate for full analysis.

On Debian or Ubuntu with Python 3.11 and venv already available, common system dependencies include Git, libgomp1, r-base-core, r-cran-data.table, r-cran-mass, r-cran-nnet and r-cran-survival. Follow the [installation commands](../README.md) from the repository root. Use one installation of XGBoost. If R is outside the shell search path, set `RSCRIPT` to the Rscript executable before running the driver. For resource limits reduce `--jobs` to one. The example uses one thread for age estimators. Research fits use four as in the development search.

## Computational protocol

| Stage | Rule |
| --- | --- |
| Initial split | Sort by numeric participant key, stratify jointly by sex and five-year age band, reserve the first of five shuffled folds. Seed 20261219. |
| Development | Assign five new folds among development participants. Seed 20261220. Select by pooled MAE. Each training subset supplies its own item medians. |
| Prediction and explanation | Refit each selected estimator on development participants. Evaluate on holdout once. Compute native TreeSHAP contributions for CatBoost and verify that the baseline plus all contributions recovers each prediction. |
| Whole-cohort scoring | Ten new stratified folds, seed 20261221. Estimate the age calibration and sample standard deviation from the resulting out-of-fold scores. |
| Inference | Pointwise 95% intervals. Use unrounded P values for Bonferroni thresholds. Each module records its denominator and retains unestimable primary tests where applicable. |

The portable implementation preserves the study field order, parameter draws, seeds, model definitions, outcome catalogues and correction families. It replaces site-specific ingestion, job scheduling and caches with documented inputs and a sequential driver. Fivefold model evaluation in search mode requires 5,000 fits. Fixed mode avoids that search. Neither mode tunes on the holdout.

## Validation and attribution

The software was exercised with synthetic records. The candidate generation routine was checked against all 1,000 archived parameter draws. Enrichment was recalculated from the marker-level summary statistics and fixed annotation columns and matched the 11,221 study tests. The optional study verifier was tested on the archived aggregate results in the new schema. These checks do not constitute a participant-level rerun.

The [assessment definitions](../definitions/) identify UK Biobank fields. See the [UK Biobank Showcase](https://biobank.ndph.ox.ac.uk/showcase/). The [molecular-age documentation](../clocks/README.md) cites the protein and metabolic panels. The [clinical documentation](../clinical/README.md) cites the ADMISSION definitions. [Enrichment sources](../enrichment/README.md) are listed by platform. The code licence does not grant access to controlled data or replace third-party terms.

A manual GitHub Actions workflow runs only the synthetic example. It needs no research credentials and uploads no analysis artifacts. Before posting, follow [UK Biobank guidance for repositories](https://community.ukbiobank.ac.uk/hc/en-gb/articles/28027475352221-Policy-for-use-of-third-party-code-sharing-repositories). For journal submission, archive a versioned release and cite its persistent identifier following the [Nature Portfolio code guidance](https://www.nature.com/documents/GuidelinesCodePublication.pdf).
