# Input guide for an approved analysis

All paths below are examples relative to the directory passed to `--data`. The public procedure starts from harmonised extracts. Source file names, export jobs and local storage layouts vary. Arrange the fields by identifier using the conventions below. The software neither connects to UK Biobank nor requires a specific directory structure outside the input directory.

## Files

| Relative path | Rows | Column definitions |
| --- | --- | --- |
| `survey.csv` | Source population, one record per key | Survey and harmonised core covariates below |
| `measurements.parquet` | At least the eligible MHQ1 cohort | [Field, instance and array catalogue](../definitions/measurement_columns.csv) |
| `blood/proteins.csv` | Assayed participants in both populations | Baseline NPX with [2,923 assay names](../definitions/protein.csv) |
| `blood/metabolites.csv` | Assayed participants in both populations | [All 251 NMR measures](../definitions/nmr.csv), named `f20280`, `f20281`, `f23400` and so forth |
| `blood/training.csv` | Baseline candidates outside the full scored population | [Training eligibility and panel definitions](../clocks/README.md) |
| `imaging.parquet` | Harmonised imaging source | [MRI dates, centres and field definitions](../imaging/README.md) |
| `linkage.parquet` | Nonwithdrawn source population | [Inpatient and death linkage](../clinical/README.md) |
| `annotations/mapping.csv` and `annotations/results.csv.gz` | Assay and term definitions from Supplementary Data 1 | [Annotation columns](../enrichment/README.md). Only the prespecified identifiers and term membership are read. |

Use UTF-8 CSV with headers and blank missing entries, or Parquet with typed nulls. Each participant file uses the same positive integer `eid` key. Keep one row per person and preserve the original numerical key order when reproducing the splits. The code sorts the survey by numeric key before splitting and joins other files by key. New pseudonyms can change the order and hence the random folds. Do not place actual identifiers in a repository.

Apply the current withdrawal instructions before analysis. Do not restore withdrawn records to reproduce published flow counts. A withdrawal flag permits processing an authorised source with the original exclusion step. For an already filtered source set all remaining flags to zero. The historical source counts in the optional study checks will differ in that case.

## Survey schema

The [eight-row example](../examples/responses.csv) is sufficient for **prediction**. **Training and analysis** also need the following columns. To see all headers with simulated values run `python -m psyage.synthetic outputs/schema` and inspect `outputs/schema/survey.csv`.

| Column | UK Biobank field or source | Interpretation |
| --- | --- | --- |
| `eid`, `withdrawn` | Linkage key and current withdrawal status | Unique key and 0 for eligible or 1 for excluded |
| `sex`, `genetic_sex` | 31 and 22001 | 0 female, 1 male. Both must be observed and concordant. Genetic sex is only used for eligibility. |
| `birth_year`, `birth_month` | 34 and 52 | Calendar year and integer month from 1 to 12 |
| `mhq_date` | 20400 | MHQ1 completion, ISO calendar date |
| `base_date`, `signoff_date` | 53 and 21842 at baseline | ISO dates. Blood models require a baseline date strictly before MHQ1 and, when present, a matching sign-off date for the association. |
| `centre` | 54 at baseline | Numeric recruitment centre. [Seven-region mapping](../psyage/cohort.py) |
| `neuroticism`, `self_health` | 20127 and 2178 at baseline | Integer 0–12 and category 1–4, respectively. Out-of-range values are missing. |
| `f20401` through `f20531` as listed | [60-item definition](../definitions/items.csv) | Only the 60 listed fields. Use the original MHQ1 numeric coding for each response. |

The remaining core covariates are harmonised baseline inputs. Preserve the original project categories. Supply continuous `town_index` (Townsend deprivation index) and `bmi` (kg/m²), categorical `ethnicity` (five groups), `education`, `employment` and `smoking`, and nonnegative integer category codes for `income`, `alcohol` and `physical_activity`. Resolve missing codes in the source covariate table before analysis. A negative deprivation index can be valid. The manuscript used a complete covariate file. The analysis stops if required covariates are missing among included respondents. No study-specific imputation of clinical outcomes is applied.

### Questionnaire and time scales

- Age in years is the signed difference in calendar months between the assessment and birth divided by 12. Elapsed time between assessments uses days divided by 365.2425.
- Blank, −818, −121, −819, −1 and −3 responses are missing. Unexpected codes raise an error. Fields 20458 and 20459 are replaced by seven minus the original value. The response labels in the dictionary describe **model coding**. Do not reverse the inputs yourself.
- Missing drinking quantity or high-quantity frequency in never drinkers counts towards the six-item allowance. No rows are imputed before selection. The learner uses only medians of the corresponding training partition.
- PHQ-9 and GAD-7 are sums of complete component responses after subtracting one. The [item lists](../psyage/cohort.py) define their membership. The recorded illness response is the observed, unimputed value of field 20528.

## Outputs and checks

The entry point keeps a separate directory per run. Within it, `age/cohort.csv` contains the two age predictions, fold assignments, PAA and covariates. `evaluation_prediction` is the fivefold development prediction or the holdout prediction used for Fig. 1b. `pred_age` is the tenfold prediction used for association models. These are protected participant-level files.

`tables/` contains machine-readable results. Refer to the module directories for term-level enrichment results, assay pairs, subclass comparisons, common samples, survival diagnostics and follow-up windows. The collection step checks the table structure. `scripts/check_study.py` performs a separate comparison against selected manuscript values. Neither check is a disclosure review. All private outputs, including tables with small cells, must remain subject to the applicable access and disclosure rules.
