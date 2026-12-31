# First inpatient diagnoses and all-cause mortality

These scripts produce the estimates, history comparisons and diagnostics for Supplementary Tables 12 and 13. The input cohort contains one row per participant with a tenfold out-of-fold age estimate. All clinical models use its original PAA standard deviation. Hazard ratios refer to a one-standard-deviation increase in PAA.

## Run the example

From the repository root, point the commands below to the synthetic scoring output. Use a new event filename and a new or empty output directory.

```bash
python clinical/demo.py outputs/demo/age/cohort.csv outputs/demo/events.csv
Rscript clinical/run.R outputs/demo/age/cohort.csv outputs/demo/events.csv outputs/demo/clinical --demo
python clinical/check_demo.py outputs/demo/clinical
```

The linked records are artificial. High simulated event rates allow the example to keep the study threshold of more than 100 events. Only one simulated condition passes that threshold. Checks cover an exact 100-event boundary, death on the diagnosis date, prior and undated diagnoses, sex restrictions, matching, landmark entry, confidence estimates and correction families. The example should produce 49 screen rows, nine inpatient model rows, 36 mortality estimates and 24 mortality tests. A typical run takes seconds on a CPU after installation.

The R code uses **data.table** and **survival**. The manuscript used R 4.2.3 and survival 3.7-0. The example also ran with R 4.5.0, data.table 1.17.0 and survival 3.8-3. The Python utilities use dependencies from the main environment.

## Run on approved records

Keep participant inputs and every derived output within the approved research environment. For the source-wide audit, supply the full **nonwithdrawn** population in Parquet before restriction to the scored cohort. The converter keeps only scored individuals in the linkage CSV. Do not attach row-level files to a release.

```bash
python clinical/extract.py outputs/study/age/cohort.csv data/linkage.parquet outputs/study/events.csv --months outputs/study/monthly.csv
Rscript clinical/run.R outputs/study/age/cohort.csv outputs/study/events.csv outputs/study/clinical
```

The source Parquet has one positive integer `eid` per row and columns named `fFIELD_INSTANCE_ARRAY`. Use the complete array of inpatient codes and first-record dates for the extract. The study had 259 pairs. The script pairs field 41270 with 41280 by instance and array index, requires consecutive instance-0 arrays starting at 0 and rejects unequal sets. Death dates come from `f40000_0_0` and `f40000_1_0`. Include loss to follow-up date `f191_0_0` and the loss reason `f190_0_0` if available.

The optional monthly table compares death counts with the mean of the preceding three months for the nonwithdrawn source and eligible scored events. The working end date was based on the last month exceeding 90% of this mean in the study extract. The audit leaves the two published cut-offs fixed. It cannot establish administrative coverage of a different data release.

The cohort CSV requires `eid`, `mhq_date`, `paa`, `paa_z`, the complete core panel (`age`, `sex`, `ethnicity`, `town_index`, `education`, `income`, `employment`, `smoking`, `alcohol`, `bmi`, `physical_activity`, `region`), three scores (`phq9`, `gad7`, `neuroticism`), `self_health` and `illness`. Use MHQ1 age in years, recorded sex (0 female, 1 male) and field 20528 before imputation (0 never, 1 more than 12 months ago only, 2 within the past 12 months). Missing scores and history items remain blank. The code also recognises −818 as missing for field 20528.

An existing paired long file can replace the conversion step. Use `YYYY-MM-DD` dates and blank missing values.

| Columns | Registry row | Inpatient row |
| --- | --- | --- |
| `eid`, `type` | Exactly one per participant, `registry` | Zero or more per participant, `inpatient` |
| `death_date`, `death_date2`, `loss_date`, `loss_reason` | Two registry instances and loss data | Blank |
| `instance`, `array` | Blank | Unique nonnegative pair within participant |
| `icd10`, `record_date` | Blank | Full ICD-10 code and first date at that position |

## Inpatient records

The adapted [ADMISSION](https://doi.org/10.1007/s41999-024-00953-8) definitions are in [conditions.csv](conditions.csv) and [icd10.csv](icd10.csv). The 49 physical conditions exclude nine mental and behavioural categories, congenital or chromosomal disorders, and recurrent urinary tract infection from the original 60. The lookup uses 2,015 assignments of 2,002 unique complete codes. Thirteen codes can contribute to two conditions. G59.0 and G63.2 contribute only to diabetes. The code removes spaces and decimal points and preserves full codes.

A discordant or invalid registry date or loss reason without a valid date precludes follow-up. An orphan date or malformed ICD-10 entry also precludes hospital analysis. Each condition uses its earliest known date. A known pre-MHQ1 record or a record on the MHQ1 date excludes the participant from that condition's risk set. A condition with an undated record and no confirmed prior date has uncertain onset. It is excluded from that risk set and prevents use of the history count. Confirmed prior disease remains prior even if another record is undated. Prostatic hyperplasia and endometriosis use their applicable sex strata.

Time runs from MHQ1 through the first target record, death, loss to follow-up or 31 May 2022, whichever occurs first. An incident diagnosis on the date of death counts as an event. All Cox fits use Efron ties. `inpatient_screen.csv` contains counts for all 49 conditions. `inpatient_models.csv` contains rows for conditions with more than 100 events. The study denominator was 42. A different event distribution changes this count and triggers a warning in research mode. The primary rows include a Kaplan–Meier-transformed proportional hazards diagnostic and a separate test of a coefficient change after day 730. An equivalent one-coefficient score calculation is available if the full residual test fails.

For primary results passing Bonferroni correction, `restricted` and `extended` compare the core model and the model adding four measures in the same participants. History comparisons separately require available inpatient burden and illness response. The core model (`matched`) adds prior burden alone (`burden`), illness response alone (`illness`) or both (`both`). Burden is the natural logarithm of one plus the prior count across all 49 conditions. The day-730 models refit all coefficients in survivors still followed and free of that diagnosis. The two single additions and two landmark comparisons also use four times the main denominator (168 in the study). Rows with 100 or fewer events retain their status and omit estimates. For four affected diagnoses, the script checks warning terms and changes in HR and interval limits after tightening convergence tolerance from 10⁻⁹ to 10⁻¹¹.

## Mortality

The mortality windows end on 30 November and 30 September 2022. Death on the final observation date counts as an event. `base` includes the eligible cohort. Five comparison models use the same complete cases. The final model (`full`) adds both history measures, PHQ-9, GAD-7, neuroticism and categorical self-rated health to the core panel.

- `mortality_followup.csv` reports participants, events, person-years and observation times.
- `mortality_effects.csv` reports early (days 1–730) and late hazard ratios with shared adjustment coefficients, plus a landmark refit strictly after day 730.
- `mortality_tests.csv` gives the joint two-degree-of-freedom test and the one-degree-of-freedom late-minus-early contrast using the fitted covariance. Exponentiation gives the late hazard ratio divided by the early hazard ratio.
- `analysis_info.csv` records sample counts, run mode and software versions.

Correction families contain 24 period estimates, 12 landmark estimates and 24 joint or contrast tests. A separate column applies correction across all 60. The status and warning columns should be checked before interpretation.
