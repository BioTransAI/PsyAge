# Brain MRI after MHQ1

Supplementary Table 11 contains 870 imaging outcomes and three models per outcome. Run these commands from the repository root with the full scored cohort and a new output directory.

## Synthetic example

```bash
python imaging/run.py outputs/demo/age/cohort.csv - outputs/demo/imaging --demo
```

The dash requests simulated MRI data held in memory. The example checks shuffled identifiers, visits before and on the questionnaire date, ties, missing scans, concurrent head size, zero lesion volumes, identical comparison samples and all 2,610 fits. It takes a few seconds on a typical CPU. The input cohort for this example must also be synthetic.

## Approved data

```bash
python imaging/run.py outputs/study/age/cohort.csv data/imaging.parquet outputs/study/imaging --jobs 2
```

The scoring CSV supplies one unique `eid` per participant, `mhq_date`, `paa`, `paa_z`, the complete core covariates and the four comparison measures. The Parquet contains one row per participant, including every score holder even when both scans are missing. Use a positive numeric `eid`, with columns named `fFIELD_INSTANCE_0`. The imaging instances are 2 and 3. For each instance provide visit date (53), imaging centre (54), T1 head-size scaling (25000) and fields in [mri.csv](../definitions/mri.csv). Include `f20400_0_0` to cross-check MHQ1 dates. Dates use `YYYY-MM-DD`. Missing outcome fields remain in the correction family with a recorded status.

For each outcome the program uses the earliest valid observation strictly after MHQ1, with matching imaging centre and any required head-size correction. Instance 2 breaks a date tie. Among the 165 volumes, five use the supplied head-size normalisation and 160 include the concurrent scaling factor. Negative volumes are discarded. White matter hyperintensity volume (25781) enters as ln(1 + volume in mm³), including zero values. Outcomes are never imputed.

The main model estimates the outcome difference per full-cohort standard deviation of PAA. It includes core covariates, elapsed time in years and imaging centre. The restricted model uses the subset with all four comparison measures. The extended model adds PHQ-9, GAD-7, neuroticism and categorical self-rated health in those same participants. Inference uses ordinary least squares, HC3 standard errors, pointwise 95% confidence intervals and a two-sided Wald F test. Each model has a Bonferroni denominator of 870.

- `brain.csv` contains 870 primary results.
- `brain_sensitivity.csv` contains 1,740 restricted and extended results.
- `brain_qc.json` records the mode, visit and sample checks, and model status counts.

The `beta` column retains the analysis unit. `beta_sd` divides this estimate by the outcome standard deviation in that model's sample. Check `status`, `missing_instances` and the visit counts before interpreting results.
