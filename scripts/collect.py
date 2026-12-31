"""Build analysis tables from local results. No individual records are copied into tables/."""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

DEFS = Path(__file__).resolve().parents[1] / "definitions"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def main(root):
    dest = root / "tables"
    dest.mkdir()

    def read(file, **kw):
        return pd.read_csv(root / file, float_precision="round_trip", **kw)

    def put(i, d):
        require(len(d) > 0 and "eid" not in d.columns, "Invalid aggregate table")
        d.to_csv(dest / f"T{i:02d}.csv", index=False)

    def meta(file):
        return json.loads((root / file).read_text())

    demo = meta("age/calibration.json")["mode"] == "demo"
    q = meta("age/selection_flow.json")
    summary = read("age/T01.csv").set_index("group").T
    subjects = read("age/cohort.csv", usecols=["eid", "fold", "cv_fold", "age", "paa", "paa_z"])
    n = len(subjects)
    require(
        subjects.eid.is_unique
        and n == q["eligible"]
        and set(subjects.fold) == set(range(10))
        and set(subjects.cv_fold) == set(range(-1, 5)),
        "Check the scoring population and fold assignments",
    )
    np.testing.assert_allclose(
        [subjects.paa.mean(), subjects.paa_z.std(), subjects.paa.corr(subjects.age)],
        [0, 1, 0],
        atol=1e-7,
    )
    item = read("age/T02.csv")
    require(
        len(item) == 60 and item.domain.nunique() == 12 and np.isclose(item.share.sum(), 1),
        "Incomplete item attribution",
    )
    comparison = read("age/T03.csv")
    require(
        len(comparison) == 10 and (comparison.cv_n + comparison.holdout_n).eq(n).all(),
        "Model counts",
    )
    death = read("clinical/mortality_followup.csv").set_index("scenario").loc["nov2022"]
    clinical = read("clinical/analysis_info.csv").iloc[0]
    sizes = read("clocks/performance.csv").groupby("platform").n_association.max()
    counts = {
        **q,
        "protein_largest_model_n": sizes["Protein"],
        "nmr_largest_model_n": sizes["NMR"],
        "any_mri": meta("imaging/brain_qc.json")["n_any_eligible"],
        "inpatient_eligible": clinical.inpatient_eligible,
        "mortality_eligible": death.n,
        "mortality_matched": death.matched_n,
        "person_years": death.person_years,
        "median_years": death.median_years,
        "deaths": death.events,
        "deaths_percent": 100 * death.events / death.n,
    }
    for key, value in counts.items():
        summary.loc[key, "all"] = value
    put(1, summary.rename_axis("variable").reset_index())
    put(2, item)
    put(3, comparison)
    for i, name, k in [
        (4, "physical", 86),
        (5, "protein", 2923),
        (6, "nmr", 251),
        (9, "objective", 175),
        (10, "paired", 22),
    ]:
        d = read(f"measures/T{i:02d}.csv", dtype={"feature": str, "pre_feature": str})
        definitions = pd.read_csv(DEFS / (name + ".csv"), dtype=str, keep_default_na=False)
        keys = ["feature", "pre_feature"] if i == 10 else ["feature"]
        require(
            set(d.feature) == set(definitions.feature) and d.K.eq(k).all(),
            name + " fields or denominator",
        )
        np.testing.assert_allclose(d.p_bonf, np.minimum(1.0, d.p * k), rtol=1e-7, equal_nan=True)
        if i != 10:
            main = d[d.model == "Main"]
            selected = set(main.loc[main.p * (70 if i == 9 else k) < 0.05, "feature"])
            require(len(main) == len(definitions), "Incomplete main models")
            paired = d[d.model != "Main"]
            require(
                set(paired.feature) == selected
                and len(paired) == 2 * len(selected)
                and paired.groupby("feature").n.nunique().eq(1).all(),
                "Sensitivity sample mismatch",
            )
        else:
            require(len(d) == 44 and d.groupby("feature").n.nunique().eq(1).all(), "Paired samples")
        if demo:
            require(d.status.eq("ok").all(), "Unexpected unestimated demo rows in " + name)
        put(i, definitions.merge(d, on=keys, validate="1:m"))
    put(7, read("enrichment/T07.csv"))
    put(8, read("clocks/T08.csv"))
    mri = pd.concat([read("imaging/brain.csv"), read("imaging/brain_sensitivity.csv")])
    require(
        len(mri) == 2610 and mri.field_id.nunique() == 870 and mri.K.eq(870).all(), "MRI coverage"
    )
    put(11, mri.sort_values(["field_id", "model"], ascending=[True, False]))
    screen = read("clinical/inpatient_screen.csv")
    fits = read("clinical/inpatient_models.csv")
    require(
        len(screen) == 49
        and set(screen.loc[screen.included, "condition_id"])
        == set(fits.loc[fits.model.eq("main"), "condition_id"]),
        "Inpatient coverage",
    )
    excluded = screen[~screen.included][["condition_id", "condition", "n", "events"]].copy()
    excluded["status"] = "events_le_100"
    excluded["model"] = "Screen only"
    put(12, pd.concat([fits, excluded], ignore_index=True))
    effects = read("clinical/mortality_effects.csv")
    tests = read("clinical/mortality_tests.csv")
    require(
        len(effects) == 36
        and len(tests) == 24
        and set(effects.K) == {24, 12}
        and set(tests.K) == {24},
        "Mortality denominators",
    )
    put(13, pd.concat([effects, tests], ignore_index=True))
    if demo:
        require(n == 900 and len(read("predictions.csv")) == 8, "Unexpected example size")
        require(len(read("enrichment/results.csv.gz")) == 72, "Incomplete enrichment example")
    print("Checked all 13 analysis tables.")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
