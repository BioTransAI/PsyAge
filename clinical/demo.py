"""Generate simulated linkages for the synthetic cohort only."""

import argparse
import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = (
    "eid",
    "type",
    "instance",
    "array",
    "icd10",
    "record_date",
    "death_date",
    "death_date2",
    "loss_date",
    "loss_reason",
)


def generate(cohort, dest):
    a = pd.read_csv(cohort, dtype={"eid": str})
    if len(a) != 900 or list(a.eid) != list(map(str, range(1, 901))):
        raise ValueError("This example requires a synthetic cohort with consecutive keys 1 to 900")
    rng = np.random.default_rng(5761)
    with Path(dest).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for i, row in enumerate(a.itertuples()):
            start = date.fromisoformat(str(row.mhq_date)[:10])

            def when(days, start=start):
                return start + timedelta(days=int(days))

            # High rates are deliberate so all model types can be tested.
            death = int(rng.exponential(5100 * np.exp(-0.22 * row.paa_z))) + 1
            death = death if when(death) <= date(2022, 11, 30) else None
            if i < 110:
                death = {0: 730, 1: 731, 2: 100}.get(i)
            loss = start if i == 3 else None
            writer.writerow(
                dict(
                    eid=row.eid,
                    type="registry",
                    loss_date=loss,
                    death_date=when(death) if death else None,
                )
            )
            diagnoses = []
            if rng.random() < 0.34:
                diagnoses.append(("I10", when(-rng.integers(1, 1700))))
            if rng.random() < 0.13 and i not in (4, 7):
                diagnoses.append(("G59.0", start))
            if i < 101:
                diagnoses.append(("J45.9", when(40)))  # exactly 100 events after loss
            if i == 2:
                diagnoses.append(("I50.9", when(100)))  # death on admission day
            if i == 4:
                diagnoses.extend([("E11.9", when(30)), ("E11.0", None)])
            if i == 5:
                diagnoses.extend([("N18.5", start), ("N18.2", None)])
            if i == 6:
                diagnoses.extend([("N40", when(10)), ("N80.0", when(10))])
            if i == 7:
                diagnoses.extend([("E11.9", when(20)), ("E11.0", when(10))])
            onset = 1 + int(rng.exponential(2300 * np.exp(-0.70 * row.paa_z)))
            if when(onset) <= date(2022, 5, 31):
                diagnoses.append(("G20", when(onset)))
            for j, (code, dt) in enumerate(diagnoses):
                writer.writerow(
                    dict(
                        eid=row.eid,
                        type="inpatient",
                        instance=0,
                        array=j,
                        icd10=code,
                        record_date=dt,
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort")
    parser.add_argument("dest")
    args = parser.parse_args()
    generate(args.cohort, args.dest)
