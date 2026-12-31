"""Generate an artificial cohort without reading records, fitted models or study statistics."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .cohort import FIELDS, CODES, CENTRES, COV


def generate():
    g = np.random.default_rng(741)
    n = 905
    month_age = g.integers(50 * 12, 75 * 12, n)
    when = pd.Timestamp("2016-08-01") + pd.to_timedelta(g.integers(0, 320, n), unit="D")
    birth = 12 * when.year + when.month - 1 - month_age
    baseline = when - pd.to_timedelta(g.integers(2300, 3200, n), unit="D")
    sex = g.integers(0, 2, n)
    d = pd.DataFrame(
        dict(
            eid=np.arange(1, n + 1),
            sex=sex,
            genetic_sex=sex,
            birth_year=birth // 12,
            birth_month=birth % 12 + 1,
            mhq_date=when,
            base_date=baseline,
            signoff_date=baseline,
            centre=g.choice(list(CENTRES), n),
            neuroticism=g.integers(0, 13, n),
            self_health=g.integers(1, 5, n),
            withdrawn=0,
        )
    )
    for name in COV:
        d[name] = g.integers(1, 6 if name == "ethnicity" else 4, n)
    d["town_index"] = g.normal(size=n)
    d["bmi"] = g.normal(26, 3, n)
    # Assign mixed positive and negative age gradients to arbitrary ordinal items.
    for j, f in enumerate(FIELDS):
        z = g.normal(0, 1, n) + (-1) ** j * (month_age / 12 - 62.5) / (14 + j)
        levels = np.array(CODES[f])
        d[f] = levels[np.floor(len(levels) / (1 + np.exp(-1.7 * z))).astype(int)]
    d.loc[d.f20414.eq(0), ["f20403", "f20416"]] = np.nan
    for i in range(n):
        if i % 3 == 0:
            d.at[i, g.choice(FIELDS)] = -818
    d.loc[::8, "neuroticism"] = np.nan
    d.loc[::37, "signoff_date"] += pd.Timedelta(days=1)
    d.loc[900, "withdrawn"] = 1
    d.loc[901, "mhq_date"] = pd.NaT
    d.loc[902, "genetic_sex"] = np.nan
    d.loc[903, "genetic_sex"] = 1 - sex[903]
    d.loc[904, FIELDS[:7]] = np.nan
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    folder = p.parse_args().directory
    folder.mkdir(parents=True, exist_ok=True)
    d = generate()
    d.to_csv(folder / "survey.csv", index=False, mode="x")
    d.loc[:7, ["eid"] + FIELDS].to_csv(folder / "responses.csv", index=False, mode="x")
