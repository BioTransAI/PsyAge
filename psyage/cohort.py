"""MHQ1 selection, directional coding and dates. The input is in raw response coding."""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ITEMS = pd.read_csv(ROOT / "definitions/items.csv")
FIELDS = ["f" + str(k) for k in ITEMS.field_id]
PHQ = [20514, 20510, 20517, 20519, 20511, 20507, 20508, 20518, 20513]
GAD = [20506, 20509, 20520, 20512, 20515, 20505, 20516]
EXTRA = ["phq9", "gad7", "neuroticism", "self_health"]
COV = [
    "ethnicity",
    "town_index",
    "education",
    "income",
    "employment",
    "smoking",
    "alcohol",
    "bmi",
    "physical_activity",
]
REGIONS = {
    "Scotland": [11004, 11005],
    "Wales": [11003, 11022, 11023],
    "NE/Yorkshire": [11009, 11017, 11010, 11014],
    "North West": [11008, 11001, 11016, 10003],
    "Midlands": [11021, 11013, 11006],
    "South": [11011, 11002, 11007],
    "London": [11012, 11020, 11018],
}
CENTRES = {i: k for k, v in REGIONS.items() for i in v}
CODES = {f: list(map(int, c.split(","))) for f, c in zip(FIELDS, ITEMS.valid_codes)}


def encode(raw):
    if len(set(FIELDS)) != 60 or not set(FIELDS).issubset(raw):
        raise ValueError("Supply all 60 raw item columns, including missing columns as blank")
    x = raw[FIELDS].apply(pd.to_numeric, errors="raise")
    for f, rev in zip(FIELDS, ITEMS.reverse):
        valid = x[f].isin(CODES[f])
        bad = ~(valid | x[f].isna() | x[f].isin([-818, -121, -819, -1, -3]))
        if bad.any():
            raise ValueError("Unknown response code for " + f)
        x[f] = (7 - x[f] if rev else x[f]).where(valid)
    return x.astype("float32")


def read_frame(path):
    path = Path(path)
    d = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, low_memory=False)
    if (
        not pd.api.types.is_integer_dtype(d.eid)
        or not d.eid.gt(0).all()
        or d.eid.duplicated().any()
    ):
        raise ValueError("eid must be a positive, unique integer")
    return d.sort_values("eid", ignore_index=True)


def prepare(d):
    flow = {"source": len(d)}
    if not d.withdrawn.isin([0, 1]).all():
        raise ValueError("Provide a verified withdrawal flag on every record")
    d = d[d.withdrawn.eq(0)].copy()
    flow["after_withdrawal"] = len(d)
    d["mhq_date"] = pd.to_datetime(d.mhq_date)
    d = d.dropna(subset=["mhq_date"]).copy()
    flow["dated"] = len(d)
    known = d.sex.isin([0, 1]) & d.genetic_sex.isin([0, 1])
    flow["unknown_sex"] = int((~known).sum())
    flow["discordant"] = int((known & d.sex.ne(d.genetic_sex)).sum())
    d = d.loc[known & d.sex.eq(d.genetic_sex)].copy()
    flow["concordant"] = len(d)
    d["base_date"] = pd.to_datetime(d.base_date)
    signed = pd.to_datetime(d.signoff_date)
    d["sample_ok"] = (d.base_date.lt(d.mhq_date) & (signed.isna() | signed.eq(d.base_date))).astype(
        int
    )
    d["interval"] = (d.mhq_date - d.base_date).dt.days / 365.2425
    for date, label in [("mhq_date", "age"), ("base_date", "draw_age")]:
        t = d[date].dt
        d[label] = ((t.year - d.birth_year) * 12 + t.month - d.birth_month) / 12
    ok = (
        d.birth_month.isin(range(1, 13))
        & d.birth_year.mod(1).eq(0)
        & d.age.between(0, 120, inclusive="right")
    )
    flow["invalid_age"] = int((~ok).sum())
    x = encode(d)
    keep = ok & x.isna().sum(axis=1).le(6)
    flow["missing_seven_or_more"] = int((ok & ~keep).sum())
    d, x = d.loc[keep].reset_index(drop=True), x.loc[keep].reset_index(drop=True)
    for name, keys in [("phq9", PHQ), ("gad7", GAD)]:
        d[name] = (x[["f" + str(k) for k in keys]] - 1).sum(axis=1, min_count=len(keys))
    d["neuroticism"] = d.neuroticism.where(d.neuroticism.isin(range(13)))
    d["self_health"] = d.self_health.where(d.self_health.isin(range(1, 5)))
    d["region"] = d.centre.map(CENTRES)
    d["illness"] = x.f20528
    for c in COV:
        if c != "town_index":
            flagged = d[c].astype(str).str.strip().isin(["-818", "-819", "-1", "-3", ""])
            if flagged.any():
                raise ValueError("Unresolved missing code for " + c)
    for c in ["town_index", "bmi", "income", "alcohol", "physical_activity"]:
        d[c] = pd.to_numeric(d[c], errors="raise")
        if not np.isfinite(d[c]).all() or (c == "bmi" and d[c].le(0).any()):
            raise ValueError("Invalid covariate " + c)
        if (
            c in ("income", "alcohol", "physical_activity")
            and (d[c].lt(0) | d[c].mod(1).ne(0)).any()
        ):
            raise ValueError("Use non-negative categorical codes for " + c)
    if d[COV + ["region"]].isna().any().any():
        raise ValueError(
            "Provide the complete, harmonised core covariates and known baseline centres"
        )
    flow.update(
        eligible=len(d),
        complete=int(x.notna().all(axis=1).sum()),
        four_measures=int(d[EXTRA].notna().all(axis=1).sum()),
        sample_ok=int(d.sample_ok.sum()),
    )
    cols = (
        [
            "eid",
            "age",
            "sex",
            "birth_year",
            "birth_month",
            "mhq_date",
            "base_date",
            "sample_ok",
            "interval",
            "draw_age",
            "region",
            "illness",
        ]
        + COV
        + EXTRA
    )
    return d[cols].copy(), x, flow


def describe(d):
    rows = []
    for label, group in [
        ("all", d),
        ("development", d[d.cv_fold >= 0]),
        ("holdout", d[d.cv_fold < 0]),
    ]:
        row = dict(
            group=label,
            n=len(group),
            age_mean=group.age.mean(),
            age_sd=group.age.std(),
            age_min=group.age.min(),
            age_max=group.age.max(),
        )
        for sex, key in [(0, "women"), (1, "men")]:
            y = group.loc[group.sex == sex, "age"]
            row.update(
                {
                    key + "_n": len(y),
                    key + "_percent": 100 * len(y) / len(group),
                    key + "_age_mean": y.mean(),
                    key + "_age_sd": y.std(),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)
