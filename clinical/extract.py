"""Pair inpatient ICD-10 fields and dates from a withdrawal-filtered UKB extract."""

import argparse
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow.parquet as pq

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
REGISTRY = {
    "f40000_0_0": "death_date",
    "f40000_1_0": "death_date2",
    "f191_0_0": "loss_date",
    "f190_0_0": "loss_reason",
}


def slots(names):
    def mapping(field):
        pattern = re.compile(rf"f{field}_(\d+)_(\d+)")
        return {
            tuple(map(int, m.groups())): name for name in names if (m := pattern.fullmatch(name))
        }

    codes, dates = mapping(41270), mapping(41280)
    if (
        not codes
        or codes.keys() != dates.keys()
        or sorted(codes) != [(0, j) for j in range(len(codes))]
    ):
        raise ValueError("Field 41270 and 41280 must have identical, consecutive instance-0 arrays")
    if set(mapping(40000)) != {(0, 0), (1, 0)}:
        raise ValueError("Expected both death registry instances, each with a single date")
    return [(i, j, codes[i, j], dates[i, j]) for i, j in sorted(codes)]


def clean(x):
    z = x.astype("string").str.strip()
    return z.mask(z.str.lower().isin(("", "na", "nan", "nat", "<na>")))


def date_text(x):
    raw = clean(x).str.replace("/", "-", regex=False)
    raw = raw.str.replace(r"^(\d{8})\.0+$", r"\1", regex=True)
    raw = raw.str.replace(r"^(\d{4})(\d\d)(\d\d)$", r"\1-\2-\3", regex=True)
    raw = raw.str.replace(r"^(\d{4}-\d{1,2}-\d{1,2})[ T]\d{1,2}:\d{2}.*$", r"\1", regex=True)
    parsed = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")
    # Keep malformed nonblank values distinguishable from absent dates in R.
    return parsed.dt.strftime("%Y-%m-%d").fillna(raw)


def monthly_registry(reg, start, path):
    x = reg.set_index("eid")
    dates = x[["death_date", "death_date2", "loss_date"]].apply(
        lambda y: pd.to_datetime(y, format="%Y-%m-%d", errors="coerce")
    )
    dates = dates.mask(dates <= pd.Timestamp("1900-01-01"))
    d = dates[["death_date", "death_date2"]]
    bad = (x[d.columns].notna() & d.isna()).any(axis=1) | (d.min(axis=1) != d.max(axis=1))
    death = d.min(axis=1).mask(bad)
    loss = dates.loss_date
    valid = loss.notna() | (x.loss_reason.isna() & x.loss_date.isna())
    follow = death.where(valid & (loss.isna() | death.le(loss))).reindex(start.index)
    records = {"source_nonwithdrawn": death, "eligible_scored_events": follow[follow.gt(start)]}
    months = pd.period_range("2021-01", "2024-08", freq="M")
    tables = []
    for population, days in records.items():
        counts = days.dt.to_period("M").value_counts().reindex(months, fill_value=0)
        prev = counts.shift(1).rolling(3).mean()
        ratio = counts / prev.where(prev > 0)
        tables.append(
            pd.DataFrame(
                dict(
                    population=population,
                    month=months.astype(str),
                    count=counts,
                    previous_3_mean=prev,
                    ratio_to_previous_3=ratio,
                    above_90pct=ratio.gt(0.9).where(ratio.notna()),
                )
            )
        )
    pd.concat(tables).to_csv(path, mode="x", index=False)


def extract(cohort, wide, events, months=None):
    a = pd.read_csv(cohort, usecols=["eid", "mhq_date"], dtype={"eid": str})
    start = pd.to_datetime(a.set_index("eid", verify_integrity=True).mhq_date, format="%Y-%m-%d")
    pf = pq.ParquetFile(wide)
    names = pf.schema_arrow.names
    pairs = slots(names)
    fields = ["eid", "f191_0_0", "f40000_0_0", "f40000_1_0"]
    if "f190_0_0" in names:
        fields.append("f190_0_0")
    fields.extend(name for _, _, code, date in pairs for name in (code, date))
    if Path(events).exists() or (months and Path(months).exists()):
        raise FileExistsError("Choose unused output paths")
    if months and Path(events).resolve() == Path(months).resolve():
        raise ValueError("Separate the two outputs")
    registry = []
    temporary = None
    try:
        with NamedTemporaryFile(
            "w", dir=Path(events).parent, delete=False, newline="", encoding="utf-8"
        ) as stream:
            temporary = Path(stream.name)
            pd.DataFrame(columns=FIELDS).to_csv(stream, index=False)
            for batch in pf.iter_batches(columns=fields, batch_size=8192):
                x = batch.to_pandas().reset_index(drop=True).rename(columns=REGISTRY)
                x["eid"] = clean(x.eid).str.replace(r"\.0+$", "", regex=True)
                if not x.eid.str.fullmatch("[0-9]+", na=False).all():
                    raise ValueError("Invalid participant ID")
                if "loss_reason" not in x:
                    x["loss_reason"] = None
                r = x[["eid", *REGISTRY.values()]].copy()
                for col in ("death_date", "death_date2", "loss_date"):
                    r[col] = date_text(r[col])
                r["loss_reason"] = clean(r.loss_reason)
                registry.append(r)
                take = x.eid.isin(start.index)
                if not take.any():
                    continue
                x = x.loc[take]
                rows = [r.loc[take].assign(type="registry")]
                for i, j, code, date in pairs:
                    keep = x[code].notna() | x[date].notna()
                    if not keep.any():
                        continue
                    rows.append(
                        pd.DataFrame(
                            dict(
                                eid=x.eid[keep],
                                type="inpatient",
                                instance=str(i),
                                array=str(j),
                                icd10=clean(x[code][keep]),
                                record_date=date_text(x[date][keep]),
                            )
                        )
                    )
                pd.concat(rows, ignore_index=True).reindex(columns=FIELDS).to_csv(
                    stream, header=False, index=False
                )
        reg = pd.concat(registry, ignore_index=True)
        if reg.eid.duplicated().any() or not start.index.isin(reg.eid).all():
            raise ValueError("Duplicate source IDs or one or more scored IDs missing")
        if months:
            monthly_registry(reg, start, months)
        os.link(temporary, events)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort")
    parser.add_argument("wide", help="All nonwithdrawn source rows, Parquet")
    parser.add_argument("events")
    parser.add_argument("--months", help="Optional aggregate registry completeness audit CSV")
    args = parser.parse_args()
    extract(args.cohort, args.wide, args.events, args.months)
