"""Assay, performance and paired measurement analyses. Uses a temporary local R interchange."""

import argparse
from functools import lru_cache
import os
from pathlib import Path
import re
import subprocess
import tempfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import traits

HERE = Path(__file__).resolve().parent
DEFS = HERE.parent / "definitions"
PAIRS = [
    ("HDL cholesterol", "30760", "23406"),
    ("ApoA / ApoA-I", "30630", "23440"),
    ("Total cholesterol", "30690", "23400"),
    ("LDL cholesterol", "30780", "23404"),
    ("ApoB", "30640", "23439"),
    ("Triglycerides", "30870", "23407"),
    ("Albumin", "30600", "23479"),
    ("Glucose", "30740", "23470"),
    ("Creatinine", "30700", "23478"),
]


def study_get(d, source, parent):
    pf = pq.ParquetFile(source / "measurements.parquet")
    ids = pd.Index(pf.read(columns=["eid"])["eid"].to_pandas())
    pos = ids.get_indexer(d.eid)
    expected = pd.read_csv(DEFS / "measurement_columns.csv")
    required = expected[expected.study_slot & (expected.scope.eq("reported") | parent)]
    missing = set(required.column) - set(pf.schema_arrow.names)
    if missing:
        raise ValueError(f"Missing study measurement columns: {sorted(missing)[:12]}")
    if (
        (pos < 0).any()
        or ids.hasnans
        or len(set(pf.schema_arrow.names)) != len(pf.schema_arrow.names)
    ):
        raise ValueError("Invalid measurement keys, headers or incomplete coverage")
    nmr = pd.read_csv(source / "blood/metabolites.csv", low_memory=False).set_index(
        "eid", verify_integrity=True
    )
    nmr.columns = [str(c).removeprefix("f") for c in nmr]
    if not nmr.columns.is_unique:
        raise ValueError("Duplicate NMR field")
    nmr = nmr.reindex(d.eid).reset_index(drop=True)

    @lru_cache(64)
    def get(k, v=0, a=0):
        if k == 20400:
            return d.mhq_date
        if k == 31:
            return d.sex
        if k == 53 and v == 0:
            return d.base_date
        if k == 21842:
            return d.base_date.where(d.sample_ok.eq(1))
        if k in (20280, 20281) or 23400 <= k <= 23648:
            return pd.to_numeric(nmr[str(k)])
        name = f"f{k}_{v}_{a}"
        if name == "f22409_3_0" or name not in pf.schema_arrow.names:
            raise KeyError(name)
        field = pf.read(columns=[name])[name].to_pandas().iloc[pos].reset_index(drop=True)
        if k in (53, 20135, 20136, 20137, 28755, 120128, 21023):
            return pd.to_datetime(field)
        if k in (30505, 30515, 30525, 30535):
            return pd.Series(
                np.where(field.notna() & field.astype(str).str.strip().ne(""), 1.0, np.nan)
            )
        values = pd.to_numeric(field)
        if k in traits._SEX_Z:
            values = values.where(d.sample_ok.eq(1))
        return values

    return get


def study_proteins(d, source, fields):
    # Retain only scoring-cohort assay rows. Align after filtering, irrespective of file order.
    blocks = []
    for chunk in pd.read_csv(source / "blood/proteins.csv", chunksize=1000, low_memory=False):
        blocks.append(chunk[chunk.eid.isin(d.eid)])
    t = pd.concat(blocks).set_index("eid", verify_integrity=True)
    t.columns = [re.sub(r"[.\-]", "_", k.lower()) for k in t.columns]
    if not t.columns.is_unique or set(fields) != set(t.columns) or t.empty:
        raise ValueError("Check the full 2,923-assay panel and participant keys")
    positions = pd.Index(d.eid).get_indexer(t.index)
    for f in fields:
        x = np.full(len(d), np.nan)
        x[positions] = pd.to_numeric(t[f]).to_numpy()
        yield f, x


def export(d, source, tmp, demo, parent):
    rows = pd.read_csv(DEFS / "measurements.csv", dtype={"fields": str})
    if not parent:
        rows = rows[rows.reported]
    protein_ids = pd.read_csv(DEFS / "protein.csv").feature.tolist()
    if demo:
        import synthetic

        get = synthetic.simulation(d, rows)
        proteins = synthetic.proteins(d, protein_ids)
    else:
        get = study_get(d, source, parent)
        proteins = study_proteins(d, source, protein_ids)
    jobs = []

    def write(t, family, feature, model="linear", reported=True):
        t = t.dropna()
        t.insert(0, "ix", t.index + 1)
        if not np.isfinite(t.to_numpy(dtype=float)).all() or t.gap.le(0).any():
            raise ValueError("Invalid observation for " + str(feature))
        filename = f"v{len(jobs)}.bin"
        t.to_numpy(dtype="<f8").T.tofile(tmp / filename)
        jobs.append(
            dict(
                family=family,
                feature=feature,
                n=len(t),
                file=filename,
                model=model,
                reported=reported,
                vars="|".join(t.columns),
            )
        )

    for r in rows.to_dict("records"):
        t = traits.extract(r, get)
        when = t.pop("measure_date")
        t["measure_age"] = ((when.dt.year - d.birth_year) * 12 + when.dt.month - d.birth_month) / 12
        k = int(r["fields"].split("+")[0])
        if r["part"] == "nmr" or 30000 <= k <= 30890:
            t = t[d.sample_ok.eq(1)]
        write(t, r["part"], r["fields"], r["model"], r["reported"])
    keep = d.sample_ok.eq(1) & d.interval.gt(0)
    for feature, x in proteins:
        a = pd.DataFrame(dict(x=x, gap=d.interval, measure_age=d.draw_age))
        write(a[keep], "protein", feature)
    pd.DataFrame(jobs).to_csv(tmp / "manifest.csv", index=False)


def summaries(out):
    def read(f):
        return pd.read_csv(out / (f + ".csv"), dtype={"feature": str}).set_index("feature")

    a, b = read("physical"), read("nmr")
    pd.DataFrame(
        [
            dict(
                label=name,
                routine_field=i,
                nmr_field=j,
                routine_n=a.loc[i, "n"],
                nmr_n=b.loc[j, "n"],
                routine_beta_std=a.loc[i, "beta_std"],
                nmr_beta_std=b.loc[j, "beta_std"],
                routine_p_bonf=a.loc[i, "p_bonf"],
                nmr_p_bonf=b.loc[j, "p_bonf"],
            )
            for name, i, j in PAIRS
        ]
    ).to_csv(out / "platform_pairs.csv", index=False)
    particles = []
    for i, size in enumerate(
        "XXL-VLDL XL-VLDL L-VLDL M-VLDL S-VLDL XS-VLDL IDL L-LDL M-LDL S-LDL XL-HDL L-HDL M-HDL S-HDL".split()
    ):
        for j, analyte in enumerate("P L PL C CE FC TG PL C CE FC TG".split()):
            k = str(23481 + 7 * i + j if j < 7 else 23579 + 5 * i + j - 7)
            particles.append(
                dict(
                    subclass=size,
                    analyte=analyte,
                    feature=k,
                    scale="concentration" if j < 7 else "composition",
                    beta_std=b.loc[k, "beta_std"],
                    p_bonf=b.loc[k, "p_bonf"],
                )
            )
    pd.DataFrame(particles).to_csv(out / "subclasses.csv", index=False)
    counts = []
    for tag, k in [("T04", 86), ("T05", 2923), ("T06", 251), ("T09", 70)]:
        t = read(tag)
        main = t[t.model.eq("Main")]
        if len(main) != k or not main.index.is_unique:
            raise ValueError("Incomplete family " + tag)
        score = t.beta.fillna(np.log(t.OR.where(t.OR > 0)))
        retained = (
            np.sign(score)
            .where(t.p_bonf < 0.05)
            .groupby(level=0)
            .agg(["size", "count", "nunique"])
            .eq({"size": 3, "count": 3, "nunique": 1})
            .all(axis=1)
        )
        counts.append(
            dict(
                table=tag,
                tests=k,
                estimated=main.status.eq("ok").sum(),
                significant=(main.p_bonf < 0.05).sum(),
                positive=((main.p_bonf < 0.05) & ((main.beta > 0) | (main.OR > 1))).sum(),
                retained=retained.sum(),
            )
        )
    pd.DataFrame(counts).to_csv(out / "counts.csv", index=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--demo", action="store_true")
    p.add_argument("--parent", action="store_true", help="Rebuild the original 175-outcome screen")
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if a.jobs < 1:
        raise ValueError("At least one worker is required")
    d = pd.read_csv(a.cohort, parse_dates=["mhq_date", "base_date"])
    if d.eid.duplicated().any() or d.eid.isna().any():
        raise ValueError("Invalid scoring keys")
    a.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=a.out) as tmp:
        export(d, a.source, Path(tmp), a.demo, a.parent)
        subprocess.run(
            [
                os.environ.get("RSCRIPT", "Rscript"),
                HERE / "fit.R",
                a.cohort,
                tmp,
                a.out,
                str(a.jobs),
            ],
            check=True,
        )
    summaries(a.out)
    print((a.out / "counts.csv").read_text(), flush=True)


if __name__ == "__main__":
    main()
