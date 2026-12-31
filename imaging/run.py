"""Associations of later brain MRI measures with MHQ1 PAA (Supplementary Table 11).

Reads the frozen scoring cohort and the original UKB flat Parquet. No clock is
trained. Only aggregate statistics, field labels and diagnostics leave memory.
"""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import linalg, stats

HERE = Path(__file__).resolve().parent
K = 870
CONT = ("age", "sex", "town_index", "bmi")
CAT = ("ethnicity", "education", "employment", "smoking", "region")
ORD = ("income", "alcohol", "physical_activity")
SCALES = {
    "phq9": range(28),
    "gad7": range(22),
    "neuroticism": range(13),
    "self_health": range(1, 5),
}
MODES = ("primary", "matched_base", "matched_four")
OUTCOMES = (
    "sd_outcome",
    "beta",
    "se",
    "lower",
    "upper",
    "beta_sd",
    "lower_sd",
    "upper_sd",
    "partial_r2",
    "df_residual",
    "p",
    "p_bonf",
    "significant",
)
NULL = ("", "na", "nan", "nat", "none", "null", "<na>", "n/a")


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def catalogue():
    df = pd.read_csv(HERE.parent / "definitions" / "mri.csv", keep_default_na=False)
    check(
        len(df) == K and df.feature.is_unique and 25000 not in df.feature.values,
        "Expected 870 distinct outcomes, excluding field 25000",
    )
    head = {"Normalised": "UKB_normalised", "Adjusted": "adjust_25000", "": "not_volumetric"}
    for k, domain, title, units, mode in df.itertuples(index=False):
        yield dict(
            field_id=k,
            title=title,
            domain=domain,
            source_units="mm3" if mode else units,
            units=units,
            transform="log1p" if k == 25781 else "identity",
            head_size=head[mode],
        )


def text_values(arr):
    s = pd.Series(arr, dtype="string[pyarrow]").reset_index(drop=True).str.strip()
    return s.mask(s.str.lower().isin(NULL))


def numeric(arr):
    """Return values and count malformed/nonfinite observations. Do not impute."""
    if pa.types.is_integer(arr.type) or pa.types.is_floating(arr.type):
        vals = pc.cast(arr, pa.float64()).to_numpy(zero_copy_only=False)
        bad = np.isinf(vals)
    else:
        s = text_values(arr)
        vals = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        bad = s.notna().to_numpy() & ~np.isfinite(vals)
    return np.where(bad, np.nan, vals), int(bad.sum())


def dates(arr):
    s = text_values(arr).str.replace("/", "-", regex=False)
    s = s.str.replace(r"^(\d{8})\.0+$", r"\1", regex=True)
    s = s.str.replace(r"^(\d{4})(\d\d)(\d\d)$", r"\1-\2-\3", regex=True)
    s = s.str.replace(r"^(\d{4}-\d{1,2}-\d{1,2})[ T]\d{1,2}:\d{2}.*$", r"\1", regex=True)
    d = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    d = d.mask(d <= pd.Timestamp("1900-01-01"))
    return d, int((s.notna() & d.isna()).sum())


def subjects(path):
    cols = ["eid", "mhq_date", "paa", "paa_z", *CONT, *CAT, *ORD, *SCALES]
    d = pd.read_csv(
        path, usecols=cols, dtype={"eid": str}, low_memory=False, float_precision="round_trip"
    )
    check(
        len(d) > 2 and d.eid.str.fullmatch("[1-9][0-9]*", na=False).all() and d.eid.is_unique,
        "Invalid or duplicate participant IDs",
    )
    d["mhq_date"] = pd.to_datetime(d.mhq_date, errors="raise", format="%Y-%m-%d")
    for k in ("paa", "paa_z", *CONT, *ORD, *SCALES):
        d[k] = pd.to_numeric(d[k], errors="raise").astype(float)
        check(not np.isinf(d[k]).any(), "Infinite value in " + k)
    check(
        d.mhq_date.notna().all()
        and d.sex.isin([0, 1]).all()
        and d.age.gt(0).all()
        and d.paa.notna().all()
        and d.paa.std() > 0
        and np.allclose(d.paa_z, (d.paa - d.paa.mean()) / d.paa.std(ddof=1), rtol=0, atol=1e-7),
        "Check full-cohort PAA scale, age, sex and MHQ date",
    )
    for key, valid in SCALES.items():
        check(d[key].dropna().isin(valid).all(), "Invalid score for " + key)
    check(d[[*CONT, *CAT, *ORD]].notna().all().all(), "Core covariates must be complete")
    for key in CAT:
        d[key] = d[key].astype("string").str.strip()
    return d


def align(pf, cohort, names):
    ids = [name for name in names if name.lower() == "eid"]
    check(
        len(ids) == 1 and len(set(names)) == len(names),
        "Parquet schema requires unique headers and eid",
    )
    s = text_values(pf.read(columns=ids, use_threads=False)[ids[0]])
    s = s.str.replace(r"\.0+$", "", regex=True)
    check(s.str.fullmatch("[0-9]+", na=False).all(), "Invalid source IDs")
    ix = pd.Index(s.astype("int64"))
    check(ix.is_unique and ix.min() > 0, "Duplicate or invalid source IDs")
    pos = ix.get_indexer(cohort.eid.astype("int64"))
    check((pos >= 0).all(), f"Missing source records for {(pos < 0).sum()} scored participants")
    return pos


def visits(pf, cohort, names, pos):
    """Align dates, sites and T1 scaling factors to the same individual and visit."""
    cols = [f"f{k}_{j}_0" for j in (2, 3) for k in (53, 54, 25000)]
    mhq = "f20400_0_0"
    available = [key for key in cols + [mhq] if key in names]
    check(
        any(f"f53_{j}_0" in names and f"f54_{j}_0" in names for j in (2, 3)),
        "Missing paired imaging date and site columns",
    )
    tab = pf.read(columns=available).take(pa.array(pos))
    if mhq in names:
        ref, _ = dates(tab[mhq])
        check(ref.eq(cohort.mhq_date).all(), "MHQ dates differ between inputs")
    qc = {"mhq_dates_crosschecked": mhq in names, "missing_metadata": sorted(set(cols) - names)}
    gap = np.full((2, len(cohort)), np.nan)
    site = np.full_like(gap, np.nan)
    head = np.full_like(gap, np.nan)
    for j in (2, 3):
        date_id, site_id, scale_id = [f"f{k}_{j}_0" for k in (53, 54, 25000)]
        invalid_date = invalid_site = invalid_head = 0
        if date_id in names:
            scan, invalid_date = dates(tab[date_id])
            gap[j - 2] = (scan - cohort.mhq_date).dt.days.to_numpy(float)
        if site_id in names:
            s, invalid_site = numeric(tab[site_id])
            ok = (s > 0) & (s == np.floor(s))
            site[j - 2] = np.where(ok, s, np.nan)
            invalid_site += int((np.isfinite(s) & ~ok).sum())
        if scale_id in names:
            h, invalid_head = numeric(tab[scale_id])
            head[j - 2] = np.where(h > 0, h, np.nan)
            invalid_head += int((h <= 0).sum())
        g = gap[j - 2]
        qc[f"instance_{j}"] = dict(
            n_after=int((g > 0).sum()),
            n_same_day=int((g == 0).sum()),
            n_before=int((g < 0).sum()),
            n_invalid_date=invalid_date,
            n_invalid_site=invalid_site,
            n_invalid_head=invalid_head,
        )
    keep = (gap > 0).any(axis=0)
    qc["n_any_later_visit"] = int(keep.sum())
    return (
        cohort.loc[keep].reset_index(drop=True),
        pa.array(pos[keep]),
        gap[:, keep],
        site[:, keep],
        head[:, keep],
        qc,
    )


class NotEstimable(Exception):
    pass


def nuisance(d, interval, site, head, adjust):
    """Encode covariates within the outcome-specific sample."""
    columns = [np.ones(len(d))]

    def cont(x):
        if not np.isfinite(x).all():
            raise NotEstimable("invalid_covariate")
        if np.ptp(x) > 0:
            columns.append((x - x.mean()) / x.std(ddof=1))

    def cat(x):
        code, levels = pd.factorize(x)
        if (code < 0).any():
            raise NotEstimable("missing_category")
        columns.extend((code == k).astype(float) for k in range(1, len(levels)))

    for name in CONT:
        x = d[name].to_numpy(float, copy=True)
        cont(x)
    for name in CAT:
        cat(d[name])
    for name in ORD:
        x = d[name].to_numpy(float, copy=True)
        cat(x)
    cont(interval)
    cat(site)
    if head is not None:
        cont(head)
    if adjust:
        for name in ("phq9", "gad7", "neuroticism"):
            cont(d[name].to_numpy(float))
        cat(d.self_health)
    return np.column_stack(columns)


def projection(w, x):
    """Partial regression with full-model leverage, cached across like MRI samples."""
    q, r, _ = linalg.qr(w, mode="economic", pivoting=True)
    rank = int(np.count_nonzero(np.abs(np.diag(r)) > 1e-9 * abs(r[0, 0])))
    df = len(x) - rank - 1
    if df < 1:
        raise NotEstimable("no_residual_df")
    q = q[:, :rank]
    z = x - q @ (q.T @ x)
    norm = linalg.norm(z)
    if norm < 1e-6 * max(1.0, linalg.norm(x)):
        raise NotEstimable("collinear_paa")
    leverage = np.einsum("ij,ij->i", q, q) + (z / norm) ** 2
    if leverage.max() >= 1 - 1e-10:
        raise NotEstimable("unit_leverage_HC3")
    return q, z, (z @ z), leverage, df, stats.t.ppf(0.975, df)


def regress(y, projected):
    q, z, zz, leverage, df, critical = projected
    sy = y.std(ddof=1)
    if not np.isfinite(sy) or sy <= 0:
        raise NotEstimable("no_variation")
    y = y - y.mean()
    v = y - q @ (q.T @ y)
    beta = z @ v / zz
    u = v - z * beta
    if linalg.norm(u) <= 1e-12 * linalg.norm(y):
        raise NotEstimable("zero_residual_variance")
    se = linalg.norm((z / zz) * (u / (1 - leverage)))
    if not np.isfinite(se) or se <= 0:
        raise NotEstimable("undefined_se")
    lower, upper = beta - critical * se, beta + critical * se
    p = stats.f.sf((beta / se) ** 2, 1, df)
    check(np.isfinite([beta, lower, upper, p]).all() and 0 <= p <= 1, "Invalid HC3 test")
    adj = min(1.0, p * K)
    return dict(
        sd_outcome=sy,
        beta=beta,
        se=se,
        lower=lower,
        upper=upper,
        beta_sd=beta / sy,
        lower_sd=lower / sy,
        upper_sd=upper / sy,
        partial_r2=beta**2 * zz / (v @ v),
        df_residual=df,
        p=p,
        p_bonf=adj,
        significant=adj < 0.05,
    )


def run(args):
    check(args.jobs >= 1, "--jobs must be positive")
    pa.set_cpu_count(args.jobs)
    check(not args.out.exists() or not any(args.out.iterdir()), "Choose an empty output directory")
    fields = list(catalogue())
    cohort = subjects(args.cohort)
    qc = dict(
        mode="synthetic" if args.demo else "research",
        n_cohort=len(cohort),
        paa_sd_years=float(cohort.paa.std(ddof=1)),
        K=K,
        threshold=0.05 / K,
        model="OLS HC3, two-sided t / equivalent Wald F",
        exposure="PAA per SD of the full scoring cohort",
        outcome="First strictly post-MHQ1 valid MRI measure at instance 2 or 3; ties use 2",
        covariates=[*CONT, *CAT, *ORD, "gap_years", "imaging_site"],
        head_size="Concurrent 25000 for unnormalised volumes only",
        transformation="25781 only: natural log(1 + WMH volume in mm3). Zeros retained.",
        sensitivity="Complete cases for all four scales. matched_four adds PHQ9, GAD7, "
        "neuroticism and categorical self-rated health to matched_base.",
        correction="Bonferroni over all 870 planned tests in each model, including "
        "unavailable measures. Only primary is used for discovery.",
    )
    pf = pq.ParquetFile(synthetic(cohort, fields) if args.demo else args.source)
    names = pf.schema_arrow.names
    pos = align(pf, cohort, names)
    names = set(names)
    data, target, gap, site, head, diagnostics = visits(pf, cohort, names, pos)
    qc.update(diagnostics)
    complete = data[list(SCALES)].notna().all(axis=1).to_numpy()
    any_mri = np.zeros(len(data), dtype=bool)
    registered = np.zeros_like(any_mri)
    usable = (gap > 0) & np.isfinite(site)
    print(
        f"MRI | Scoring cohort {len(cohort)} participants, with later visit dates {len(data)} participants",
        flush=True,
    )

    @lru_cache(maxsize=8)
    def design(key, use_scale, adjust):
        idx = np.frombuffer(key, dtype=np.uint8)
        i = np.flatnonzero(idx)
        visits_ix = (idx[i] - 2, i)
        frame = data.iloc[i]
        interval = gap[visits_ix] / 365.2425
        summary = dict(
            n=len(i),
            n_i2=int((idx == 2).sum()),
            n_i3=int((idx == 3).sum()),
            mean_gap_years=float(interval.mean()) if len(i) else np.nan,
            median_gap_years=float(np.median(interval)) if len(i) else np.nan,
            n_sites=int(np.unique(site[visits_ix]).size),
        )
        try:
            if len(i) < 3:
                raise NotEstimable("no_eligible" if not len(i) else "too_few")
            w = nuisance(
                frame, interval, site[visits_ix], head[visits_ix] if use_scale else None, adjust
            )
            return visits_ix, summary, projection(w, frame.paa_z.to_numpy(float)), "ok"
        except NotEstimable as error:
            return visits_ix, summary, None, str(error)

    records = []
    # Read only the requested columns, in bounded blocks. Reuse the eid permutation.
    block = 10
    for start in range(0, K, block):
        batch = fields[start : start + block]
        cols = [f"f{f['field_id']}_{j}_0" for f in batch for j in (2, 3)]
        available = [name for name in cols if name in names]
        tab = (
            pf.read(columns=available, use_threads=args.jobs > 1).take(target)
            if available
            else None
        )
        for f in batch:
            vals = np.full_like(gap, np.nan)
            missing, invalid = [], 0
            for j in (2, 3):
                key = f"f{f['field_id']}_{j}_0"
                if key not in names:
                    missing.append(str(j))
                    continue
                y, bad = numeric(tab[key])
                invalid += bad
                if f["source_units"] == "mm3":
                    invalid += int((y < 0).sum())
                    y = np.where(y >= 0, y, np.nan)
                vals[j - 2] = y
            later = (gap > 0) & np.isfinite(vals)
            any_mri |= later.any(axis=0)
            use_scale = f["head_size"] == "adjust_25000"
            valid = usable & later
            if use_scale:
                valid &= np.isfinite(head)
            which = np.where(
                valid[0] & (~valid[1] | (gap[0] <= gap[1])), 2, np.where(valid[1], 3, 0)
            ).astype(np.uint8)
            registered |= which > 0
            paired = np.where(complete, which, 0).astype(np.uint8).tobytes()
            for model in MODES:
                key = which.tobytes() if model == "primary" else paired
                ij, info, fit, status = design(key, use_scale, model == "matched_four")
                row = dict(
                    **f,
                    model=model,
                    **info,
                    K=K,
                    n_later=int(later.any(axis=0).sum()),
                    n_invalid_values=invalid,
                    missing_instances="|".join(missing),
                    **dict.fromkeys(OUTCOMES, np.nan),
                )
                y = vals[ij]
                if f["transform"] == "log1p":
                    if model == "primary" and len(y) >= 10:
                        qc["wmh_raw_mm3"] = dict(
                            n=len(y),
                            n_zero=int((y == 0).sum()),
                            mean=float(y.mean()),
                            median=float(np.median(y)),
                            p95=float(np.quantile(y, 0.95)),
                        )
                    y = np.log1p(y)
                if len(missing) == 2:
                    status = "missing_field"
                elif fit is not None:
                    try:
                        row.update(regress(y, fit))
                    except NotEstimable as error:
                        status = str(error)
                row["status"] = status
                records.append(row)
        del tab
        if (start + block) % 100 == 0 or start + block >= K:
            print(f"MRI | Completed {min(start + block, K)}/{K} fields", flush=True)
    design.cache_clear()
    pf.close()
    result = pd.DataFrame(records)
    check(
        len(result) == K * 3
        and not result.duplicated(["model", "field_id"]).any()
        and result.n.eq(result.n_i2 + result.n_i3).all()
        and (result.n <= result.n_later).all()
        and result.status.eq("ok").equals(result.p.notna()),
        "Invalid MRI results",
    )
    a = result.loc[result.model.eq("primary")]
    b = result.loc[result.model.ne("primary")]
    check(
        b.groupby("field_id").n.nunique().eq(1).all()
        and b.groupby("field_id").n.min().le(a.set_index("field_id").n).all(),
        "Restricted and extended samples differ",
    )
    qc.update(
        n_any_post_mri=int(any_mri.sum()),
        n_any_eligible=int(registered.sum()),
        n_any_matched=int((registered & complete).sum()),
        n_fields_missing_instances=int(a.missing_instances.ne("").sum()),
        models={
            m: dict(
                status=g.status.value_counts().to_dict(),
                n_significant=int(g.p_bonf.lt(0.05).sum()),
                n_estimated=int(g.p.notna().sum()),
            )
            for m, g in result.groupby("model")
        },
    )
    if args.demo:
        demo_checks(result, qc, len(cohort))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in (("brain.csv", a), ("brain_sensitivity.csv", b), ("brain_qc.json", qc)):
        tmp = args.out / ("." + name + f".{os.getpid()}.tmp")
        try:
            if name.endswith(".json"):
                tmp.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n", encoding="utf8")
            else:
                with np.errstate(invalid="ignore"):
                    table.to_csv(tmp, index=False)
            os.replace(tmp, args.out / name)
        finally:
            tmp.unlink(missing_ok=True)
    print(
        f"MRI | Eligible {registered.sum()} participants, primary models estimable {a.p.notna().sum()}/{K} fields, "
        f"passing Bonferroni correction {a.p_bonf.lt(0.05).sum()} fields",
        flush=True,
    )


def synthetic(cohort, fields):
    """Generate both visits in memory, including same-day and missing visits."""
    n = len(cohort)
    check(
        n == 900 and set(cohort.eid.astype(str)) == set(map(str, range(1, 901))),
        "Use the small synthetic scoring cohort for --demo",
    )
    rng = np.random.default_rng(4241)
    columns = {"eid": cohort.eid, "f20400_0_0": cohort.mhq_date}
    for j in (2, 3):
        lag = rng.integers(70, 1300, n) + (j - 2) * 1300
        lag[:4] = [0, -10, 20, 30] if j == 2 else [-5, 10, 20, 10]
        dates0 = cohort.mhq_date + pd.to_timedelta(lag, unit="D")
        head = rng.uniform(0.8, 1.2, n)
        head[4] = np.nan
        columns[f"f53_{j}_0"] = dates0
        columns[f"f54_{j}_0"] = rng.integers(1, 5, n)
        columns[f"f25000_{j}_0"] = head
        for f in fields:
            k = f["field_id"]
            if k == 25781:
                y = rng.lognormal(6, 0.9, n)
                y[2] = 0 if j == 2 else 20
            elif f["source_units"] == "mm3":
                y = rng.uniform(200, 20000, n)
            else:
                y = rng.normal(1.0, 0.1, n)
            if k == 25001 and j == 2:
                y[5] = np.nan
            columns[f"f{k}_{j}_0"] = y
    table = pa.table(columns).take(pa.array(rng.permutation(n)))
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression=None)
    return pa.BufferReader(sink.getvalue())


def demo_checks(results, qc, n):
    primary = results.query("model == 'primary'").set_index("field_id")
    check(len(results) == 2610 and results.status.eq("ok").all(), "Incomplete MRI demonstration")
    check(qc["wmh_raw_mm3"]["n_zero"] == 1, "Verify same-day tie handling for MRI visits")
    check(
        primary.loc[25001, "n"] == n - 1 and primary.loc[25001, "n_i3"] == 3,
        "Check date order and missing first visit",
    )
    check(
        primary.loc[25002, "n"] == n - 2 and primary.loc[25002, "n_i3"] == 2,
        "Check concurrent head-size adjustment",
    )
    np.testing.assert_allclose(results.p_bonf, np.minimum(1.0, K * results.p))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("source", type=Path, help="Imaging Parquet or - for --demo")
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.demo != (str(args.source) == "-"):
        parser.error("Use - in place of the imaging file in --demo mode only")
    run(args)
