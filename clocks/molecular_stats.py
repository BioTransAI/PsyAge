"""Raw molecular age as exposure, PAA (years) as outcome. HC3 covariance."""

import numpy as np
import pandas as pd
from scipy import linalg, stats

CLOCKS = {
    "oh": (
        "Conventional",
        "Brain",
        "Artery",
        "Liver",
        "Immune",
        "Intestine",
        "Lung",
        "Heart",
        "Pancreas",
        "Muscle",
        "Adipose",
        "Kidney",
    ),
    "wen": ("Metabolic", "Hepatic", "Immune", "Endocrine", "Digestive"),
}
CHECKS = {
    "phq9": range(28),
    "gad7": range(22),
    "neuroticism": range(13),
    "self_health": range(1, 5),
}
CONT = ("draw_age", "interval", "sex", "town_index", "bmi")
CAT = ("ethnicity", "education", "employment", "smoking", "region", "fold")
ORD = ("income", "alcohol", "physical_activity")
K = 17


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def design(d, adjust=False):
    """Covariate coding and missing-value rules within each clock's paired sample."""
    cols = [np.ones(len(d))]
    for key in CONT:
        a = d[key].to_numpy(float, copy=True)
        if key in ("bmi", "town_index") and np.isfinite(a).any():
            a[np.isnan(a)] = np.nanmedian(a)
        need(np.isfinite(a).all(), "Invalid covariate: " + key)
        if np.ptp(a) > 0:
            cols.append((a - a.mean()) / a.std(ddof=1))
    for key in CAT + ORD:
        if key in ORD:
            a = d[key].to_numpy(float, copy=True)
            need(
                np.isfinite(a).any() and not np.isinf(a).any(),
                "Invalid category: " + key,
            )
            a[np.isnan(a)] = np.nanquantile(a, 0.5, method="inverted_cdf")
        else:
            a = (
                d[key]
                .astype("string")
                .str.strip()
                .fillna("Missing")
                .replace("", "Missing")
                .to_numpy()
            )
        codes, levels = pd.factorize(a)
        cols.extend((codes == j).astype(float) for j in range(1, len(levels)))
    if adjust:
        # Three scores enter as continuous measures. Health is categorical.
        for key in ("phq9", "gad7", "neuroticism"):
            a = d[key].to_numpy(float)
            if np.ptp(a) > 0:
                cols.append((a - a.mean()) / a.std(ddof=1))
        cols.extend(pd.get_dummies(d.self_health, drop_first=True, dtype=float).to_numpy().T)
    return np.column_stack(cols)


def fit(d, x, adjust=False):
    """Full QR fit with the raw predicted age as the last (unscaled) column."""
    x = np.asarray(x, float)
    y = d.paa.to_numpy(float)
    n = len(y)
    need(
        x.shape == (n,) and np.isfinite(x).all() and np.isfinite(y).all(),
        "Invalid x or y",
    )
    need(n > 2 and np.ptp(y) > 0, "Too few observations or constant outcome")
    q0, r0, _ = linalg.qr(design(d, adjust), mode="economic", pivoting=True)
    rank = int((abs(r0.diagonal()) > 1e-9 * abs(r0[0, 0])).sum())
    df = n - rank - 1
    need(df > 0, "No residual degrees of freedom")
    q, r = linalg.qr(np.column_stack((q0[:, :rank], x)), mode="economic")
    need(abs(r[-1, -1]) > 1e-9 * max(linalg.norm(x), 1), "Collinear clock")
    qt_y = q.T @ y
    beta = qt_y[-1] / r[-1, -1]
    residual = y - q @ qt_y
    hat = np.einsum("ij,ij->i", q, q)
    need(hat.max() < 1 - 1e-10, "Unit leverage")
    need(
        linalg.norm(residual) > 1e-12 * max(linalg.norm(y), 1.0),
        "Zero residual variation",
    )
    se = linalg.norm((q[:, -1] / r[-1, -1]) * residual / (1 - hat))
    need(np.isfinite(se) and se > 0, "Invalid HC3 covariance")
    delta = stats.t.ppf(0.975, df) * se
    wald = (beta / se) ** 2
    p = stats.f.sf(wald, 1, df)
    need(np.isfinite(wald) and 0.0 <= p <= 1.0, "Invalid Wald test")
    adj = min(1.0, p * K)
    sse = residual @ residual
    return {
        "n": n,
        "mean_gap_years": d.interval.mean(),
        "beta": beta,
        "se": se,
        "lower": beta - delta,
        "upper": beta + delta,
        "wald_F": wald,
        "df_residual": df,
        "p": p,
        "K": K,
        "p_bonf": adj,
        "significant": adj < 0.05,
        "partial_r2": qt_y[-1] ** 2 / (sse + qt_y[-1] ** 2),
    }


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    need(
        len(y) > 1
        and y.shape == p.shape
        and np.isfinite(y).all()
        and np.isfinite(p).all()
        and np.ptp(y) > 0
        and np.ptp(p) > 0,
        "Test ages and predictions must be finite and vary",
    )
    mse = np.mean((p - y) ** 2)
    return {
        "n": len(y),
        "MAE": np.mean(abs(y - p)),
        "r": np.corrcoef(y, p)[0, 1],
        "R2": 1 - mse / y.var(),
        "RMSE": np.sqrt(mse),
    }


def analyse(cohort, by_platform, metadata, out):
    """Generate separate accuracy, aligned-sample and main/restricted/extended results."""
    d = cohort.copy()
    d["fold"] = d.fold // 2
    ok = d.sample_ok.eq(1) & d.interval.gt(0) & d.draw_age.between(0.1, 120)
    performance, paired, rows = [], [], []
    for platform, tag in (("Protein", "oh"), ("NMR", "wen")):
        s = by_platform[platform]
        names = CLOCKS[tag]
        need(
            set(s.columns) == set(names) and s.index.isin(d.index).all(),
            "Unexpected clock or ID",
        )
        shared = s.dropna().index
        for clock in names:
            pred = s[clock].dropna()
            met = metrics(d.loc[pred.index, "draw_age"], pred)
            ids = pred.index[ok.loc[pred.index]]
            key = {"platform": platform, "clock": clock}
            performance.append(dict(**key, n_association=len(ids), **met))
            paired.append(dict(**key, **metrics(d.loc[shared, "draw_age"], pred.loc[shared])))
            main = fit(d.loc[ids], pred.loc[ids])
            rows.append(dict(**key, model="Main", **main))
            if main["significant"]:
                matched = d.loc[ids].dropna(subset=list(CHECKS))
                x = pred.loc[matched.index]
                for label in ("Restricted", "Extended"):
                    rows.append(
                        dict(
                            **key,
                            model=label,
                            **fit(matched, x, adjust=label == "Extended"),
                        )
                    )
        paired.append(
            dict(
                platform=platform,
                clock="Psychosocial age",
                **metrics(d.loc[shared, "age"], d.loc[shared, "pred_age"]),
            )
        )
    keys = ["platform", "clock"]
    performance = pd.DataFrame(performance).merge(
        pd.DataFrame(metadata), on=keys, validate="one_to_one"
    )
    need(
        len(performance) == K and performance.n.eq(performance.n_test).all(),
        "Scored sample counts",
    )
    performance = performance.drop(columns="n")
    paired = pd.DataFrame(paired)
    need(
        len(paired) == 19 and paired.groupby("platform").n.nunique().eq(1).all(),
        "Common samples",
    )
    rows = pd.DataFrame(rows)
    performance.to_csv(out / "performance.csv", index=False)
    paired.to_csv(out / "common_sample.csv", index=False)
    rows.to_csv(out / "associations.csv", index=False)
    full = rows.merge(
        performance[keys + ["inputs", "algorithm", "n_nonzero", "n_train", "n_test", "MAE", "r"]],
        on=keys,
        validate="many_to_one",
    )
    matched = (
        paired[keys + ["n", "MAE", "r"]]
        .rename(columns={"n": "n_test"})
        .assign(model="Common sample")
    )
    pd.concat([full, matched], ignore_index=True).to_csv(out / "T08.csv", index=False)
