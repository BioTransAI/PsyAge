"""Run a reduced demonstration, refit the fixed configurations or repeat development search."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.model_selection import StratifiedKFold
from .cohort import ROOT, ITEMS, FIELDS, read_frame, prepare, describe
from .learners import sample, fit, predict, NAMES, SEED, gam_basis
from .predict import save, apply


def split(s, k, seed):
    a = np.full(len(s), -1)
    for i, (_, v) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(a, s)):
        a[v] = i
    if (a < 0).any():
        raise ValueError("Incomplete stratified split")
    return a


def partitions(d):
    s = d.sex.to_numpy(int) + 2 * (d.age.to_numpy() // 5).astype(int)
    dev = split(s, 5, SEED) != 0
    cv = np.full(len(s), -1)
    cv[dev] = split(s[dev], 5, SEED + 1)
    return cv, split(s, 10, SEED + 2)


def metrics(y, p):
    if not np.isfinite(p).all():
        raise ValueError("Incomplete predictions")
    return dict(
        n=len(y),
        MAE=np.mean(abs(y - p)),
        r=np.corrcoef(y, p)[0, 1] if np.ptp(p) > 0 else np.nan,
        RMSE=np.sqrt(np.mean((y - p) ** 2)),
    )


def one(x, y, tr, va, name, params, seed, threads, med, basis=None):
    def fill(b):
        z = x[b]
        return np.ascontiguousarray(np.where(np.isnan(z), med, z), dtype=np.float32)

    if not np.isfinite(med).all():
        raise ValueError("At least one item has no observations in the training partition")
    train, test = fill(tr), fill(va)
    estimator, scales, _ = fit(name, train, y[tr], params, seed, "cpu", threads, basis=basis)
    return predict(name, estimator, scales, test, "cpu", threads), estimator, test


def explain(model, z, raw, test, pred, out, threads):
    shap = model.get_feature_importance(
        Pool(z, thread_count=threads), type="ShapValues", thread_count=threads
    )
    np.testing.assert_allclose(shap.sum(1), pred, rtol=1e-7, atol=5e-4)
    t = ITEMS.copy()
    t["observed"] = raw.notna().sum().to_numpy()
    t["missing"] = len(raw) - t.observed
    t["missing_fraction"] = t.missing / len(raw)
    t["skips"] = [
        int((raw.f20414.eq(0) & raw[f].isna()).sum()) if f in ("f20403", "f20416") else None
        for f in FIELDS
    ]
    t["imputed_holdout"] = raw.loc[test].isna().sum().to_numpy()
    t["mean_abs_years"] = np.abs(shap[:, :-1]).mean(axis=0)
    t["share"] = t.mean_abs_years / t.mean_abs_years.sum()
    t["rank"] = t.share.rank(method="first", ascending=False).astype(int)
    t["domain_share"] = t.groupby("domain").share.transform("sum")
    t.sort_values("rank").to_csv(out / "T02.csv", index=False)
    t.groupby("domain").agg(n_items=("field_id", "size"), share=("share", "sum")).to_csv(
        out / "domains.csv"
    )


def run(source, out, mode, threads):
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a fresh output directory")
    raw = read_frame(source)
    demo = mode == "demo"
    if demo:
        from .synthetic import generate
        from io import StringIO

        pd.testing.assert_frame_equal(raw, pd.read_csv(StringIO(generate().to_csv(index=False))))
    d, items, flow = prepare(raw)
    out.mkdir(parents=True, exist_ok=True)
    cv, oof = partitions(d)
    d["cv_fold"], d["fold"] = cv, oof
    describe(d).to_csv(out / "T01.csv", index=False)
    (out / "selection_flow.json").write_text(json.dumps(flow, indent=2) + "\n")
    x = items.to_numpy(np.float32)
    y = d.age.to_numpy(float)
    dev = cv >= 0
    test = ~dev
    config = json.loads((ROOT / "definitions/selected.json").read_text())
    medians = [np.nanmedian(x[dev & (cv != i)], axis=0) for i in range(5)]
    trials = []
    best = {}
    for name in NAMES:
        candidates = (
            [sample(name, k) for k in range(100)]
            if mode == "search"
            else [sample(name, 0, True) if demo else config[name]]
        )
        if name == "LinearSVR" and demo:
            candidates[0]["max_iter"] = 10000
        if len({json.dumps(p, sort_keys=True) for p in candidates}) != len(candidates):
            raise ValueError("Duplicate candidate in " + name)
        basis = [None] * 5
        if name == "OrdinalGAM":
            for i, m in enumerate(medians):
                tr = dev & (cv != i)
                basis[i] = gam_basis(np.where(np.isnan(x[tr]), m, x[tr]), y[tr])
        for num, p in enumerate(candidates):
            t = perf_counter()
            v = np.full(len(y), np.nan)
            for i in range(5):
                tr, va = dev & (cv != i), cv == i
                v[va], _, _ = one(
                    x, y, tr, va, name, p, SEED + 100 + i, threads, medians[i], basis[i]
                )
            row = dict(
                model=name,
                trial=num if mode == "search" else None,
                params=json.dumps(p, sort_keys=True),
                **metrics(y[dev], v[dev]),
                seconds=perf_counter() - t,
            )
            trials.append(row)
            key = (
                row["MAE"],
                -row["r"] if np.isfinite(row["r"]) else np.inf,
                row["seconds"],
                name,
                num,
            )
            if name not in best or key < best[name][0]:
                best[name] = (key, row, p, v[dev].copy())
        print(name, "pooled CV MAE", round(best[name][1]["MAE"], 4), flush=True)
        pd.DataFrame(trials).to_csv(out / "development.csv", index=False)
    winner = min(best, key=lambda name: best[name][0])
    # The manuscript fixed CatBoost after development. Do not silently switch estimands on new data.
    if mode == "search" and (winner != "CatBoost" or best[winner][2] != config["CatBoost"]):
        raise RuntimeError(
            "The search selected a different model. Inspect development.csv. "
            "The fixed protocol is available separately with --mode fixed."
        )
    med = np.nanmedian(x[dev], axis=0)
    comparison = []
    for name, (_, row, p, v) in best.items():
        pred, model, z = one(x, y, dev, test, name, p, SEED + 200, threads, med)
        comparison.append(
            dict(
                model=name,
                cv_best=name == winner,
                locked=name == "CatBoost",
                **{"cv_" + k: row[k] for k in ("n", "MAE", "r", "RMSE")},
                **{"holdout_" + k: q for k, q in metrics(y[test], pred).items()},
            )
        )
        if name == "CatBoost":
            explain(model, z, items, test, pred, out, threads)
            save(
                model,
                med,
                out / "model",
                "synthetic demonstration" if demo else "development refit",
            )
            hold = raw.set_index("eid").loc[d.eid[test]].reset_index()
            np.testing.assert_allclose(
                apply(out / "model", hold).psyage_years, pred, rtol=0, atol=1e-8
            )
            d["evaluation_prediction"] = np.nan
            d.loc[dev, "evaluation_prediction"] = v
            d.loc[test, "evaluation_prediction"] = pred
    pd.DataFrame(comparison).sort_values("cv_MAE").to_csv(out / "T03.csv", index=False)
    pred = np.full(len(y), np.nan)
    folds = []
    for i in range(10):
        tr, va = oof != i, oof == i
        pred[va], _, _ = one(
            x,
            y,
            tr,
            va,
            "CatBoost",
            best["CatBoost"][2],
            SEED + 300 + i,
            threads,
            np.nanmedian(x[tr], axis=0),
        )
        folds.append(dict(fold=i, **metrics(y[va], pred[va])))
    pd.DataFrame(folds).to_csv(out / "scoring_folds.csv", index=False)
    mat = np.column_stack((np.ones(len(d)), y))
    coef = np.linalg.lstsq(mat, pred, rcond=None)[0]
    paa = pred - mat @ coef
    sd = paa.std(ddof=1)
    if not np.isfinite(sd) or sd < 1e-8 or abs(np.corrcoef(y, paa)[0, 1]) > 1e-7:
        raise ValueError("Invalid age residuals")
    d["pred_age"], d["paa"], d["paa_z"] = pred, paa, (paa - paa.mean()) / sd
    d.to_csv(out / "cohort.csv", index=False)
    meta = dict(
        mode=mode,
        cv_best=winner,
        scoring_model="CatBoost",
        intercept=coef[0],
        slope=coef[1],
        sd=sd,
        mean=paa.mean(),
        ddof=1,
        pooled_oof=metrics(y, pred),
    )
    (out / "calibration.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mode", choices=["demo", "fixed", "search"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    opts = parser.parse_args()
    run(opts.source, opts.out, opts.mode, opts.threads)
