"""Fit twelve protein and five metabolic clocks on non-PsyAge participants."""

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LassoCV, lasso_path
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import MinMaxScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .molecular_stats import need
else:
    from molecular_stats import need

EXTRA = ["pcolce", "amy2b", "ctss", "cst1", "npm1", "glipr1", "tacstd2"]
DIMS = {
    "Conventional": 2916,
    "Brain": 112,
    "Artery": 14,
    "Liver": 79,
    "Immune": 118,
    "Intestine": 31,
    "Lung": 11,
    "Heart": 8,
    "Pancreas": 27,
    "Muscle": 19,
    "Adipose": 5,
    "Kidney": 8,
}
SIZES = {
    "Hepatic": 22,
    "Metabolic": 107,
    "Endocrine": 52,
    "Immune": 17,
    "Digestive": 14,
}
LINEAR = ("Hepatic", "Metabolic")
GRID = np.logspace(-6, 2, 17)


def knn(x, train, batch=192):
    """Training-only uniform KNN with nan-Euclidean distance.

    Use block products, not a full n*n distance matrix. Potential donors and
    distances always refer to original observed entries, never filled entries.
    Rank a subset first and expand when a specific assay has fewer than k donors.
    """
    ref = x[train]
    mu, sd = np.nanmean(ref, axis=0), np.nanstd(ref, axis=0)
    need(
        np.all(np.isfinite(sd) & (sd > 0)),
        "Constant or entirely missing protein in training",
    )
    k = math.isqrt(len(ref))
    z = (x - mu) / sd
    ref -= mu
    ref /= sd
    rf = np.isfinite(ref).astype(float)
    np.nan_to_num(ref, copy=False, nan=0.0)
    sq = ref**2
    rows = np.flatnonzero(np.isnan(z).any(axis=1))
    for start in range(0, len(rows), batch):
        rr = rows[start : start + batch]
        q = z[rr]
        valid = np.isfinite(q).astype(float)
        np.nan_to_num(q, copy=False, nan=0.0)
        den = valid @ rf.T
        dist = (q * q) @ rf.T
        dist += valid @ sq.T
        dist -= 2 * (q @ ref.T)
        np.maximum(dist, 0, out=dist)
        np.divide(dist, den, out=dist, where=den > 0)
        dist[den == 0] = np.inf
        # The constant p and square root do not change the ordering.
        for i, row in enumerate(rr):
            absent = np.flatnonzero(valid[i] == 0)
            size = min(len(ref), max(k + 32, k * 2))
            while True:
                chosen = np.argpartition(dist[i], size - 1)[:size]
                donors = chosen[np.argsort(dist[i, chosen], kind="stable")]
                donors = donors[np.isfinite(dist[i, donors])]
                ix = np.ix_(donors, absent)
                mask = rf[ix].astype(bool)
                counts = mask.sum(0)
                if (counts >= k).all() or size == len(ref):
                    break
                size = min(size * 2, len(ref))
            mask &= np.cumsum(mask, axis=0, dtype=np.int32) <= k
            z[row, absent] = (ref[ix] * mask).sum(0) / np.maximum(np.minimum(counts, k), 1)
    need(np.isfinite(z).all(), "Protein imputation failed")
    return z, mu, sd


def refit(x, age, demo=False):
    cv = LassoCV(
        alphas=np.logspace(-3, 1, 8 if demo else 100),
        cv=5,
        tol=0.01,
        max_iter=5000,
        n_jobs=1,
        precompute="auto",
    ).fit(x, age)
    raw = -cv.mse_path_.mean(1)
    need(np.isfinite(raw).all(), "Invalid CV losses")
    s = (raw - raw.min()) / max(float(np.ptp(raw)), 1e-12)
    choice = np.flatnonzero(np.gradient(s) > 0)
    if not len(choice):
        choice = np.arange(len(s))
    j = choice[np.argmin(abs(s[choice] - 0.95))]
    fit = Lasso(alpha=cv.alphas_[j], tol=0.01, max_iter=5000).fit(x, age)
    return fit, {"alpha": fit.alpha, "n_nonzero": int(np.count_nonzero(fit.coef_))}


def gm(x):
    return float(10 ** np.mean(np.log10(x)))


def linear_split(x, y, it, seed):
    """Select a penalty within an 80% training subsample."""
    choices = []
    for u, v in KFold(10, shuffle=True, random_state=seed).split(it):
        tr, va = it[u], it[v]
        # Advanced indexing gives an independent array, safe to scale in place.
        s = MinMaxScaler(copy=False)
        tx = s.fit_transform(x[tr])
        xm, ym = tx.mean(0), y[tr].mean()
        tx -= xm
        grid, w, _ = lasso_path(
            np.asfortranarray(tx),
            y[tr] - ym,
            alphas=GRID[::-1].copy(),
            precompute=True,
            tol=1e-6,
            max_iter=20000,
            copy_X=False,
        )
        mae = abs((s.transform(x[va]) - xm) @ w + ym - y[va, None]).mean(0)
        need(np.isfinite(mae).all(), "Invalid Lasso MAE")
        choices.append(grid[::-1][np.argmin(mae[::-1])])
    return gm(choices)


def neural_predict(x, y, xt, seed, epochs, device, stop=None):
    """Early stop only for internal folds. A final refit runs a fixed epoch count."""
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)

    def tensor(z):
        return torch.as_tensor(z, dtype=torch.float32, device=device)

    s = MinMaxScaler()
    a, b = tensor(s.fit_transform(x)), tensor(y)
    if stop is not None:
        val, t = tensor(s.transform(stop[0])), tensor(stop[1])
    m = nn.Sequential(
        nn.Linear(x.shape[1], 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    ).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=1e-4, weight_decay=1e-4)
    best, state, be = float("inf"), None, 0
    for ep in range(1, epochs + 1):
        m.train()
        for g in torch.randperm(len(y), device=device).split(64):
            opt.zero_grad(set_to_none=True)
            loss = (m(a[g]).ravel() - b[g]).abs().mean()
            loss.backward()
            opt.step()
        if stop is None:
            continue
        m.eval()
        with torch.no_grad():
            score = (m(val).ravel() - t).abs().mean().item()
        need(np.isfinite(score), "Invalid validation loss")
        if score < best:
            best, be = score, ep
            state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        if ep - be >= 30:
            break
    if stop is not None:
        need(state is not None, "No early-stopping checkpoint")
        m.load_state_dict(state)
    m.eval()
    with torch.no_grad():
        p = (
            torch.cat(
                [m(tensor(s.transform(xt[k : k + 4096]))).ravel() for k in range(0, len(xt), 4096)]
            )
            .cpu()
            .numpy()
        )
    return p, be if stop is not None else epochs, m, s


def seed_for(name):
    return 20261221 + list(SIZES).index(name) * 1000


def predict_saved(path, frame):
    """Predict from complete feature columns. No reference donors are serialized."""
    with np.load(path, allow_pickle=False) as z:
        x = frame.loc[:, z["features"].tolist()].to_numpy(float)
        need(np.isfinite(x).all(), "Complete inputs required for standalone scoring")
        return _forward(z, (x - z["center"]) / z["scale"])


def _forward(state, x):
    if "coef" in state:
        return x @ state["coef"] + state["intercept"]
    x = x.astype("float32")
    for layer in (0, 2, 4):
        x = x @ state[f"{layer}.weight"].T + state[f"{layer}.bias"]
        if layer != 4:
            x = np.maximum(0.0, x)
    return x.ravel()


def save_model(path, model, features, center, scale, demo, transformed, predictions):
    if isinstance(model, Lasso):
        weights = {"coef": model.coef_, "intercept": model.intercept_}
    else:
        weights = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    np.savez_compressed(
        path,
        features=np.array(features, dtype=str),
        center=center,
        scale=scale,
        source="synthetic" if demo else "restricted",
        **weights,
    )
    # Verify on fitted inputs, which may include locally imputed protein values.
    with np.load(path, allow_pickle=False) as state:
        np.testing.assert_allclose(
            _forward(state, transformed[:64]), predictions[:64], rtol=2e-5, atol=1e-5
        )


def protein_clocks(frame, train_ages, panels, out, demo):
    """Participant QC uses all assays. Feature QC precedes shared training-only KNN."""
    names = panels.assay.tolist()
    cols = names + EXTRA
    x = frame.loc[:, cols].to_numpy(float)
    need(not np.isinf(x).any(), "Non-finite NPX")
    keep = np.isnan(x).sum(axis=1) <= 1000
    ids = frame.index[keep]
    n = len(ids)
    counts = np.isnan(x[keep]).sum(axis=0)
    eligible = (np.arange(len(cols)) < len(names)) & (5 * counts <= n)
    pd.DataFrame({"assay": cols, "n": n, "missing": counts, "retained": eligible}).to_csv(
        out / "protein_qc.csv", index=False
    )
    panels = panels.loc[eligible[: len(names)]]
    x = np.ascontiguousarray(x[np.ix_(keep, eligible)])
    train = ids.isin(train_ages.index)
    need(train.sum() >= 15 and (~train).sum() >= 2, "Insufficient protein participants")
    y = train_ages.loc[ids[train]].to_numpy(float)
    need(np.ptp(y) > 0, "Training ages must vary")
    with threadpool_limits(limits=4, user_api="blas"):
        z, mu, sd = knn(x, train)
    del x
    scores = pd.DataFrame(index=ids[~train])
    meta = []
    with threadpool_limits(limits=1):
        for name in DIMS:
            idx = (
                np.arange(len(panels))
                if name == "Conventional"
                else np.flatnonzero(panels.organ == name)
            )
            need(len(idx) > 0, "No eligible assay for " + name)
            fit, info = refit(z[np.ix_(train, idx)], y, demo)
            xt = z[np.ix_(~train, idx)]
            scores[name] = fit.predict(xt)
            save_model(
                out / "models" / f"protein_{name}.npz",
                fit,
                panels.assay.iloc[idx].tolist(),
                mu[idx],
                sd[idx],
                demo,
                xt,
                scores[name].to_numpy(),
            )
            meta.append(
                dict(
                    platform="Protein",
                    clock=name,
                    inputs=len(idx),
                    algorithm="Lasso",
                    n_train=len(y),
                    n_test=len(xt),
                    k=math.isqrt(len(y)),
                    **info,
                )
            )
    return scores, meta


def metabolic_clocks(frame, train_ages, panels, out, demo, device):
    """Use released baseline NMR values. Determine completeness for each clock."""
    names = ("f" + panels.field_id.astype(str)).tolist()
    raw = frame[names].to_numpy(float)
    need(
        not np.any(raw < 0) and not np.isinf(raw).any(),
        "Negative or infinite concentration",
    )
    train = frame.index.isin(train_ages.index)
    scores = pd.DataFrame(index=frame.index[~train])
    meta = []
    with threadpool_limits(limits=1):
        for name in SIZES:
            cols = np.flatnonzero(panels[name].eq(1))
            valid = np.isfinite(raw[:, cols]).all(axis=1)
            tr, te = valid & train, valid & ~train
            need(tr.sum() >= 20 and te.sum() >= 2, "Insufficient complete rows: " + name)
            x, xt = raw[np.ix_(tr, cols)], raw[np.ix_(te, cols)]
            y = train_ages.loc[frame.index[tr]].to_numpy(float)
            need(np.ptp(y) > 0, "Training ages must vary")
            seed = seed_for(name)
            if name in LINEAR:
                cv = ShuffleSplit(2 if demo else 50, test_size=0.2, random_state=seed)
                penalties = [
                    linear_split(x, y, it, seed + j + 1) for j, (it, _) in enumerate(cv.split(x))
                ]
                alpha = gm(penalties)
                s = MinMaxScaler()
                m = Lasso(alpha=alpha, tol=1e-6, max_iter=50000, precompute=True, copy_X=False)
                m.fit(s.fit_transform(x), y)
                pred = m.predict(s.transform(xt))
                info = {
                    "algorithm": "Lasso",
                    "alpha": alpha,
                    "n_nonzero": int(np.count_nonzero(m.coef_)),
                    "penalties": " ".join(map(str, penalties)),
                }
            else:
                cv = KFold(5, shuffle=True, random_state=seed)
                epochs = []
                for j, (pool, iv) in enumerate(cv.split(x)):
                    pool = np.random.default_rng(seed + j + 10).permutation(pool)
                    stop, it = np.split(pool, [max(2, len(pool) // 10)])
                    _, best, _, _ = neural_predict(
                        x[it],
                        y[it],
                        x[iv],
                        seed + j,
                        2 if demo else 1500,
                        device,
                        stop=(x[stop], y[stop]),
                    )
                    epochs.append(best)
                n_epochs = int(np.median(epochs))
                pred, _, m, s = neural_predict(x, y, xt, seed + 100, n_epochs, device)
                info = {
                    "algorithm": "MLP",
                    "refit_epochs": n_epochs,
                    "best_epochs": " ".join(map(str, epochs)),
                    "device": device,
                }
            # Invert scikit-learn's affine transform for a shared scoring convention.
            save_model(
                out / "models" / f"nmr_{name}.npz",
                m,
                np.array(names)[cols],
                -s.min_ / s.scale_,
                1 / s.scale_,
                demo,
                s.transform(xt),
                pred,
            )
            scores.loc[frame.index[te], name] = pred
            meta.append(
                dict(
                    platform="NMR",
                    clock=name,
                    inputs=len(cols),
                    seed=seed,
                    n_train=len(y),
                    n_test=len(xt),
                    **info,
                )
            )
    return scores.dropna(how="all"), meta
