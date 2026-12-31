"""Fixed 60-item age regressors. All routines receive training-only fitted medians."""

from __future__ import annotations

import json

import numpy as np

LINEAR = ("Ridge", "Huber", "ElasticNet", "LinearSVR")
TREES = ("CatBoost", "LightGBM", "XGBoost")
SKTREES = ("CART", "HistGBR")
NAMES = LINEAR[:2] + TREES + LINEAR[2:] + ("OrdinalGAM",) + SKTREES
SEED = 20261219


def sample(name, number, smoke=False):
    """Index 0 is the reference. Indices 1–99 are the remaining candidates."""
    rng = np.random.default_rng([SEED, NAMES.index(name), number])

    def log(a, b):
        return float(np.exp(rng.uniform(np.log(a), np.log(b))))

    def integer(lo, hi):
        return int(rng.integers(lo, hi + 1))

    if name == "Ridge":
        # 99 points with no duplicate of sklearn's alpha=1.
        return {
            "alpha": float(np.geomspace(1e-4, 1e6, 99)[number - 1])
            if 1 <= number <= 99
            else (1.0 if number == 0 else log(1e-4, 1e6))
        }
    if name == "Huber":
        return (
            {"epsilon": float(rng.uniform(1.05, 2.5)), "alpha": log(1e-6, 10)}
            if number
            else {"epsilon": 1.35, "alpha": 1e-4}
        )
    if name in TREES:
        if smoke:
            return (
                {"iterations": 6, "depth": 3}
                if name == "CatBoost"
                else {"n_estimators": 6, "max_depth": 3}
            )
        if number == 0:
            return {}  # package defaults except device, logging, seed and threads
        if name == "CatBoost":
            return dict(
                iterations=integer(300, 1200),
                depth=integer(4, 8),
                learning_rate=log(0.02, 0.15),
                l2_leaf_reg=log(1, 30),
                random_strength=float(rng.uniform(0, 2)),
            )
        p = dict(
            n_estimators=integer(150, 1000), learning_rate=log(0.02, 0.15), reg_lambda=log(1e-5, 20)
        )
        if name == "LightGBM":
            return dict(p, num_leaves=integer(7, 63), min_child_samples=integer(30, 500))
        return dict(p, tree_method="hist", max_depth=integer(3, 8), min_child_weight=log(1, 100))

    if name == "ElasticNet":
        return (
            dict(alpha=log(1.0e-5, 0.35), l1_ratio=float(rng.uniform(0.02, 0.98))) if number else {}
        )
    if name == "LinearSVR":
        # Primal liblinear is appropriate for n much larger than the feature count.
        return (
            dict(
                C=log(1.0e-5, 2.0),
                epsilon=float(rng.uniform(0.0, 2.5)),
                dual=False,
                loss="squared_epsilon_insensitive",
            )
            if number
            else {}
        )
    if name == "OrdinalGAM":
        return (
            dict(ridge=log(0.05, 5.0e3), smooth=log(0.1, 2.0e4))
            if number
            else dict(ridge=1.0, smooth=1.0)
        )
    if name == "CART":
        return (
            dict(
                max_depth=integer(3, 14),
                min_samples_leaf=integer(15, 800),
                min_samples_split=integer(20, 1800),
                max_features=integer(24, 60),
            )
            if number
            else {}
        )
    if name == "HistGBR":
        if smoke:
            return dict(max_iter=6, max_leaf_nodes=7)
        return (
            dict(
                max_iter=integer(60, 220),
                learning_rate=log(0.035, 0.19),
                max_leaf_nodes=integer(7, 35),
                min_samples_leaf=integer(25, 400),
                l2_regularization=log(0.001, 15),
                max_bins=32,
            )
            if number
            else {}
        )
    raise ValueError(name)


def gam_basis(x, y):
    """Centered level indicators and within-item first-difference penalties.
    Compute all sufficient statistics from a single training fold. No binning
    across subjects, and no test rows or holdout labels enter this calculation.
    """
    levels = [np.unique(v) for v in x.T]
    ends = np.cumsum([len(g) for g in levels])
    size = int(ends[-1])
    if size > 1000:
        raise ValueError("Expected ordered MHQ responses")
    design = np.zeros((len(x), size), dtype=np.float64)
    penalty = np.zeros((size, size), dtype=np.float64)
    idx = np.arange(len(x))
    for j, (g, end) in enumerate(zip(levels, ends)):
        start = end - len(g)
        design[idx, start + np.searchsorted(g, x[:, j])] = 1.0
        if len(g) > 1:
            diff = np.diff(np.eye(len(g)), axis=0) / np.diff(g.astype(float))[:, None]
            penalty[start:end, start:end] = diff.T @ diff
    mean = design.mean(axis=0)
    design -= mean
    my = float(np.mean(y, dtype=np.float64))
    return levels, mean, my, design.T @ design, design.T @ (np.asarray(y, float) - my), penalty


def fit_gam(basis, p):
    from scipy.linalg import solve

    levels, mean, my, gram, rhs, penalty = basis
    a = gram + p["smooth"] * penalty
    a.flat[:: len(a) + 1] += p["ridge"]
    beta = solve(a, rhs, assume_a="pos", check_finite=True)
    terms = []
    start = 0
    for g in levels:
        end = start + len(g)
        b = beta[start:end]
        # Each fitted response function has empirical training mean zero.
        terms.append((g, b - mean[start:end] @ b))
        start = end
    return dict(intercept=my, terms=terms)


def gam_phi(model, x):
    # An unobserved ordered level is linearly interpolated between neighbours,
    # with constant extension at either end. Each column remains one item.
    return np.column_stack([np.interp(x[:, j], g, b) for j, (g, b) in enumerate(model["terms"])])


def fit(name, x, y, p, seed, device, threads, basis=None):
    """Return estimator, transformations and actual hyperparameters."""
    if len(x) < 2 or y.std() == 0 or x.shape != (len(y), 60):
        raise ValueError("Invalid age model training matrix")
    if device != "cpu":
        raise ValueError("This protocol uses CPU estimators")
    if name in LINEAR:
        from sklearn.linear_model import Ridge, HuberRegressor, ElasticNet
        from sklearn.svm import LinearSVR
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if name == "ElasticNet":
            est = ElasticNet(precompute=True, **p)
        elif name == "LinearSVR":
            est = LinearSVR(random_state=seed, **p)
        else:
            est = (Ridge if name == "Ridge" else HuberRegressor)(**p)
        model = make_pipeline(StandardScaler(), est).fit(x.astype(float), y)
        return model, {}, est.get_params()
    if name == "OrdinalGAM":
        return fit_gam(gam_basis(x, y) if basis is None else basis, p), {}, p
    if name in SKTREES:
        from sklearn.tree import DecisionTreeRegressor
        from sklearn.ensemble import HistGradientBoostingRegressor

        est = (
            DecisionTreeRegressor(random_state=seed, **p)
            if name == "CART"
            else HistGradientBoostingRegressor(random_state=seed, early_stopping=False, **p)
        )
        est.fit(x, y)
        return est, {}, est.get_params()
    if name == "CatBoost":
        from catboost import CatBoostRegressor, Pool
        from functools import partial

        extra = dict(task_type="CPU")
        model = CatBoostRegressor(
            **p,
            **extra,
            verbose=False,
            allow_writing_files=False,
            random_seed=seed,
            thread_count=threads,
        )
        # CatBoost 1.2.x uses all cores by default for both ndarray -> Pool
        # and the implicit PredictionValuesChange call at the end of fit.
        # Limit just this instance during training, then restore the native
        # method before prediction, SHAP, or joblib serialization.
        train = Pool(x, label=y, thread_count=threads)
        model.get_feature_importance = partial(model.get_feature_importance, thread_count=threads)
        try:
            model.fit(train)
        finally:
            del model.get_feature_importance
        return model, {}, model.get_all_params()
    if name == "LightGBM":
        from lightgbm import LGBMRegressor

        model = LGBMRegressor(
            **p, n_jobs=threads, device_type=device, random_state=seed, verbosity=-1
        )
        model.fit(x, y)
        return model, {}, model.booster_.params
    if name == "XGBoost":
        from xgboost import XGBRegressor

        model = XGBRegressor(**p, n_jobs=threads, device=device, random_state=seed, verbosity=0)
        model.fit(x, y)
        params = json.loads(model.get_booster().save_config())["learner"]
        return model, {}, params
    raise ValueError(name)


def predict(name, model, scales, x, device, threads):
    if name in LINEAR:
        y = model.predict(x.astype(float))
    elif name == "CatBoost":
        y = model.predict(x, thread_count=threads)
    elif name == "LightGBM":
        y = model.booster_.predict(x, num_threads=threads)
    elif name == "XGBoost":
        y = model.predict(x)
    elif name == "OrdinalGAM":
        y = model["intercept"] + gam_phi(model, x).sum(axis=1)
    elif name in SKTREES:
        y = model.predict(x)
    else:
        raise ValueError(name)
    y = np.asarray(y, dtype=float).reshape(-1)
    if y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError(f"{name} returned invalid predictions")
    return y
