"""Compare aggregate research outputs with selected manuscript checkpoints (Tables 1–13).

Run after the study pipeline. No individual records or models are opened. Checks
use exact counts, reported rounding for estimates and unrounded P for decisions.
A difference calls for investigation, never replacement of a fitted result.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def need(ok, message):
    if not ok:
        raise ValueError(message)


def match(label, actual, expected, digits=3):
    actual, expected = np.asarray(actual, float), np.asarray(expected, float)
    if actual.shape != expected.shape or not np.allclose(
        actual, expected, rtol=0, atol=0.5 * 10 ** (-digits)
    ):
        raise ValueError(f"{label} expected {expected.tolist()}, observed {actual.tolist()}")


def correction(d, k, raw="p", adj="p_bonf"):
    need(
        d[raw].dropna().between(0, 1).all()
        and np.allclose(
            d[adj], np.minimum(1.0, d[raw] * k), rtol=1e-7, atol=1e-300, equal_nan=True
        ),
        f"Incorrect multiplicity adjustment in {adj}",
    )


def age(folder, meta):
    flow = json.loads((folder / "selection_flow.json").read_text())
    expected = dict(
        source=502244,
        after_withdrawal=501941,
        dated=157161,
        unknown_sex=3332,
        discordant=96,
        concordant=153733,
        invalid_age=0,
        missing_seven_or_more=1235,
        eligible=152498,
        complete=96909,
        four_measures=125308,
        sample_ok=152432,
    )
    for key, n in expected.items():
        need(flow[key] == n, f"T01 {key} expected {n}, observed {flow[key]}")
    a = pd.read_csv(folder / "T01.csv").set_index("group", verify_integrity=True)
    need(
        a.n.to_dict() == {"all": 152498, "development": 121998, "holdout": 30500}
        and a.loc["all", "women_n"] == 85990,
        "T01 populations",
    )
    match(
        "T01 age",
        a.loc["all", ["age_mean", "age_sd", "age_min", "age_max"]],
        [64.0, 7.7, 46.4, 80.4],
        1,
    )
    items = (
        pd.read_csv(folder / "T02.csv")
        .sort_values("rank")
        .set_index("field_id", verify_integrity=True)
    )
    need(
        len(items) == 60
        and items.domain.nunique() == 12
        and items.index[:4].tolist() == [20416, 20453, 20414, 20528]
        and items.loc[[20403, 20416], "skips"].eq(12904).all()
        and np.isclose(items.share.sum(), 1),
        "T02 item counts, order, skips or SHAP sum",
    )
    match(
        "T02 SHAP shares (%)",
        np.array(
            [
                items.share.iloc[:3].sum(),
                items.at[20528, "share"],
                items.loc[list(range(20505, 20521)), "share"].sum(),
                items[items.domain == items.domain.iloc[0]].share.sum(),
            ]
        )
        * 100,
        [26.3, 5.2, 15.9, 30.9],
        1,
    )
    t = pd.read_csv(folder / "T03.csv").set_index("model", verify_integrity=True)
    trials = pd.read_csv(folder / "development.csv", usecols=["model", "MAE"])
    expected_trials = 100 if meta["mode"] == "search" else 1
    need(
        len(t) == 10
        and t.cv_n.eq(121998).all()
        and t.holdout_n.eq(30500).all()
        and trials.model.value_counts().to_dict() == dict.fromkeys(t.index, expected_trials)
        and t.cv_MAE.idxmin() == meta["scoring_model"] == meta["cv_best"] == "CatBoost",
        "T03 learner count, development search, sample sizes or selected model",
    )
    cat = t.loc["CatBoost"]
    match("T03 MAE", [cat.cv_MAE, cat.holdout_MAE], [5.61, 5.62], 2)
    match("T03 Pearson r", [cat.cv_r, cat.holdout_r], [0.466, 0.463])
    folds = pd.read_csv(folder / "scoring_folds.csv")
    need(
        len(folds) == folds.fold.nunique() == 10
        and folds.n.sum() == meta["pooled_oof"]["n"] == 152498
        and meta["ddof"] == 1,
        "Tenfold scoring population or standardisation",
    )
    match(
        "PAA calibration",
        [meta[k] for k in ("intercept", "slope", "sd")],
        [49.767274, 0.222750, 3.242903],
        6,
    )


def sensitivity(d, keys, refits, retained, effect):
    """Require the same restricted and extended keys and participant counts."""
    x = d.set_index(keys + ["model"], verify_integrity=True)
    n = x.n.unstack()
    need(
        set(n) == {"Main", "Restricted", "Extended"}
        and n.Restricted.equals(n.Extended)
        and n.Restricted.notna().sum() == refits,
        "Restricted and extended samples or number of refits",
    )
    signs = np.sign(effect.where(d.p_bonf < 0.05)).groupby([d[k] for k in keys])
    need(
        ((signs.count() == 3) & (signs.nunique() == 1)).sum() == retained,
        f"Expected {retained} same-direction associations passing all three thresholds",
    )


def measures(folder):
    # Rows in the main analysis, family denominator, significant, refitted, retained.
    families = {
        "T04": (86, 86, 39, 39, 33),
        "T05": (2923, 2923, 65, 65, 37),
        "T06": (251, 251, 102, 102, 77),
        "T09": (70, 175, 11, 14, 8),
    }
    for name, (n, k, hits, refits, kept) in families.items():
        d = pd.read_csv(folder / (name + ".csv"), dtype={"feature": str})
        main = d[d.model == "Main"].set_index("feature", verify_integrity=True)
        need(
            len(main) == n
            and len(d) == n + 2 * refits
            and d.K.eq(k).all()
            and (main.p_bonf < 0.05).sum() == hits,
            f"{name} row count, family size or hits",
        )
        correction(d, k)
        missing = d[d.status != "ok"]
        need(
            missing.feature.tolist() == (["glipr1"] if name == "T05" else [])
            and d.status.eq("ok").equals(d.p.notna()),
            f"{name} estimability",
        )
        sensitivity(d, ["feature"], refits, kept, d.beta.fillna(d.OR - 1))
        if name == "T04":
            need(main.at["20151", "n"] == 115848, "T04 FVC sample")
            match("T04 FVC and FEV1", main.loc[["20151", "20150"], "beta"], [-0.172, -0.118])
        elif name == "T05":
            need(
                "leverage" in missing.reason.iloc[0].lower()
                and ((main.beta > 0) & (main.p_bonf < 0.05)).sum() == 63,
                "T05 HC3 exception or directions",
            )
            match("T05 APOM and PGF", main.loc[["apom", "pgf"], "beta"], [-0.176, 0.169])
        elif name == "T06":
            need(((main.beta < 0) & (main.p_bonf < 0.05)).sum() == 93, "T06 inverse associations")
            sub = pd.read_csv(folder / "subclasses.csv").query("scale == 'concentration'")
            need(
                len(sub) == 98
                and (sub.p_bonf < 0.05).sum() == 45
                and sub.loc[sub.p_bonf < 0.05, "beta_std"].lt(0).all(),
                "T06 lipoprotein subclasses",
            )
            pairs = pd.read_csv(folder / "platform_pairs.csv")
            need(
                len(pairs) == 9 and (pairs.routine_beta_std * pairs.nmr_beta_std > 0).all(),
                "T04/T06 cross-platform signs",
            )
        else:
            correction(d, 70, adj="p_bonf_70")
            need((main.p_bonf_70 < 0.05).sum() == 14, "T09 subset family")
            match(
                "T09 cognitive outcomes",
                [main.at["20016", "beta"], main.at["20191", "beta"], main.at["20018", "OR"]],
                [-0.070, -0.033, 1.075],
            )
            match("T09 lung volumes in mL", main.loc[["3062", "3063"], "beta"], [-22.14, -15.90], 2)
    d = pd.read_csv(folder / "T10.csv", dtype={"feature": str})
    correction(d, 22)
    n = d.pivot(index="feature", columns="model", values="n")
    need(
        n.shape == (22, 2)
        and n.nunique(axis=1).eq(1).all()
        and d.K.eq(22).all()
        and d.status.eq("ok").all(),
        "T10 paired sample or denominator",
    )
    z = d[d.model == "Intervals plus earlier value"].set_index("feature")
    need(z.index[z.p_bonf < 0.05].tolist() == ["3062"] and z.at["3062", "n"] == 14749, "T10 FVC")
    match("T10 FVC in mL", d[d.feature == "3062"].sort_values("model").beta, [-22.36, -11.15], 2)
    match(
        "T10 FVC correlation and adjusted P", z.loc["3062", ["paired_r", "p_bonf"]], [0.878, 0.018]
    )


def enrichment(folder):
    d = pd.read_csv(folder / "results.csv.gz")
    need(
        len(pd.read_csv(folder / "T07.csv")) == 5732
        and d.groupby("platform").size().to_dict() == {"Protein": 10308, "NMR": 913}
        and d.groupby("platform").library.nunique().to_dict() == {"Protein": 6, "NMR": 12}
        and d.k.eq(d.groupby(["platform", "library"]).p.transform("size")).all()
        and d.k_platform.eq(d.groupby("platform").p.transform("size")).all()
        and d.k_global.eq(11221).all(),
        "T07 counts and enrichment families",
    )
    for k, adj in (("k", "p_bonf"), ("k_platform", "p_platform"), ("k_global", "p_global")):
        correction(d, d[k], adj=adj)
    g = d.query("library == 'GO_BP'").set_index("term_id", verify_integrity=True)
    r = g.loc["GO:0048514"]
    need(
        len(g) == 5698
        and (g.p_bonf < 0.05).sum() == 5
        and (g.p_global < 0.05).sum() == 4
        and (r.n_selected, r.n_term, r.n_overlap, r.n_positive) == (64, 111, 13, 13),
        "T07 GO biological processes",
    )
    match("T07 blood vessel morphogenesis", [r.expected, r.fold_enrichment], [2.60, 5.01], 2)
    match("T07 library-adjusted P", r.p_bonf, 0.0053, 4)


def clocks(folder):
    need(
        (folder / "source.txt").read_text().strip() == "restricted", "T08 requires research outputs"
    )
    d = pd.read_csv(folder / "associations.csv")
    correction(d, 17)
    main = d[d.model == "Main"].set_index(["platform", "clock"], verify_integrity=True)
    need(
        len(main) == 17
        and d.K.eq(17).all()
        and main.beta.gt(0).all()
        and (main.p_bonf < 0.05).sum() == 11,
        "T08 molecular associations",
    )
    sensitivity(d, ["platform", "clock"], 11, 10, d.beta)
    match(
        "T08 overall age coefficients",
        [main.at[("Protein", "Conventional"), "beta"], main.at[("NMR", "Metabolic"), "beta"]],
        [0.051, 0.021],
    )
    common = (
        pd.read_csv(folder / "common_sample.csv")
        .query("clock == 'Psychosocial age'")
        .set_index("platform")
    )
    need(common.n.to_dict() == {"Protein": 13598, "NMR": 80293}, "T08 common samples")
    match("T08 common-sample r", common.loc[["Protein", "NMR"], "r"], [0.470, 0.469])


def imaging(folder):
    qc = json.loads((folder / "brain_qc.json").read_text())
    d = pd.concat([pd.read_csv(folder / f) for f in ("brain.csv", "brain_sensitivity.csv")])
    need(
        qc["mode"] == "research"
        and qc["n_any_eligible"] == 23016
        and d.groupby("model").size().to_dict()
        == dict.fromkeys(["primary", "matched_base", "matched_four"], 870)
        and d.status.eq("ok").all()
        and d.K.eq(870).all(),
        "T11 imaging sample, models or denominator",
    )
    correction(d, 870)
    n = d.pivot(index="field_id", columns="model", values="n")
    need(len(n) == 870 and n.matched_base.equals(n.matched_four), "T11 common samples")
    match("T11 minimum adjusted P", d[d.model == "primary"].p_bonf.min(), 0.320)


def inpatient(folder):
    info = pd.read_csv(folder / "analysis_info.csv").iloc[0]
    need(
        info["mode"] == "research" and info.inpatient_eligible == info.mortality_eligible == 152207,
        "T12/T13 eligible participants",
    )
    screen = pd.read_csv(folder / "inpatient_screen.csv")
    d = pd.read_csv(folder / "inpatient_models.csv")
    main = d[d.model == "main"].set_index("condition_id", verify_integrity=True)
    need(
        len(screen) == screen.condition_id.nunique() == 49
        and len(main) == 42
        and len(d) == 138
        and set(main.index) == set(screen.loc[screen.events > 100, "condition_id"])
        and d.K.eq(42).all()
        and d.status.eq("ok").equals(d.events > 100)
        and d.loc[d.events <= 100, "condition_id"].tolist() == ["LTC13", "LTC13"]
        and d.p.isna().equals(d.events <= 100),
        "T12 condition screen or estimability",
    )
    correction(d, 42)
    correction(main, 42, "PH_paa", "PH_paa_bonf")
    correction(main, 42, "p_interaction", "p_interaction_bonf")
    need(
        (main.p_bonf < 0.05).sum() == 12 and ((main.p_bonf < 0.05) & (main.HR > 1)).sum() == 11,
        "T12 primary findings",
    )
    triplet = d[d.model.isin(["main", "restricted", "extended"])].copy()
    triplet["model"] = triplet.model.str.capitalize()
    sensitivity(triplet, ["condition_id"], 12, 10, triplet.HR - 1.0)
    need(
        main.index[main.PH_paa_bonf < 0.05].tolist() == ["LTC04"]
        and main.index[main.p_interaction_bonf < 0.05].tolist() == ["LTC29"],
        "T12 time diagnostics",
    )
    match("T12 PH test", main.at["LTC04", "PH_paa_bonf"], 0.040)
    match("T12 interaction", main.at["LTC29", "p_interaction_bonf"], 0.0023, 4)
    match("T12 malignant disease HRs", main.loc["LTC29", ["early_HR", "late_HR"]], [1.246, 1.063])
    pooled = d[(d.entry_day == 730) | d.model.isin(["burden", "illness"])]
    need(len(pooled) == 48 and pooled.K_pooled.eq(168).all(), "T12 additional contrasts")
    correction(pooled, 168, adj="p_bonf_pooled")
    hist = d[d.model.isin(["matched", "burden", "illness", "both"])]
    need(
        hist.groupby(["condition_id", "entry_day"])[["n", "events"]].nunique().eq(1).all().all(),
        "T12 history risk sets",
    )
    hf = hist[(hist.condition_id == "LTC04") & (hist.entry_day == 0)].set_index("model")
    need(hf.n.eq(150630).all() and hf.events.eq(2183).all(), "T12 heart failure risk set")
    match(
        "T12 heart failure HRs",
        hf.loc[["matched", "burden", "illness", "both"], "HR"],
        [1.137, 1.073, 1.009, 1.011],
    )
    for day in [0, 730]:
        both = d[(d.model == "both") & (d.entry_day == day)].set_index(
            "condition_id", verify_integrity=True
        )
        ids = ["LTC12", "LTC39", "LTC37"]
        need(set(both.index[both.p_bonf < 0.05]) == set(ids), f"T12 joint history at day {day}")
        if day == 0:
            match("T12 joint HRs", both.loc[ids, "HR"], [1.254, 1.076, 0.930])
        else:
            need(
                both.index[both.p_bonf_pooled < 0.05].tolist() == ["LTC37"],
                "T12 landmark correction",
            )


def mortality(folder):
    follow = pd.read_csv(folder / "mortality_followup.csv").set_index(
        "cutoff", verify_integrity=True
    )
    effects = pd.read_csv(folder / "mortality_effects.csv")
    tests = pd.read_csv(folder / "mortality_tests.csv")
    dates = ["2022-11-30", "2022-09-30"]
    need(
        set(follow.index) == set(dates)
        and len(effects) == 36
        and len(tests) == 24
        and tests.K.eq(24).all()
        and effects.K.eq(np.where(effects.period == "landmark730", 12, 24)).all(),
        "T13 mortality scope",
    )
    for tab in (effects, tests):
        need(
            tab.status.eq("ok").all() and tab.p.notna().all() and tab.K_all.eq(60).all(),
            "T13 estimability or multiplicity",
        )
        correction(tab, tab.K)
        correction(tab, 60, adj="p_bonf_all")
    for i, date in enumerate(dates):
        row = follow.loc[date]
        need(
            row.n == 152207
            and row.matched_n == 124797
            and row.events == [5176, 4970][i]
            and row.matched_events == [4164, 4000][i]
            and row.deaths_by_day730 == 1121
            and row.landmark_events == [4055, 3849][i],
            f"T13 event counts at {date}",
        )
        z = effects[effects.cutoff == date]
        u = tests[tests.cutoff == date]
        hr = z.pivot(index="model", columns="period", values="HR")
        ratio = u[u.test == "late_vs_early_Wald"].set_index("model", verify_integrity=True)
        joint = u[u.test == "PAA_joint_Wald"].set_index("model", verify_integrity=True)
        need(
            hr.shape == (6, 3)
            and len(joint) == len(ratio) == 6
            and joint.df.eq(2).all()
            and ratio.df.eq(1).all()
            and np.allclose(hr.late / hr.early, ratio.loc[hr.index, "ratio_late_vs_early"]),
            "T13 covariance contrast",
        )
        if i == 0:
            match("T13 median follow-up", row.median_years, 6.23, 2)
            order = ["base", "matched", "burden", "illness", "both", "full"]
            match(
                "T13 HRs through day 730",
                hr.loc[order, "early"],
                [1.412, 1.378, 1.303, 1.163, 1.161, 1.196],
            )
            match(
                "T13 subsequent HRs",
                hr.loc[order, "late"],
                [1.182, 1.183, 1.127, 1.013, 1.013, 1.046],
            )
            match("T13 joint Wald", joint.at["full", "stat"], 28.19, 2)
            match("T13 fully adjusted ratio", ratio.at["full", "ratio_late_vs_early"], 0.875)
        landmark = z[(z.model == "full") & (z.period == "landmark730")].iloc[0]
        need(
            landmark.n == 123883
            and landmark.p_bonf_all >= 0.05
            and ratio.at["full", "p_bonf"] < 0.05,
            "T13 landmark or time contrast",
        )
        match(
            f"T13 landmark HR, adjusted P and pooled contrast P at {date}",
            [landmark.HR, landmark.p_bonf, ratio.at["full", "p_bonf_all"]],
            [[1.060, 0.062, 0.029], [1.064, 0.045, 0.053]][i],
        )


def run(root):
    meta = json.loads((root / "age" / "calibration.json").read_text())
    need(
        meta.get("mode") in {"fixed", "search"},
        "Formal checks require study outputs. Demo or unrecognised runs are excluded.",
    )
    checks = [
        ("T01–03", "age", lambda path: age(path, meta)),
        ("T04–06, T09–10", "measures", measures),
        ("T07", "enrichment", enrichment),
        ("T08", "clocks", clocks),
        ("T11", "imaging", imaging),
        ("T12", "clinical", inpatient),
        ("T13", "clinical", mortality),
    ]
    failed = []
    for labels, directory, verify in checks:
        try:
            verify(root / directory)
        except (OSError, ValueError, IndexError, TypeError, KeyError, AttributeError) as exc:
            failed.append(labels)
            print(f"FAIL {labels}  {exc}", file=sys.stderr)
        else:
            print(f"PASS {labels}")
    need(not failed, "Check the input release, model and environment for " + ", ".join(failed))
    print(f"Selected aggregate checkpoints agree with the manuscript ({meta['mode']} mode).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    try:
        run(parser.parse_args().outputs)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
