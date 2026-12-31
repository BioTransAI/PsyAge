"""Check clinical example outputs, including boundary dates and model families."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd


def check(directory):
    def read(name):
        table = pd.read_csv(Path(directory) / (name + ".csv"))
        assert "eid" not in table
        return table

    info = read("analysis_info").iloc[0]
    assert info["mode"] == "synthetic"
    assert info.inpatient_eligible == info.mortality_eligible == info.n_scored - 1
    screen = read("inpatient_screen").set_index("condition_id")
    assert len(screen) == 49 and screen.included.equals(screen.events > 100)
    assert screen.loc["LTC37", "events"] == 100
    assert screen.loc["LTC04", "same_day"] == screen.loc["LTC04", "events"] == 1
    assert screen.loc["LTC32", "undated_n"] == screen.loc["LTC32", "events"] == 1
    assert (screen.loc[["LTC39", "LTC40"], "prior_n"] == 1).all()
    assert screen.loc[["LTC41", "LTC42"], "events"].sum() == 1
    assert screen.loc[["LTC41", "LTC42"], "n"].sum() == info.inpatient_eligible
    h = read("inpatient_models")
    main = h.query("model == 'main'").iloc[0]
    assert main.condition_id == "LTC12" and main.events == main.events_early + main.events_late
    assert len(h) == 9 and main.interaction_status == "ok" and np.isfinite(main.PH_paa)
    assert len(h.query("entry_day == 730")) == 2
    assert h.query("model in ['restricted', 'extended']").n.nunique() == 1
    assert (
        h.query("model in ['matched', 'burden', 'illness', 'both']")
        .groupby("entry_day")
        .n.nunique()
        .max()
        == 1
    )
    assert (h.K == screen.included.sum()).all() and (h.K_pooled.dropna() == 4 * main.K).all()
    assert len(h.K_pooled.dropna()) == 4
    assert h.loc[h.events.gt(100), "status"].eq("ok").all()
    assert h.loc[h.events.le(100), "p"].isna().all()
    assert h.diagnostic_ok.dropna().all()
    e = read("mortality_effects")
    t = read("mortality_tests")
    f = read("mortality_followup")
    assert len(e) == 36 and len(t) == 24 and len(f) == 2
    assert set(f.cutoff) == {"2022-11-30", "2022-09-30"}
    assert (f.events == f.deaths_by_day730 + f.landmark_events).all()
    assert (f.n == f.landmark_n + f.deaths_by_day730 + f.censored_by_day730).all()
    for z in (e, t):
        assert z.status.eq("ok").all()
        np.testing.assert_allclose(z.p_bonf, np.minimum(1, z.p * z.K))
        np.testing.assert_allclose(z.p_bonf_all, np.minimum(1, z.p * 60))
    assert (t.K == 24).all() and (e.K == np.where(e.period == "landmark730", 12, 24)).all()
    for (date, model), table in e.groupby(["cutoff", "model"]):
        p = table.set_index("period")
        assert p.loc["late", "n"] == p.loc["landmark730", "n"]
        assert p.loc["late", "events"] == p.loc["landmark730", "events"]
        ratio = t[(t.cutoff == date) & (t.model == model) & (t.df == 1)].iloc[0]
        assert np.isclose(ratio.ratio_late_vs_early, p.loc["late", "HR"] / p.loc["early", "HR"])
    print("Clinical checks passed")


if __name__ == "__main__":
    check(sys.argv[1])
