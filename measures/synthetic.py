"""Small, deterministic UKB-style field fixtures for testing measurement rules."""

from functools import lru_cache
import pandas as pd
import numpy as np
from traits import _BIA_PCT, _DXA_FRACTIONS


def simulation(d, definitions):
    if len(d) != 900 or not np.array_equal(d.eid, np.arange(1, 901)):
        raise ValueError("Use the supplied synthetic cohort for this demonstration")
    n = len(d)
    anchor = d.mhq_date
    groups = definitions[definitions.part == "post"].set_index("fields").model.to_dict()

    @lru_cache(60)
    def get(k, v=0, a=0):
        g = np.random.default_rng([321, k, v, a])

        def integers(low, high):
            return g.integers(low, high, n).astype(float)

        if k == 22409 and v == 3:
            raise KeyError("Visit unavailable for this field")
        if k == 20400:
            return anchor
        if k == 31:
            return d.sex
        if k == 53 and v == 0:
            return d.base_date
        if k == 21842:
            return d.base_date + pd.to_timedelta(1 - d.sample_ok, unit="D")
        if k in (20135, 20136, 20137, 28755, 120128, 21023, 53):
            sign = -1 if (k in (20135, 20136, 20137) and v == 0) else 1
            return anchor + pd.to_timedelta(sign * integers(220, 1800), unit="D")
        if k in (30505, 30515, 30525, 30535) or (30600 < k < 30900 and k % 10 == 5):
            return pd.Series(np.full(n, np.nan))
        if (30600 < k < 30900 and k % 10 == 6) or k in (6019, 6020, 22682, 22683, 22684, 22685):
            return pd.Series(np.ones(n))
        if k == 3061:
            return pd.Series(g.choice([0.0, 0.0, 32.0, 64.0], size=n))
        if k == 20195:
            return pd.Series(np.full(n, 60.0))
        if k in (20245, 20246):
            return pd.Series(np.zeros(n))
        if k in (20159, 20191, 20016):
            x = integers(1, 13)
        elif k == 20018:
            x = integers(0, 3)
        elif k in _DXA_FRACTIONS:
            x = g.uniform(0.05, 0.7, n)
        elif k in _BIA_PCT:
            x = g.uniform(12, 46, n)
        elif k == 50:
            x = g.normal(165, 7, n)
        elif k in (3062, 20151, 3063, 20150):
            x = g.normal(4 if k in (3062, 20151) else 3, 0.32, n) - 0.09 * d.paa_z.to_numpy()
        elif k in (20019, 20021):
            x = g.normal(-5, 1, n)
        elif k == 2247:
            x = g.choice([0, 1, 99], n).astype(float)
        elif k == 4803:
            x = g.choice([0, 11, 12, 13, 14], n).astype(float)
        elif k in (2178, 2296):
            x = integers(1, 4)
        elif 28739 <= k <= 28752:
            x = integers(0, 5)
        elif 120098 <= k <= 120101:
            x = -521 - integers(0, 5)
        elif k in (21033, 21034):
            x = -500 - integers(0, 5)
        elif 21048 <= k <= 21059:
            x = -600 - integers(0, 3)
        elif k == 21025:
            x = integers(0, 7)
        elif groups.get(str(k)) == "binary":
            x = integers(0, 2)
        elif 120000 <= k < 121000 or 21000 <= k < 21100:
            x = integers(1, 10)
        else:
            x = g.normal(5, 0.7, n) + (0.28 * d.paa_z.to_numpy() if k % 13 == 0 else 0)
        x[g.random(n) < 0.02] = np.nan
        return pd.Series(x)

    return get


def proteins(d, fields):
    g = np.random.default_rng(82)
    for i, f in enumerate(fields):
        x = g.normal(size=len(d))
        if i % 43 == 0:
            x += d.paa_z * 0.32
        yield f, np.where(g.random(len(d)) < 0.06, np.nan, x)
