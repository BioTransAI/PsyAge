"""UKB-specific recodes for the revised phenotype catalogue.

extract returns aligned participant rows. x is the measured value. gap is a positive interval in
years. A missing visit, a skipped question and an explicit negative response
are distinct. No outcome, exposure, baseline value or assay is imputed here.
"""

import re

import numpy as np
import pandas as pd

_YEAR = 365.2425
_DXA_FRACTIONS = {23247, 23259, 23264, 23276, 23281, 23286}
_BIA_PCT = {23099, 23111, 23115, 23119, 23123, 23127}
_HEIGHT = {46, 3062, 3063, 3064, 20150, 20151, 22407, 22408, 22409, 22421, 22422, 22423, 12686}
_SEX_Z = {30800, 30830, 30850}
_LOG1P = {30710, 30790, 30870, 30730, 30500}
_URINE = {30500, 30510, 30520, 30530}
_FITNESS = {6032, 6033, 6039}
_NMR = "nmr"


def _keys(row):
    return tuple(map(int, str(row["fields"]).split("+")))


def _date_id(row):
    return int(row["date"])


class _Data:
    def __init__(self, get):
        self.get = get
        self.anchor = self.date(20400)
        self.n = len(self.anchor)

    def _raw(self, k, v=0, a=0):
        s = self.get(k, v, a)
        if not s.index.equals(pd.RangeIndex(len(s))) or len(s) != getattr(self, "n", len(s)):
            raise ValueError(f"Unaligned participant rows for {k}-{v}.{a}")
        return s

    def date(self, k, v=0, time=False):
        x = self._raw(k, v)
        if pd.api.types.is_numeric_dtype(x.dtype):
            raise TypeError(f"{k}-{v}.0 requires calendar dates, received numeric values")
        if not pd.api.types.is_datetime64_any_dtype(x.dtype):
            x = pd.to_datetime(x, errors="coerce")
        if x.dt.tz is not None:
            x = x.dt.tz_localize(None)
        return x if time else x.dt.normalize()

    def num(self, k, v=0, a=0, optional=False):
        try:
            s = self._raw(k, v, a)
        except KeyError:
            if optional:
                return np.full(self.n, np.nan)
            raise
        x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        return np.where(np.isfinite(x), x, np.nan)

    def date_of_sample(self):
        # Baseline visit is the sampling-date proxy. A recorded sign-off on
        # a different day cannot corroborate this specimen's baseline date.
        dt = self.date(53)
        try:
            stamp = self.date(21842)
        except KeyError:
            return dt
        return dt.where(stamp.isna() | stamp.eq(dt))


def _result(data, dt, x, extra=None, *, post=False, start=None):
    t = data.anchor
    ok = (dt if start is None else start).gt(t) if post else dt.lt(t)
    ok = ok.to_numpy() & np.isfinite(x)
    extra = extra or {}
    for y in extra.values():
        ok &= np.isfinite(y)
    gap = ((dt - t) / pd.Timedelta(days=1)).abs().to_numpy() / _YEAR
    ok &= np.isfinite(gap) & (gap > 0)
    fields = dict(x=x, gap=gap, **extra)
    return pd.DataFrame(
        {
            **{key: np.where(ok, z, np.nan) for key, z in fields.items()},
            "measure_date": dt.where(ok),
        }
    )


def _first_valid(row, d, measure):
    # Choose the earliest eligible visit *after* same-visit QC. Never mix sides,
    # blows, or controls across visits. A missing instance is not a missing person.
    ans = None
    skipped = []
    for v in (2, 3):
        try:
            dt = d.date(53, v)
            x, extra = measure(row, d, v)
        except KeyError as exc:
            skipped.append(str(exc))
            continue
        cur = _result(d, dt, x, extra, post=True, start=_start(row, dt))
        if ans is None:
            ans = cur
            continue
        choose = (ans.measure_date.isna() | cur.measure_date.lt(ans.measure_date)) & cur.x.notna()
        if choose.any():
            for col in cur:
                ans[col] = ans[col].where(~choose, cur[col])
    if ans is None:
        raise KeyError(f"No usable visit for {row['fields']}: {skipped}")
    return ans


def _start(row, dt):
    # Use calendar windows for months and years. UKB 21035 explicitly asks
    # about the last three months. BPI interference items cover the last 24 h.
    k = _keys(row)[0]
    if k == 21035:
        return dt - pd.DateOffset(months=3)
    if k in (120091, 120093, 120094, 120095, 120096, 120097):
        return dt - pd.Timedelta(days=1)
    m = re.fullmatch(r"(\d+)(days|months|years)", row["window"])
    if m:
        return dt - pd.DateOffset(**{m[2]: int(m[1])})
    return dt


def _keep(x, levels):
    return np.where(np.isin(x, levels), x, np.nan)


def _positive(x):
    return np.where(x > 0, x, np.nan)


def _mean(a):
    count = np.isfinite(a).sum(axis=0)
    return np.nansum(a, axis=0) / np.where(count, count, np.nan)


def _online(row, d):
    k = _keys(row)[0]
    dt0, dt1 = d.date(_date_id(row), 0), d.date(_date_id(row), 1)

    def value(v):
        x = d.num(k, v)
        if k == 20159:
            attempts = d.num(20195, v)
            ok = (d.num(20245, v) == 0) & (attempts > 0) & (x >= 0) & (x <= attempts)
            ok &= (x == np.floor(x)) & (attempts == np.floor(attempts))
            return np.where(ok, x, np.nan)
        if k == 20191:
            # The online version has 14 items, the onsite assessment has 13.
            return _keep(x, range(15))
        if k in (20156, 20157):
            return np.log(np.where((d.num(20246, v) == 0) & (x > 0), x, np.nan))
        raise ValueError(f"Unknown online cognitive task {k}")

    pre = np.where(dt0 < d.anchor, value(0), np.nan)
    gap = (d.anchor - dt0).dt.days.to_numpy() / _YEAR
    return _result(d, dt1, value(1), {"adj_pre": pre, "adj_gap_pre": gap}, post=True)


def _self_report(row, d, visit):
    k = _keys(row)[0]
    x = d.num(k, visit)
    if k == 20018:
        x = np.select([x == 1, x == 2, x == 0], [0.0, 1.0, 2.0], default=np.nan)
    elif k == 20016:
        x = _keep(x, range(14))
    elif k == 20023:
        x = np.log(_positive(x))
    elif k == 4803:
        x = np.select([np.isin(x, [11, 12, 13]), np.isin(x, [0, 14])], [1.0, 0.0], default=np.nan)
    elif k == 2247:
        x = _keep(x, [0, 1, 99])
    elif k == 2296:
        x = _keep(x, [1, 2, 3])
    elif k == 2178:
        x = _keep(x, [1, 2, 3, 4])
    elif 28739 <= k <= 28752:
        x = _keep(x, range(5))
    elif 120098 <= k <= 120101:
        x = _keep(-521 - x, range(5))
    elif k == 120103:
        x = _keep(x, range(101))
    elif 120022 <= k <= 120035:
        x = _keep(np.where(x == -100, 0, x), range(11))
    elif k in (21040, 21041) or 120089 <= k <= 120097:
        x = _keep(x, range(11))
    elif k == 21025:
        x = _keep(x, range(7))
    elif k in (21033, 21034):
        x = _keep(-500 - x, range(5))
    elif k == 21044:
        x = _keep(x, range(21))
    elif 21048 <= k <= 21059:
        x = _keep(-600 - x, range(3))
        if k == 21050:
            x = np.where(d.num(31) == 0, x, np.nan)
    elif row["model"] == "binary":
        x = _keep(x, [0, 1])
    else:
        raise ValueError(f"Unrecognised categorical phenotype {k}")
    if k in (2257, 4803):
        # A confirmed "completely deaf" excludes these two follow-ups.
        # Use the same visit only. Missing parent answers do not imply deafness.
        x = np.where(d.num(2247, visit, optional=True) == 99, np.nan, x)
    return x, {}


def _physical(row, d, v):
    keys = _keys(row)
    k = keys[0]
    extra = {}
    if k in _HEIGHT:
        extra["adj_height"] = _positive(d.num(50, v))

    def read(j):
        if j in (3062, 3063, 3064):
            # Match each blow to its own bitmask. Code 32 is investigator
            # acceptance with no error flags. No borrowing of QC across slots.
            blows = []
            for a in range(3):
                try:
                    b = d.num(j, v, a)
                    qc = d.num(3061, v, a)
                except KeyError:
                    continue
                blows.append(np.where(np.isin(qc, [0, 32]) & (b > 0), b, np.nan))
            if not blows:
                raise KeyError(f"No paired 3061 and {j} for visit {v}")
            return np.fmax.reduce(blows)
        if j in (102, 4079, 4080) or 12677 <= j <= 12687:
            values = []
            for a in range(2 if j in (102, 4079, 4080) else 5):
                try:
                    z = d.num(j, v, a)
                except KeyError:
                    continue
                if j in (4079, 4080):
                    z = np.where(z <= 255, z, np.nan)
                values.append(z if j in (12680, 12681) else _positive(z))
            if not values:
                raise KeyError(f"No readings for {j} at visit {v}")
            return _mean(values)
        z = d.num(j, v)
        if k == 22671 and v == 2:
            qc = d.num(22682 + (j - 22671) // 3, optional=True)
            z = np.where(np.isnan(qc) | (qc == 1), z, np.nan)
        if k in _FITNESS:
            # Only fully completed bicycle tests, not the resting-only protocol.
            z = np.where((d.num(6019) == 1) & (d.num(6020) == 1), z, np.nan)
        if j in (5201, 5208, 20019, 20021):
            return z
        if j in _DXA_FRACTIONS:
            return np.where((z >= 0) & (z <= 1), z, np.nan)
        if j in _BIA_PCT:
            return np.where((z >= 1) & (z <= 75), z, np.nan)
        if j == 22420:
            return np.where((z > 0) & (z <= 100), z, np.nan)
        if j in (46, 47, 22407, 22408, 22409) or row["group"] == "DXA":
            return np.where(z >= 0, z, np.nan)
        return _positive(z)

    vals = [read(j) for j in keys]
    if len(keys) == 1:
        x = vals[0]
    elif keys in ((3063, 3062), (20150, 20151)):
        x = vals[0] / vals[1]  # strictly positive denominator above
    elif keys == (46, 47):
        x = np.maximum(*vals)  # both hands required, zero is observed
    elif keys in ((23113, 23117), (23121, 23125)):
        x = np.sum(vals, axis=0)
    else:
        x = np.mean(vals, axis=0)  # all listed sides/angles required
    return x, extra


def _assay(row, d):
    k = _keys(row)[0]
    dt = d.date_of_sample()
    x = d.num(k)
    if row["part"] == _NMR:
        # NMR contains derived contrasts. Do not treat negative results
        # as questionnaire codes, apply a second log scale, or fill below LOD.
        return _result(d, dt, x)

    extra = {}
    x = np.where(x >= 0, x, np.nan)
    if 30600 <= k <= 30890:
        missing, reportable = d.num(k + 5), d.num(k + 6)
        # UKB 782 covers stated reasons for a missing result. UKB 4917
        # values 2–5 indicate range failures. Showcase fields 30606–30896
        # specify that a blank reportability flag means no assay attempted.
        good = np.isnan(missing) & (reportable == 1)
        x = np.where(good, x, np.nan)
    if k in _URINE:
        # The loader represents nonempty analytical-range flags as 1.
        x = np.where(np.isnan(d.num(k + 5)), x, np.nan)
        if k != 30510:
            creat = d.num(30510)
            extra["adj_urine_creatinine"] = np.where(
                np.isnan(d.num(30515)) & (creat > 0), creat, np.nan
            )
    if k in _LOG1P:
        x = np.log1p(x)
    if k == 30890:
        extra["cat_sampling_month"] = dt.dt.month.to_numpy(dtype=float)
    if k in _SEX_Z:
        sex = d.num(31)
        z = np.full(d.n, np.nan)
        for code in (0, 1):
            mask = (sex == code) & np.isfinite(x) & (dt < d.anchor).to_numpy()
            sample = x[mask]
            if len(sample) > 1:
                sd = sample.std(ddof=1)
                if sd > 0:
                    z[mask] = (sample - sample.mean()) / sd
        x = z
    return _result(d, dt, x, extra)


def extract(row, get):
    """Clean one planned trait with get(field, instance, array) -> Series.

    The caller joins common covariates by the same participant index. Numeric
    and categorical measurement-specific controls are adj_* and cat_*.
    """
    d = _Data(get)
    k = _keys(row)[0]
    if row["part"] == _NMR or row["part"] == "physical" and 30000 <= k <= 30890:
        return _assay(row, d)
    if row["part"] == "physical":
        return _result(d, d.date(53), *_physical(row, d, 0))
    if row["part"] != "post":
        raise ValueError(f"Unknown trait group {row['part']}")
    if row["group"] == "online":
        return _online(row, d)
    date_id = _date_id(row)
    if date_id != 53:
        dt = d.date(date_id)
        return _result(d, dt, *_self_report(row, d, 0), post=True, start=_start(row, dt))
    if row["group"] in ("cognitive", "reports"):
        return _first_valid(row, d, _self_report)
    return _first_valid(row, d, _physical)
