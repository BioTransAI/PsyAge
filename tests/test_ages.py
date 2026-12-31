"""Executable contract tests for the article's 60-item survey protocol."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from psyage.cohort import FIELDS, ITEMS, encode, prepare
from psyage.learners import NAMES, sample
from psyage.predict import apply
from psyage.synthetic import generate
from psyage.train import partitions

ROOT = Path(__file__).resolve().parents[1]


class AgeTest(unittest.TestCase):
    def test_missing_and_reversed(self):
        raw = generate().iloc[:2].copy()
        raw.loc[:, FIELDS] = np.array([int(s.split(",")[0]) for s in ITEMS.valid_codes])
        raw["f20458"] = [1, 6]
        raw["f20459"] = [2, -818]
        coded = encode(raw)
        self.assertEqual(coded.f20458.tolist(), [6, 1])
        self.assertEqual(coded.f20459.iloc[0], 5)
        self.assertTrue(np.isnan(coded.f20459.iloc[1]))
        raw.loc[0, FIELDS[:6]] = np.nan
        raw.loc[1, FIELDS[:6]] = np.nan
        d, x, flow = prepare(raw)
        self.assertEqual(len(d), 1)
        self.assertEqual(x.isna().sum(axis=1).iat[0], 6)
        self.assertEqual(flow["missing_seven_or_more"], 1)
        with self.assertRaises(ValueError):
            apply(ROOT / "models/demo", raw)

    def test_sample_and_strata(self):
        raw = generate()
        d, x, q = prepare(raw)
        self.assertEqual((q["source"], q["concordant"], q["eligible"]), (905, 901, 900))
        self.assertEqual(x.shape, (900, 60))
        self.assertTrue(x.loc[x.f20414.eq(0), ["f20403", "f20416"]].isna().all().all())
        self.assertTrue(
            d.phq9.notna().equals(
                x[
                    [
                        "f" + str(j)
                        for j in (20514, 20510, 20517, 20519, 20511, 20507, 20508, 20518, 20513)
                    ]
                ]
                .notna()
                .all(axis=1)
            )
        )
        age = (12 * (d.mhq_date.dt.year - d.birth_year) + d.mhq_date.dt.month - d.birth_month) / 12
        np.testing.assert_allclose(age, d.age)
        cv, fold = partitions(d)
        self.assertEqual((cv < 0).sum(), 180)
        np.testing.assert_array_equal(np.bincount(cv[cv >= 0]), [144] * 5)
        np.testing.assert_array_equal(np.bincount(fold), [90] * 10)
        self.assertEqual(set(fold[cv < 0]), set(range(10)))

    def test_selected_and_candidates(self):
        selected = json.loads((ROOT / "definitions/selected.json").read_text())
        winners = {
            "CatBoost": 22,
            "LightGBM": 31,
            "XGBoost": 45,
            "HistGBR": 68,
            "OrdinalGAM": 54,
            "Huber": 24,
            "LinearSVR": 0,
            "Ridge": 1,
            "ElasticNet": 18,
            "CART": 5,
        }
        self.assertEqual(set(NAMES), set(winners))
        for name, index in winners.items():
            candidates = [sample(name, i) for i in range(100)]
            self.assertEqual(len({json.dumps(c, sort_keys=True) for c in candidates}), 100)
            self.assertEqual(set(candidates[index]), set(selected[name]))
            for key, value in selected[name].items():
                if isinstance(value, float):
                    self.assertAlmostEqual(candidates[index][key], value, places=11)
                else:
                    self.assertEqual(candidates[index][key], value)

    def test_pretrained_demo(self):
        raw = pd.read_csv(ROOT / "examples/responses.csv")
        expected = pd.read_csv(ROOT / "examples/expected_predictions.csv")
        actual = apply(ROOT / "models/demo", raw[raw.columns[::-1]])
        pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=0, atol=1e-6)
        raw.loc[0, "f20458"] = 9
        with self.assertRaises(ValueError):
            encode(raw)
        with self.assertRaises(ValueError):
            encode(raw.drop(columns="f20458"))


if __name__ == "__main__":
    unittest.main()
