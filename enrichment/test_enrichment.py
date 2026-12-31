"""Small checks independent of reference files and study statistics."""

import unittest
from math import comb

from enrichment.run import prepare, run, synthetic


class TestEnrichment(unittest.TestCase):
    def test_tails_directions_and_corrections(self):
        results = run(*synthetic())
        rows = results["results.csv.gz"]
        self.assertEqual(len(results["coverage.csv"]), 18)
        self.assertEqual(len(rows), 72)
        self.assertEqual(len(results["T07.csv"]), 24)
        self.assertTrue((rows.n_overlap == rows.n_positive + rows.n_negative).all())
        self.assertTrue(rows.loc[rows.term_id == "SIM1", "p"].eq(1).all())
        top = rows.query("library == 'GO_BP' and term_id == 'SIM0'").iloc[0]
        self.assertEqual((top.n_positive, top.n_negative), (2, 2))
        # All four draws are hits. This also checks that assays omitted from
        # every eligible term remain in the pre-filter background.
        prob = comb(len(range(0, 2922, 13)), 4) / comb(2922, 4)
        for name, factor in [("p", 1), ("p_bonf", 4), ("p_platform", 24), ("p_global", 72)]:
            self.assertAlmostEqual(top[name], min(1.0, prob * factor), places=12)

    def test_marker_checks(self):
        markers, mapping, _ = synthetic()
        frame = markers["Protein"]
        frame.loc[0, "p_bonf"] = 1
        with self.assertRaises(ValueError):
            prepare("Protein", frame, mapping)
        frame.loc[0, "p_bonf"] = 0.05
        frame.loc[0, "p"] = 0.05 / 2923
        self.assertFalse(prepare("Protein", frame, mapping).selected.iloc[0])
        frame.loc[1, "feature"] = frame.loc[0, "feature"]
        with self.assertRaises(ValueError):
            prepare("Protein", frame, mapping)


if __name__ == "__main__":
    unittest.main()
