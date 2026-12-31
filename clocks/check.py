"""Check molecular clock outputs, with optional manuscript-specific scope checks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from molecular_models import knn
from molecular_stats import K, need
from run import training_ages


def check(out, reference=False):
    rows = pd.read_csv(out / "associations.csv")
    names = ["platform", "clock"]
    main = rows[rows.model == "Main"].set_index(names, verify_integrity=True)
    need(len(main) == K and rows.K.eq(K).all(), "Incorrect family size")
    np.testing.assert_allclose(rows.p_bonf, np.minimum(1, rows.p * K), rtol=1e-6, atol=1e-14)
    expected = main.index[main.p_bonf.lt(0.05)]
    pairs = []
    for model in ["Restricted", "Extended"]:
        d = rows[rows.model == model].set_index(names, verify_integrity=True)
        need(
            set(d.index) == set(expected),
            "Sensitivity refits must target main hits only",
        )
        pairs.append(d.n.sort_index())
    pd.testing.assert_series_equal(*pairs)
    common = pd.read_csv(out / "common_sample.csv")
    need(
        common.groupby("platform").size().to_dict() == {"NMR": 6, "Protein": 13}
        and common.groupby("platform").n.nunique().eq(1).all(),
        "Invalid paired comparisons",
    )
    t08 = pd.read_csv(out / "T08.csv")
    need(len(t08) == K + 2 * len(expected) + 19, "Unexpected table rows")
    source = (out / "source.txt").read_text().strip()
    need(len(list((out / "models").glob("*.npz"))) == K, "Missing model(s)")
    for path in (out / "models").glob("*.npz"):
        with np.load(path, allow_pickle=False) as model:
            need(model["source"].item() == source, "Source mismatch")
            need(
                len(model["features"]) == len(model["scale"]) == len(model["center"]),
                "Model dimensions",
            )
    if reference:
        need(source == "restricted", "Reference checks require approved data")
        sizes = {
            "Metabolic": (178887, 80293, 80252),
            "Hepatic": (186957, 83623, 83582),
            "Immune": (188236, 84153, 84112),
            "Endocrine": (184121, 82616, 82575),
            "Digestive": (187048, 83696, 83655),
        }
        performance = pd.read_csv(out / "performance.csv")
        need(len(performance) == K, "Incomplete clock performance")
        for row in performance.itertuples():
            expected_n = (31057, 13598, 13594) if row.platform == "Protein" else sizes[row.clock]
            need(
                (row.n_train, row.n_test, row.n_association) == expected_n,
                f"Sample counts differ for {row.platform} {row.clock}",
            )
            if row.clock == "Conventional":
                need(
                    (row.inputs, row.n_nonzero) == (2916, 195),
                    "Whole-proteome model differs",
                )
        proteins = {"Conventional", "Brain", "Artery", "Immune", "Lung", "Heart"}
        need(
            len(t08) == 58 and {k for p, k in expected if p == "Protein"} == proteins,
            "Sensitivity set differs from Supplementary Table 8",
        )
        need(
            common.groupby("platform").n.first().to_dict() == {"NMR": 80293, "Protein": 13598},
            "Common samples differ from Extended Data Fig. 3",
        )
    print(f"Verified {K} main models, {len(expected)} matched pairs and 19 common-sample rows.")


def unit_checks():
    x = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [4.0, 4.0], [1.0, np.nan], [1.0, 5.0]])
    mask = np.arange(len(x)) < 4
    a, mu, sd = knn(x, mask)
    # The closest two training donors observed 3 and 2. A test-to-test donor would bias this.
    np.testing.assert_allclose(a[4, 1], (2.5 - mu[1]) / sd[1])
    x[-1] = [1.0, 100.0]
    b, _, _ = knn(x, mask)
    np.testing.assert_allclose(a[:-1], b[:-1])
    try:
        training_ages(pd.DataFrame(index=["1"]), pd.DataFrame(index=["1"]))
    except ValueError as err:
        need("overlap" in str(err), "Unexpected overlap check")
    else:
        raise AssertionError("Overlapping participants accepted")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("outdir", type=Path)
    ap.add_argument(
        "--reference",
        action="store_true",
        help="Also check the exact manuscript sample and row counts",
    )
    args = ap.parse_args()
    unit_checks()
    check(args.outdir, args.reference)
