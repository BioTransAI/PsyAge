"""Generate the molecular age analyses and data for Supplementary Table 8."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from molecular_models import DIMS, EXTRA, SIZES, metabolic_clocks, protein_clocks
from molecular_stats import CAT, CHECKS, CONT, ORD, analyse, need
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def keyed(path):
    # Check duplicate headers before pandas can silently suffix them.
    with path.open(encoding="utf-8-sig", newline="") as f:
        cols = next(csv.reader(f))
    need(
        len(set(cols)) == len(cols) and "eid" in cols,
        f"Column names or key: {path.name}",
    )
    d = pd.read_csv(path, dtype={"eid": str}, float_precision="round_trip", low_memory=False)
    need(
        d.eid.str.fullmatch("[1-9][0-9]*").fillna(False).all(),
        f"Invalid key: {path.name}",
    )
    return d.set_index("eid", verify_integrity=True).sort_index(key=lambda i: i.astype("int64"))


def validate_cohort(d):
    columns = {"sample_ok", "age", "pred_age", "paa", *CONT, *CAT, *ORD, *CHECKS}
    need(columns <= set(d.columns), f"Missing cohort columns: {columns - set(d.columns)}")
    need(
        set(d.fold.dropna()) == set(range(10)) and d.fold.notna().all(),
        "Expected folds 0 to 9",
    )
    need(
        d.sex.isin([0, 1]).all() and d.sample_ok.isin([0, 1]).all(),
        "Sex or timing flag",
    )
    need(np.isfinite(d[["age", "pred_age", "paa"]]).all().all(), "Missing scores")
    for key, levels in CHECKS.items():
        need(d[key].dropna().isin(levels).all(), "Invalid scale: " + key)


def training_ages(table, cohort):
    """Training records are disjoint from the full scoring cohort, including rows without blood."""
    need(
        table.index.is_unique and not table.index.isin(cohort.index).any(),
        "Training overlap",
    )
    need(table.withdrawn.isin([0, 1]).all(), "Unknown withdrawal status")
    for key in ["sex", "genetic_sex"]:
        need(table[key].dropna().isin([0, 1]).all(), "Invalid sex code")
    keep = table.withdrawn.eq(0) & table.sex.notna() & table.sex.eq(table.genetic_sex)
    dt = pd.to_datetime(table.base_date)
    age = dt.dt.year - table.birth_year + (dt.dt.month - table.birth_month) / 12
    valid_birth = (
        (table.birth_year % 1 == 0)
        & (table.birth_month % 1 == 0)
        & table.birth_month.between(1, 12)
    )
    return age[keep & valid_birth & age.between(1, 120)]


def reference_panels():
    proteins = pd.read_csv(HERE / "protein_panels.tsv", sep="\t", keep_default_na=False)
    nmr = pd.read_csv(HERE / "nmr_panels.tsv", sep="\t")
    counts = proteins.organ[proteins.organ != ""].value_counts().to_dict()
    need(
        dict(Conventional=len(proteins), **counts) == DIMS and proteins.assay.is_unique,
        "Protein panels",
    )
    need(
        nmr.field_id.is_unique
        and len(nmr) == 107
        and nmr[list(SIZES)].isin([0, 1]).all().all()
        and nmr[list(SIZES)].sum().to_dict() == SIZES,
        "NMR panels",
    )
    return proteins, nmr


def demo_data(d, proteins, nmr):
    """Independent simulation for the accompanying synthetic PsyAge cohort."""
    rng = np.random.default_rng(81)
    need(
        set(d.index) == set(map(str, range(1, len(d) + 1))) and len(d) < 10000,
        "Demo expects the synthetic example with consecutive IDs starting at 1",
    )
    n = 300
    ids = pd.Index([str(j) for j in range(50001, 50001 + n)], name="eid")
    training = pd.DataFrame(
        {
            "withdrawn": 0,
            "sex": 0,
            "genetic_sex": 0,
            "birth_year": rng.integers(1941, 1969, n),
            "birth_month": rng.integers(1, 13, n),
            "base_date": "2008-03-01",
        },
        index=ids,
    )
    training.loc[ids[0], "withdrawn"] = 1
    training.loc[ids[1], "genetic_sex"] = 1
    training.loc[ids[2], "genetic_sex"] = np.nan
    donor_age = training_ages(training, d)
    members = d.loc[d.draw_age.between(1, 120)].iloc[:450]
    ages = pd.concat([members.draw_age, donor_age])
    z = ((ages.to_numpy() - 55) / 9)[:, None]
    # Latent values induce a detectable gradient to exercise the matched refits.
    deviation = np.r_[members.paa.to_numpy(), np.zeros(len(donor_age))][:, None]
    pcols = proteins.assay.tolist() + EXTRA
    shape = (len(z), len(pcols))
    xp = 0.5 * z + 0.26 * deviation + rng.normal(size=shape)
    xp[2:][rng.random(size=xp[2:].shape) < 0.003] = np.nan
    xp[0, :1001] = np.nan
    xp[1, :1000] = np.nan
    xn = np.exp(0.1 * z + 0.05 * deviation + rng.normal(scale=0.25, size=(len(z), len(nmr))))
    xn[::31, 0] = np.nan
    return (
        donor_age,
        pd.DataFrame(xp, index=ages.index, columns=pcols),
        pd.DataFrame(xn, index=ages.index, columns="f" + nmr.field_id.astype(str)),
    )


def prepare(frame, eligible, expected, platform):
    """Prevent accidental order-based joins across assay sources."""
    if platform == "Protein":
        frame.columns = [k.lower().replace("-", "_").replace(".", "_") for k in frame.columns]
    else:
        frame.columns = ["f" + k if k.isdigit() else k for k in frame.columns]
    missing = set(expected) - set(frame.columns)
    need(
        not missing and frame.columns.is_unique,
        f"{platform} duplicate or missing columns: {sorted(missing)[:5]}",
    )
    return frame.loc[frame.index.isin(eligible), expected].sort_index(
        key=lambda i: i.astype("int64")
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", type=Path)
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("outdir", type=Path)
    ap.add_argument(
        "--demo",
        action="store_true",
        help="Use synthetic cohort and simulated assays only",
    )
    ap.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="PyTorch network device",
    )
    args = ap.parse_args()
    d = keyed(args.cohort)
    validate_cohort(d)
    proteins, nmr = reference_panels()
    if args.demo:
        train, p, n = demo_data(d, proteins, nmr)
    else:
        train = training_ages(keyed(args.input_dir / "training.csv"), d)
        p = keyed(args.input_dir / "proteins.csv")
    eligible = d.index[d.draw_age.between(1, 120)].union(train.index)
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    marker = out / "source.txt"
    source = "synthetic" if args.demo else "restricted"
    need(
        not marker.exists() or marker.read_text().strip() == source,
        "Separate demo and restricted output directories",
    )
    marker.write_text(source + "\n")
    (out / "models").mkdir(exist_ok=True, mode=0o700)
    scores = {}
    p = prepare(p, eligible, proteins.assay.tolist() + EXTRA, "Protein")
    scores["Protein"], pm = protein_clocks(p, train, proteins, out, args.demo)
    del p
    if not args.demo:
        n = keyed(args.input_dir / "metabolites.csv")
    n = prepare(n, eligible, ("f" + nmr.field_id.astype(str)).tolist(), "NMR")
    scores["NMR"], nm = metabolic_clocks(n, train, nmr, out, args.demo, args.device)
    pd.concat([s.add_prefix(k + "_") for k, s in scores.items()], axis=1).to_csv(
        out / "predictions.csv.gz"
    )
    with threadpool_limits(limits=1):
        analyse(d, scores, pm + nm, out)
    print(f"Completed 17 molecular clocks ({source}), 19 common-sample comparisons.")


if __name__ == "__main__":
    main()
