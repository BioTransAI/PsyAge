"""Over-representation tests for Fig. 2d, Supplementary Table 7 and Supplementary Data 1."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom

FAMILIES = {
    "Protein": ("GO_BP", "Reactome", "GO_MF", "GO_CC", "KEGG", "WikiPathways"),
    "NMR": (
        "Reactome",
        "SMPDB",
        "SMPDB_drug",
        "KEGG",
        "RaMP",
        "PathBank",
        "Lipidomics",
        "HMDB_blood",
        "Chemical_class",
        "LIPID_MAPS",
        "WikiPathways",
        "NMR_groups",
    ),
}
ASSAYS = {"Protein": 2923, "NMR": 251}
MARKERS = ["feature", "status", "n", "beta", "p", "p_bonf", "K"]
KEY = ["platform", "library", "term_id"]
TERMS = KEY + ["term", "background_fields"]
MAP = ["platform", "feature", "entity", "mapping", "chebi"] + sorted(
    {"included_" + lib for group in FAMILIES.values() for lib in group}
)
# Checksums of the fixed annotation columns alone, sorted by identifier.
EXPECTED = (
    "ea40b649ed04d9e023e79f70797ca0edf0d202036d77e6936e47cd23ea0a0356",
    "0bad17e1a9d342711a7989911e374cd8904d3a98600678268b5f789769ece618",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(frame, key):
    data = frame.sort_values(key).to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def annotations(folder):
    """Read only fixed identifiers and membership from Supplementary Data 1."""

    def read(name, columns):
        return pd.read_csv(folder / name, usecols=columns, dtype=str, keep_default_na=False)[
            columns
        ]

    mapping = read("mapping.csv", MAP)
    terms = read("results.csv.gz", TERMS)
    check(
        (digest(mapping, ["platform", "feature"]), digest(terms, KEY)) == EXPECTED,
        "Annotation projection changed. Use the matching Supplementary Data 1 release.",
    )
    return mapping, terms


def synthetic():
    """Construct illustrative summaries and four arbitrary sets per library."""
    markers, maps, sets = {}, [], []
    for platform, k in ASSAYS.items():
        ids = [f"SIM_{platform}_{i:04d}" for i in range(k)]
        sequence = np.arange(k)
        p = np.where(sequence % 13 == 0, 0.001 / k, 0.5)
        frame = pd.DataFrame(
            dict(
                feature=ids,
                status="ok",
                n=400,
                beta=np.where(sequence % 2 == 0, 0.1, -0.1),
                p=p,
                p_bonf=np.minimum(1, k * p),
                K=k,
            )
        )
        if platform == "Protein":
            frame.loc[k - 1, "status"] = "invalid"
            frame.loc[k - 1, ["beta", "p", "p_bonf"]] = np.nan
        markers[platform] = frame
        crosswalk = pd.DataFrame(
            dict(feature=ids, platform=platform, entity=ids, mapping="synthetic", chebi="")
        )
        for offset, lib in enumerate(FAMILIES[platform]):
            crosswalk["included_" + lib] = np.where(sequence < k - offset - 1, "True", "False")
            for i, indices in enumerate(((0, 13, 26, 39), (1, 2, 3), (0, 1, 2), (5, 13, 14))):
                members = ";".join(ids[j] for j in indices)
                sets.append((platform, lib, f"SIM{i}", f"Synthetic set {i}", members))
        maps.append(crosswalk)
    return markers, pd.concat(maps, ignore_index=True).fillna(""), pd.DataFrame(sets, columns=TERMS)


def prepare(platform, markers, mapping):
    k = ASSAYS[platform]
    d = markers[MARKERS].set_index("feature", verify_integrity=True)
    a = mapping[mapping.platform == platform].set_index("feature", verify_integrity=True)
    check(
        len(d) == k and d.K.eq(k).all() and set(d.index) == set(a.index),
        f"{platform}: check assay names, panel size and Bonferroni denominator",
    )
    d = d.join(a, validate="one_to_one")
    ok = d.status.eq("ok")
    check(
        d.status.notna().all()
        and d.loc[ok, "p"].between(0, 1).all()
        and np.isfinite(d.loc[ok, "beta"]).all()
        and (d.loc[ok, "n"] > 0).all()
        and np.allclose(
            d.loc[ok, "p_bonf"], np.minimum(1, k * d.loc[ok, "p"]), rtol=1e-8, atol=1e-300
        ),
        f"{platform}: invalid fitted statistics or incompatible marker correction",
    )
    d["selected"] = ok & (k * d.p < 0.05)
    d["estimable"] = ok
    return d.drop(columns="K")


def analyse(d, platform, library, terms):
    # The union of tested sets omits mapped assays in too-small sets.
    # Use the full annotation background, defined before set-size filtering.
    included = d["included_" + library].eq("True")
    entities = d.loc[included, "entity"]
    check(
        d.loc[included, "estimable"].all() and entities.ne("").all() and entities.is_unique,
        f"{platform} {library}: the projected background requires unique estimable assays",
    )
    background = set(entities.index)
    hits = set(d.index[d.selected]) & background
    positive = set(d.index[d.beta > 0]) & hits
    total, selected = len(background), len(hits)
    check(0 < selected < total, f"{platform} {library}: empty or saturated foreground")
    rows = []
    for term in terms.itertuples(index=False):
        fields = term.background_fields.split(";")
        members = set(fields)
        minimum = 3 if platform == "Protein" else 2
        check(
            len(members) == len(fields) and members < background and len(members) >= minimum,
            f"{library}: invalid projected set {term.term_id}",
        )
        overlap = hits & members
        npos = len(overlap & positive)
        rows.append(
            (
                term.term_id,
                term.term,
                len(members),
                len(overlap),
                npos,
                len(overlap) - npos,
                ";".join(sorted(entities.at[x] for x in overlap)),
                ";".join(sorted(overlap)),
                ";".join(sorted(members)),
            )
        )
    check(rows, f"{library}: no eligible sets")
    r = pd.DataFrame(
        rows,
        columns=[
            "term_id",
            "term",
            "n_term",
            "n_overlap",
            "n_positive",
            "n_negative",
            "members",
            "hit_fields",
            "background_fields",
        ],
    )
    r["platform"], r["library"] = platform, library
    r["n_background"], r["n_selected"] = total, selected
    r["expected"] = r.n_term * selected / total
    r["fold_enrichment"] = r.n_overlap / r.expected
    r["p"] = hypergeom.sf(r.n_overlap - 1, total, r.n_term, selected)
    r["k"] = len(r)
    r["p_bonf"] = np.minimum(1, r.k * r.p)
    check(
        r.p.between(0, 1).all() and r.loc[r.n_overlap == 0, "p"].eq(1).all(),
        f"{library}: invalid probability",
    )
    for t in r.nsmallest(3, "p").itertuples():
        contingency = [
            [t.n_overlap, t.n_term - t.n_overlap],
            [selected - t.n_overlap, total - t.n_term - selected + t.n_overlap],
        ]
        prob = fisher_exact(contingency, alternative="greater")[1]
        check(np.isclose(prob, t.p, rtol=1e-7, atol=1e-300), f"{library}: Fisher check failed")
    return r


def run(markers, mapping, terms):
    frames, maps = [], []
    by_library = terms.groupby(["platform", "library"])
    for platform, libraries in FAMILIES.items():
        d = prepare(platform, markers[platform], mapping)
        maps.append(d.reset_index())
        for library in libraries:
            frames.append(analyse(d, platform, library, by_library.get_group((platform, library))))
    r = pd.concat(frames, ignore_index=True)
    check(len(r) == len(terms) and not r.duplicated(KEY).any(), "Unexpected or duplicate terms")
    r["k_global"] = len(r)
    r["p_global"] = np.minimum(1, r.p * len(r))
    r["k_platform"] = r.groupby("platform").p.transform("size")
    r["p_platform"] = np.minimum(1, r.p * r.k_platform)
    r = r[
        KEY
        + [
            "term",
            "n_background",
            "n_selected",
            "n_term",
            "n_overlap",
            "expected",
            "fold_enrichment",
            "p",
            "k",
            "p_bonf",
            "k_global",
            "p_global",
            "members",
            "n_positive",
            "n_negative",
            "k_platform",
            "p_platform",
            "hit_fields",
            "background_fields",
        ]
    ].sort_values(["platform", "library", "p", "term_id"])
    coverage = r.groupby(["platform", "library"], as_index=False).agg(
        n_background=("n_background", "first"),
        n_selected=("n_selected", "first"),
        k=("k", "first"),
        n_significant=("p_bonf", lambda p: (p < 0.05).sum()),
    )
    coverage["status"] = "tested"
    focal = ((r.platform == "Protein") & (r.library == "GO_BP")) | (
        (r.platform == "NMR") & (r.library == "NMR_groups")
    )
    table = r[focal | (r.p_bonf < 0.05)].sort_values(
        ["platform", "library", "p", "term_id"], ascending=[False, True, True, True]
    )
    table = table[
        KEY
        + [
            "term",
            "n_background",
            "n_selected",
            "n_term",
            "n_overlap",
            "n_positive",
            "n_negative",
            "expected",
            "fold_enrichment",
            "p",
            "k",
            "p_bonf",
            "p_global",
            "members",
        ]
    ]
    return {
        "results.csv.gz": r,
        "coverage.csv": coverage,
        "mapping.csv": pd.concat(maps, ignore_index=True),
        "T07.csv": table,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("marker_dir", type=Path, help="Main marker results, ignored in demo mode")
    parser.add_argument("outdir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--annotations", type=Path, help="Supplementary Data 1 directory")
    mode.add_argument("--demo", action="store_true", help="Use fully synthetic examples")
    args = parser.parse_args()
    if args.demo:
        inputs = synthetic()
        print("Synthetic example only. All enrichments use fictitious assays and sets.")
    else:
        check(
            args.outdir.resolve() != args.annotations.resolve(), "Keep the reference files separate"
        )
        scans = {
            platform: pd.read_csv(
                args.marker_dir / (platform.lower() + ".csv"),
                dtype={"feature": str},
                usecols=MARKERS,
                float_precision="round_trip",
            )
            for platform in FAMILIES
        }
        inputs = scans, *annotations(args.annotations)
    outputs = run(*inputs)
    args.outdir.mkdir(parents=True, exist_ok=True)
    for filename, frame in outputs.items():
        frame.to_csv(args.outdir / filename, index=False, float_format="%.17g")
    print(
        f"{len(outputs['results.csv.gz']):,} tests across {len(outputs['coverage.csv'])} libraries"
    )


if __name__ == "__main__":
    main()
