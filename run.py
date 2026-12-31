"""Run the PsyAge analysis example or the manuscript protocol in a fresh directory."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["demo", "fixed", "search"])
    parser.add_argument(
        "--data", type=Path, help="Approved research inputs, required outside demo mode"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--jobs", type=int, default=2, help="Workers for independent measurement regressions"
    )
    args = parser.parse_args()
    demo = args.mode == "demo"
    if args.jobs < 1 or demo != (args.data is None):
        parser.error("Specify --data only for fixed or search, and a positive worker count")
    out = args.out.resolve()
    os.umask(0o077)
    if out.exists():
        parser.error("Choose a new output directory to keep runs separate")
    source = out / "input" if demo else args.data.resolve()
    if not demo:
        paths = [
            "survey.csv",
            "measurements.parquet",
            "imaging.parquet",
            "linkage.parquet",
            "blood/proteins.csv",
            "blood/metabolites.csv",
            "blood/training.csv",
            "annotations/mapping.csv",
            "annotations/results.csv.gz",
        ]
        missing = [s for s in paths if not (source / s).is_file()]
        if missing:
            parser.error("Supply the following approved study inputs first: " + ", ".join(missing))
    out.mkdir(mode=0o700, parents=True)
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    r = os.environ.get("RSCRIPT", "Rscript")
    py = sys.executable
    flag = ["--demo"] if demo else []
    timings = {}

    def execute(label, *cmd):
        print(f"\n{label}", flush=True)
        start = monotonic()
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)
        timings[label] = round(monotonic() - start, 2)

    if demo:
        execute("Generate independent synthetic records", py, "-m", "psyage.synthetic", source)
    cohort = out / "age/cohort.csv"
    execute(
        "Select and score the MHQ1 cohort",
        py,
        "-m",
        "psyage.train",
        source / "survey.csv",
        out / "age",
        "--mode",
        args.mode,
        "--threads",
        "1" if demo else "4",
    )
    if demo:
        execute(
            "Apply the packaged synthetic model",
            py,
            "-m",
            "psyage.predict",
            ROOT / "models/demo",
            source / "responses.csv",
            out / "predictions.csv",
        )
    execute(
        "Fit individual marker, performance and paired models",
        py,
        "measures/run.py",
        cohort,
        "-" if demo else source,
        out / "measures",
        "--parent",
        "--jobs",
        str(args.jobs),
        *flag,
    )
    execute(
        "Test annotation enrichment",
        py,
        "enrichment/run.py",
        "-" if demo else out / "measures",
        out / "enrichment",
        *(flag if demo else ["--annotations", source / "annotations"]),
    )
    execute(
        "Fit and compare molecular ages",
        py,
        "clocks/run.py",
        cohort,
        "-" if demo else source / "blood",
        out / "clocks",
        *flag,
    )
    execute("Verify clock models and common samples", py, "clocks/check.py", out / "clocks")
    execute(
        "Fit later imaging outcomes",
        py,
        "imaging/run.py",
        cohort,
        "-" if demo else source / "imaging.parquet",
        out / "imaging",
        *flag,
    )
    if demo:
        execute(
            "Generate synthetic event records", py, "clinical/demo.py", cohort, out / "events.csv"
        )
    else:
        execute(
            "Pair diagnoses with dates and audit registry months",
            py,
            "clinical/extract.py",
            cohort,
            source / "linkage.parquet",
            out / "events.csv",
            "--months",
            out / "monthly.csv",
        )
    execute(
        "Fit inpatient and mortality models",
        r,
        ROOT / "clinical/run.R",
        cohort,
        out / "events.csv",
        out / "clinical",
        *flag,
    )
    if demo:
        execute("Verify clinical boundaries", py, "clinical/check_demo.py", out / "clinical")
    execute("Collect manuscript results and verify output structure", py, "scripts/collect.py", out)
    report = dict(mode=args.mode, python=sys.version.split()[0], seconds=timings)
    (out / "completed.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nCompleted {args.mode} in {sum(timings.values()):.1f} seconds. Outputs in {out}")


if __name__ == "__main__":
    main()
