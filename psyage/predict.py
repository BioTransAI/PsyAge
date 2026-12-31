"""Apply a development-trained CatBoost bundle to original-direction MHQ1 responses."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from .cohort import encode, FIELDS, ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(model, medians, folder, source):
    folder.mkdir(parents=True, exist_ok=False)
    dest = folder / "age.cbm"
    # Exclude incidental system, file and training-log metadata from portable bundles.
    metadata = model.get_metadata()
    for key in list(metadata.keys()):
        del metadata[key]
    model.save_model(str(dest), format="cbm")
    spec = dict(
        source=source,
        target="chronological age at MHQ1 (years)",
        fields=FIELDS,
        medians=np.asarray(medians).tolist(),
        trees=model.tree_count_,
        items_sha256=sha(ROOT / "definitions/items.csv"),
        model_sha256=sha(dest),
    )
    (folder / "spec.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n")


def apply(folder, raw):
    spec = json.loads((folder / "spec.json").read_text())
    path = folder / "age.cbm"
    if (
        spec["fields"] != FIELDS
        or spec["items_sha256"] != sha(ROOT / "definitions/items.csv")
        or spec["model_sha256"] != sha(path)
    ):
        raise ValueError("Model, field order or item dictionary changed")
    med = np.asarray(spec["medians"], np.float32)
    if med.shape != (60,) or not np.isfinite(med).all():
        raise ValueError("Invalid median vector")
    x = encode(raw).to_numpy()
    nmiss = np.isnan(x).sum(1)
    if (nmiss > 6).any():
        raise ValueError("More than six missing items on one or more rows")
    model = CatBoostRegressor().load_model(str(path))
    if model.tree_count_ != spec["trees"] or len(model.feature_names_) != 60:
        raise ValueError("Unexpected model dimensions")
    values = model.predict(np.where(np.isnan(x), med, x), thread_count=1)
    return pd.DataFrame(
        dict(eid=raw.eid, psyage_years=values, imputed=nmiss, source=spec["source"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = pd.read_csv(args.input, dtype={"eid": str})
    if data.eid.isna().any() or data.eid.duplicated().any():
        raise ValueError("Supply a unique, nonmissing row key in eid")
    result = apply(args.bundle, data)
    result.to_csv(args.output, index=False, mode="x")
    print(f"Predicted {len(result)} ages using {result.source.iat[0]}")
