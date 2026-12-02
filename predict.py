"""Shared scoring entry point for Ad Click Review."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "artifacts/ad_click.joblib"
USAGE = ["Daily Time Spent on Site", "Daily Internet Usage"]


def validate_usage(frame):
    frame = frame.copy()
    for field in USAGE:
        values = pd.to_numeric(frame[field], errors="coerce")
        invalid = ~np.isfinite(values) | (values < 0)
        if invalid.any():
            rows = (np.flatnonzero(invalid) + 2).tolist()
            raise ValueError(f"{field} requires finite nonnegative numbers at CSV rows {rows}")
        frame[field] = values
    return frame


def rank(batch, checkpoint):
    missing = set(["id", *USAGE]) - set(batch)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    if batch.empty:
        raise ValueError("Include at least one impression.")
    frame = validate_usage(batch)[["id", *USAGE]].copy()
    ids = frame["id"].astype("string").str.strip()
    invalid = ids.isna() | ids.eq("") | ids.duplicated(keep=False)
    if invalid.any():
        raise ValueError(f"Provide unique nonempty IDs at CSV rows {(np.flatnonzero(invalid) + 2).tolist()}")
    frame["id"] = ids
    features = checkpoint["features"]
    frame["probability"] = checkpoint["pipeline"].predict_proba(frame[features])[:, 1]
    frame["cutoff"] = checkpoint["threshold"]
    frame["label"] = (frame.probability >= frame.cutoff).astype(int).map(checkpoint["classes"])
    frame["outside_training_range"] = False
    for field in USAGE:
        frame["outside_training_range"] |= ~frame[field].between(*checkpoint["ranges"][field])
    return frame.sort_values("probability", ascending=False, kind="stable").reset_index(drop=True)


def read_batch(source):
    return pd.read_csv(source, dtype={"id": "string"}, keep_default_na=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    try:
        print(rank(read_batch(args.input), joblib.load(CHECKPOINT)).to_csv(index=False), end="")
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
