"""Reproduce the chronological ad-click experiment."""
import argparse
import hashlib
import json
import os
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from predict import ROOT, USAGE, CHECKPOINT, validate_usage

TARGET = "Clicked on Ad"
REPORT = ROOT / "reports"
DIGEST = "00f638aa4103ebf52935d3a62a60328100cc02a8111ca2b4769b4b3596f498f9"
SETTINGS = dict(C=1, penalty="l2", solver="lbfgs", tol=0.0001, max_iter=500)
CLASSES = {0: "No click", 1: "Click"}


def load_split(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Checksum mismatch. Place the original unmodified advertising.csv in data/.")
    df = pd.read_csv(path)
    expected = {*USAGE, TARGET, "Timestamp", "Age", "Area Income", "Male", "City", "Country", "Ad Topic Line"}
    if set(df) != expected or df.shape != (1000, 10) or df.isna().any().any() or df.duplicated().any():
        raise ValueError("Expected the complete reference table with 1000 unique rows and ten columns.")
    df = validate_usage(df)
    if df[TARGET].value_counts().to_dict() != {0: 500, 1: 500}:
        raise ValueError("Expected exactly 500 zeros and 500 ones.")
    df.Timestamp = pd.to_datetime(df.Timestamp, errors="raise")
    df = df.sort_values("Timestamp")
    parts = [df.iloc[:700], df.iloc[700:850], df.iloc[850:]]
    assert df.Timestamp.is_unique and df.Timestamp.is_monotonic_increasing
    assert parts[0].Timestamp.max() < parts[1].Timestamp.min() <= parts[1].Timestamp.max() < parts[2].Timestamp.min()
    assert len(set.union(*(set(p.index) for p in parts))) == sum(map(len, parts))
    assert [p[TARGET].sum() for p in parts] == [348, 73, 79]
    return parts


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(REPORT / name, dpi=135)
    plt.close(fig)


def explore(train):
    REPORT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for field, ax in zip(USAGE, axes):
        bins = np.histogram_bin_edges(train[field], bins=16)
        for label, group in train.groupby(TARGET):
            ax.hist(group[field], bins=bins, alpha=.55, label=CLASSES[label])
        ax.set(xlabel=f"{field}\n(source units)", ylabel="Training impressions")
        ax.legend()
    save_plot(fig, "usage.png")
    weekly = train.set_index("Timestamp")[TARGET].resample("W-SUN").agg(["mean", "size"])
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5))
    axes[0].plot(weekly.index, weekly["mean"], marker=".")
    axes[0].set_ylabel("Clicks / impressions")
    axes[1].bar(weekly.index, weekly["size"], width=5)
    axes[1].set(xlabel="Week ending Sunday", ylabel="Training impressions")
    save_plot(fig, "weekly.png")
    weekly.to_csv(REPORT / "weekly.csv")
    return train.groupby(TARGET)[USAGE].median(), weekly


def cutoff(y, scores):
    precision, recall, thresholds = metrics.precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2*p*r, p+r, out=np.zeros_like(p), where=(p+r)>0)
    return float(thresholds[np.flatnonzero(np.isclose(f1, f1.max(), atol=1e-14, rtol=0))[-1]])


def fit(train, valid):
    models = {}
    for name, fields in [("Prevalence", USAGE[:1]), ("Site", USAGE[:1]), ("Site + internet", USAGE)]:
        model = DummyClassifier(strategy="prior") if name == "Prevalence" else make_pipeline(StandardScaler(), LogisticRegression(**SETTINGS))
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(train[fields], train[TARGET])
        scores = model.predict_proba(valid[fields])[:, 1]
        models[name] = dict(pipeline=model, features=fields, threshold=cutoff(valid[TARGET], scores),
                            validation_ap=metrics.average_precision_score(valid[TARGET], scores), classes=CLASSES,
                            ranges={f: [train[f].min(), train[f].max()] for f in USAGE})
    winner = max(["Site", "Site + internet"], key=lambda n: models[n]["validation_ap"])
    CHECKPOINT.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CHECKPOINT.parent, delete=False) as tmp:
        joblib.dump(models[winner], tmp)
    os.replace(tmp.name, CHECKPOINT)
    return models, winner


def evaluate(parts, models, winner):
    train, valid, test = parts
    y = test[TARGET]
    summary, classes = [], []
    for name, item in models.items():
        scores = item["pipeline"].predict_proba(test[item["features"]])[:, 1]
        pred = (scores >= item["threshold"]).astype(int)
        summary.append(dict(model=name, validation_ap=item["validation_ap"], cutoff=item["threshold"],
                            AP=metrics.average_precision_score(y, scores), ROC_AUC=metrics.roc_auc_score(y, scores),
                            accuracy=metrics.accuracy_score(y, pred), Brier=metrics.brier_score_loss(y, scores)))
        for label, values in zip(CLASSES.values(), zip(*metrics.precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0))):
            classes.append(dict(model=name, label=label, **dict(zip(["precision","recall","F1","count"],values))))
        if name != winner:
            continue
        saved = joblib.load(CHECKPOINT)
        np.testing.assert_allclose(scores, saved["pipeline"].predict_proba(test[saved["features"]])[:, 1], atol=1e-8, rtol=0)
        display = metrics.PrecisionRecallDisplay.from_predictions(y, scores, name=name)
        save_plot(display.figure_, "precision_recall.png")
        for norm, filename in [(None, "confusion_counts"), ("true", "confusion_normalized")]:
            display = metrics.ConfusionMatrixDisplay.from_predictions(y, pred, normalize=norm, display_labels=list(CLASSES.values()), cmap="Blues")
            save_plot(display.figure_, filename + ".png")
        errors = test[["Timestamp", *USAGE, TARGET]].assign(predicted=pred, probability=scores)
        errors[y != pred].groupby(TARGET).head(1).to_csv(REPORT / "errors.csv", index=False)
        coef = item["pipeline"][-1].coef_[0]
        pd.DataFrame({"feature": item["features"], "log_odds_change_per_training_sd": coef}).to_csv(REPORT / "coefficients.csv", index=False)
    all_rows = pd.concat(parts)
    metadata = dict(selected=winner, sha256=DIGEST, settings=SETTINGS,
                    repeated_pair_groups=int((all_rows.groupby(USAGE).size()>1).sum()),
                    splits=[dict(rows=len(p), clicks=int(p[TARGET].sum()), start=str(p.Timestamp.min()), end=str(p.Timestamp.max())) for p in parts],
                    versions={p: version(p) for p in ["numpy","pandas","scikit-learn","joblib","matplotlib","streamlit","nbconvert","ipykernel","pytest"]})
    (REPORT / "run.json").write_text(json.dumps(metadata, indent=2))
    pd.DataFrame(classes).to_csv(REPORT / "per_class.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(REPORT / "metrics.csv", index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=ROOT / "data/advertising.csv")
    parts = load_split(parser.parse_args().data)
    explore(parts[0])
    print(evaluate(parts, *fit(*parts[:2])).to_string(index=False))
