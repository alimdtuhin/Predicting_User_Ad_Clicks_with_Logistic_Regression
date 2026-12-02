import io
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predict import CHECKPOINT, ROOT, USAGE, rank, read_batch
from train import cutoff, load_split


def test_reference_and_corruption(tmp_path):
    assert list(map(len, load_split(ROOT / "data/advertising.csv"))) == [700, 150, 150]
    changed = tmp_path / "changed.csv"
    changed.write_text("edited")
    with pytest.raises(ValueError, match="Checksum"):
        load_split(changed)


@pytest.mark.parametrize("field,value", [("id", "demo-b"), ("id", ""), (USAGE[0], -1), (USAGE[1], np.inf), (USAGE[0], np.nan)])
def test_invalid_row(field, value):
    batch = read_batch(ROOT / "examples/batch.csv")
    batch.loc[0, field] = value
    with pytest.raises(ValueError, match="rows.*2"):
        rank(batch, joblib.load(CHECKPOINT))


def test_extreme_and_schema():
    batch = read_batch(ROOT / "examples/batch.csv")
    model = joblib.load(CHECKPOINT)
    with pytest.raises(ValueError, match="Missing CSV columns"):
        rank(batch.drop(columns="id"), model)
    batch.loc[0, USAGE[0]] = 10000
    assert rank(batch, model).set_index("id").loc["demo-a", "outside_training_range"]


def test_cutoff_tie():
    assert cutoff([1, 0, 0, 1], [.1, .2, .3, .4]) == .4


def test_cli_and_ui():
    output = subprocess.check_output([sys.executable, str(ROOT / "predict.py"), "--input", str(ROOT / "examples/batch.csv")], text=True)
    cli = pd.read_csv(io.StringIO(output))
    app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
    app.button[0].click().run()
    app.button[1].click().run()
    assert not app.exception
    pd.testing.assert_frame_equal(app.dataframe[0].value, cli, check_dtype=False)
    app.radio[0].set_value("Test performance").run()
    assert not app.exception and len(app.dataframe[0].value) == 3
