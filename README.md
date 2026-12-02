# Ad Click Review

Rank historical impressions by estimated click probability. Does adding daily internet usage to daily site time improve the ranking of later clicks? In the final 150 impressions, adding internet usage raised average precision by 0.0294. Average precision summarizes precision as progressively more clicked impressions are retrieved.

![The local review app ranking three invented impressions](reports/review.png)

## Reproduce locally on macOS

Place the original advertising.csv in data/. Training verifies the SHA-256, schema, class counts, dates and split integrity. Keep the reference file local because its original publisher and redistribution terms are unspecified. The example batch contains invented records.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name ad-clicks
mkdir -p reports
jupyter nbconvert --execute --to notebook notebooks/ad_clicks.ipynb --ExecutePreprocessor.kernel_name=ad-clicks --output ad_clicks.executed.ipynb --output-dir=reports
python -m pytest -q
python predict.py --input examples/batch.csv
python -m streamlit run app.py
~~~

To regenerate reports and the checkpoint without Jupyter, run `python train.py --data data/advertising.csv`. The app and CLI load the trusted local artifacts/ad_click.joblib. Choose **Load example batch**, then **Rank impressions**, or upload a CSV with the headers in examples/batch.csv. Range flags identify extrapolation. The chart displays up to 20 highest-scoring records and the table includes the full batch.

## Experiment

The 1,000 timestamp-ordered impressions comprise 700 training records (348 clicks), 150 validation records (73 clicks), and 150 test records (79 clicks). Training fits both the scaler and the logistic model. Validation average precision selects the logistic variant, favoring site time on ties. Each model uses its own maximum-F1 validation cutoff, favoring the higher cutoff on ties. Testing uses these frozen choices.

| Model | Validation AP | Test AP | Test ROC-AUC | Test accuracy | Test Brier |
|---|---:|---:|---:|---:|---:|
| Training prevalence | 0.4867 | 0.5267 | 0.5000 | 0.5267 | 0.2502 |
| Site time | 0.9348 | 0.9461 | 0.9152 | 0.8800 | 0.1002 |
| Site time and internet usage | 0.9842 | 0.9755 | 0.9647 | 0.9067 | 0.0673 |

At the selected cutoff of 0.6711, the model retrieved 67 of 79 clicks and flagged 2 of 71 non-clicks. Holding the other predictor fixed, a one-training-standard-deviation increase in site time lowered estimated click log-odds by 2.414. The corresponding decrease for internet usage was 2.720.

The June 20 false positive received a score of 0.953 with site time 54.35 and internet usage 164.02. The June 26 false negative scored 0.211 with values 84.29 and 160.33. **Student interpretation of one error** ____________________

Both durations are treated as prior summaries available at scoring. The source gives neither measurement windows nor units, so the experiment is retrospective. The sample's 50% click rate cannot establish live campaign prevalence. Zero predictor pairs repeat. Even matching usage values would be insufficient to identify a person, and the file has no user ID for checking person-level overlap. Headlines, geography and demographic fields are excluded.

[Executed analysis and plots](reports/ad_clicks.executed.ipynb) · [Per-class results](reports/per_class.csv) · [Run settings, dates and versions](reports/run.json) · [Error examples](reports/errors.csv)
