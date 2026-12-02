import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from predict import CHECKPOINT, ROOT, USAGE, rank, read_batch

st.set_page_config(page_title="Ad Click Review", layout="wide")
st.title("Ad Click Review")


@st.cache_resource
def load_model(modified):
    return joblib.load(CHECKPOINT)


if not CHECKPOINT.exists():
    st.error("Run python train.py to create the local checkpoint.")
    st.stop()
model = load_model(CHECKPOINT.stat().st_mtime_ns)
if st.radio("View", ["Rank impressions", "Test performance"], horizontal=True) == "Test performance":
    for table in ["metrics", "per_class"]:
        st.dataframe(pd.read_csv(ROOT / f"reports/{table}.csv"), hide_index=True)
    st.image(str(ROOT / "reports/confusion_counts.png"), width=500)
    st.stop()

st.caption("Retrospective estimates from historical usage summaries. Durations are in source units.")
if st.button("Load example batch"):
    st.session_state.example = True
upload = st.file_uploader("Upload a CSV with id, Daily Time Spent on Site and Daily Internet Usage", type="csv")
source = upload.getvalue() if upload is not None else ((ROOT / "examples/batch.csv").read_bytes() if st.session_state.get("example") else None)
if st.session_state.get("source") != source:
    st.session_state.pop("results", None)
    st.session_state.source = source
if st.button("Rank impressions", disabled=source is None):
    from io import BytesIO
    try:
        st.session_state.results = rank(read_batch(BytesIO(source)), model)
    except (ValueError, UnicodeError) as exc:
        st.error(str(exc))
if "results" in st.session_state:
    rows = st.session_state.results
    st.dataframe(rows, hide_index=True)
    fig, ax = plt.subplots(figsize=(7, 2.8))
    chart = rows.head(20).iloc[::-1]
    ax.barh(chart.id, chart.probability, color="#287a82")
    ax.axvline(model["threshold"], color="#90391f", linestyle="--", label="Saved cutoff")
    ax.set(xlim=(0, 1), xlabel="Estimated click probability", ylabel="Impression ID")
    ax.legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    selected = st.selectbox("Inspect impression", rows.id)
    row = rows.set_index("id").loc[[selected]]
    if row.outside_training_range.iloc[0]:
        st.warning("Usage falls outside the observed training range.")
    inputs = row[model["features"]]
    st.dataframe(pd.DataFrame({"Source value":row[USAGE].iloc[0], "Standardized model input":pd.Series(model["pipeline"][0].transform(inputs)[0], index=inputs.columns)}))
