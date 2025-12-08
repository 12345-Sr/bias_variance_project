import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.preprocessing import load_csv, split_features_target, train_test_preprocess, is_classification
from src.training import train_and_evaluate_models
from src.tuning import tune_model
from src.models import get_regression_models, get_classification_models

st.set_page_config(layout="wide", page_title="Bias-Variance Dashboard", page_icon="🚀")
st.title("📊 Bias-Variance Model Evaluation Dashboard")

# Sidebar
st.sidebar.header("Dataset & Settings")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"], key="upload_main")
use_sample = st.sidebar.checkbox("Use sample synthetic dataset", value=False)
if use_sample and uploaded is None:
    # generate simple sample
    df_sample = pd.DataFrame({"X": np.linspace(-3,3,200)})
    df_sample["y"] = df_sample["X"]**3 + np.random.normal(0,3,size=df_sample.shape[0])
    df = df_sample
    st.sidebar.info("Using built-in sample regression dataset.")
elif uploaded:
    df = load_csv(uploaded)
else:
    df = None

target_col = st.sidebar.text_input("Target column name")
n_bootstraps = st.sidebar.slider("Bootstraps (bias/variance)", 5, 50, 10)
test_size = st.sidebar.slider("Test set (%)", 10, 50, 20)
n_estimators = st.sidebar.slider("Estimators (RF/GB)", 10, 200, 50)
do_tune = st.sidebar.checkbox("Enable lightweight tuning (RandomizedSearch)", value=False)

if df is not None and target_col:
    st.header("Dataset Preview")
    st.dataframe(df.head())

    # Basic checks
    if target_col not in df.columns:
        st.error(f"Target {target_col} not in dataset columns.")
        st.stop()

    # Auto detect problem type
    problem_type = "classification" if is_classification(df[target_col]) else "regression"
    st.info(f"Detected problem type: **{problem_type}** (heuristic)")

    # Quick run button
    if st.button("Run evaluation", key="run_eval"):
        with st.spinner("Training and evaluating models (this may take a while)..."):
            # tune params skeleton if enabled
            tune_params = None
            if do_tune:
                # small param distributions for speed
                tune_params = {
                    "RandomForest": {"n_estimators": [n_estimators, n_estimators*2], "max_depth": [None,5,10]},
                    "GradientBoosting": {"n_estimators": [n_estimators, n_estimators*2], "max_depth": [3,5,8]},
                }
            results = train_and_evaluate_models(df, target_col, problem_type=problem_type, test_size=test_size/100, n_estimators=n_estimators, n_bootstraps=n_bootstraps, do_tune=do_tune, tune_params=tune_params)
        # results is dict per model
        rows = []
        for k,v in results.items():
            perf = v.get("performance", {})
            metric = perf.get("r2") or perf.get("accuracy") or perf.get("mse")
            rows.append({
                "Model": k,
                "Metric": metric,
                "Bias": v.get("bias"),
                "Variance": v.get("variance"),
                "Noise": v.get("noise"),
                "MLflowRun": v.get("mlflow_run_id")
            })
        results_df = pd.DataFrame(rows).sort_values(by="Metric", ascending=(problem_type=="regression"))
        st.subheader("Model results")
        st.dataframe(results_df.style.highlight_max(subset=["Metric"], color="lightgreen"))

        # Bias vs Variance scatter
        fig, ax = plt.subplots(figsize=(8,5))
        sns.scatterplot(data=results_df, x="Bias", y="Variance", size="Metric", legend=False)
        for i,r in results_df.iterrows():
            ax.text(r.Bias, r.Variance, r.Model)
        st.pyplot(fig)

        # Best model
        best = results_df.iloc[0]
        st.success(f"Best model: {best.Model} — metric: {best.Metric:.4f}")

        # Save best model details button
        if st.button("Save best model info"):
            st.write("Saved: (shown in UI).")
            st.write(best.to_dict())

else:
    st.info("Upload a CSV or use the sample dataset. Then set the target column and press 'Run evaluation'.")
