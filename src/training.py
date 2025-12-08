import mlflow
import mlflow.sklearn
from typing import Dict, Any
from .models import get_regression_models, get_classification_models
from .evaluation import evaluate_model_performance, bias_variance_decomposition
from .tuning import tune_model

def train_and_evaluate_models(df, target_col, problem_type=None, test_size=0.2, n_estimators=100, n_bootstraps=20, do_tune=False, tune_params=None):
    """
    High-level training orchestration used by Streamlit and Flask.
    Returns a dict of results for each model containing metrics, bias/variance, and optionally logged mlflow run id.
    """
    from .preprocessing import split_features_target, train_test_preprocess, load_csv

    X, y = split_features_target(df, target_col)
    X_train, X_test, y_train, y_test, preprocessor = train_test_preprocess(X, y, test_size=test_size, scale=True)
    if problem_type is None:
        from .preprocessing import is_classification
        problem_type = "classification" if is_classification(y) else "regression"

    models = get_classification_models(n_estimators) if problem_type == "classification" else get_regression_models(n_estimators)
    results = {}

    for name, model in models.items():
        run_info = {}
        tuned_params = {}
        m = model
        if do_tune and name in (tune_params or {}):
            param_dist = tune_params[name]
            m, tuned_params = tune_model(model, X_train, y_train, param_distributions=param_dist, scoring=("accuracy" if problem_type=="classification" else "r2"))
            run_info['tuned_params'] = tuned_params

        # Fit the model
        m.fit(X_train, y_train)
        perf = evaluate_model_performance(m, X_test, y_test, problem_type=problem_type)
        bias, var, noise = bias_variance_decomposition(m, X_train, y_train, X_test, y_test, problem_type=problem_type, n_bootstraps=n_bootstraps, n_jobs=-1)

        # Log to MLflow (if tracking URI configured)
        try:
            with mlflow.start_run(run_name=f"{name}_run") as run:
                mlflow.log_params({"model": name, "n_estimators": n_estimators})
                mlflow.log_metrics(perf)
                mlflow.log_metric("bias", bias)
                mlflow.log_metric("variance", var)
                if noise is not None:
                    mlflow.log_metric("noise", noise)
                mlflow.sklearn.log_model(m, artifact_path="model")
                run_info['mlflow_run_id'] = run.info.run_id
        except Exception:
            # MLflow optional: continue on fail
            run_info['mlflow_run_id'] = None

        run_info.update({"performance": perf, "bias": bias, "variance": var, "noise": noise, "model_name": name, "tuned_params": tuned_params})
        results[name] = run_info
    return results
