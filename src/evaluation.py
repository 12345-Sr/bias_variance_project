import numpy as np
from sklearn.base import clone
from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score

def bias_variance_decomposition(model, X_train, y_train, X_test, y_test, problem_type="regression", n_bootstraps=20, n_jobs=-1):
    """
    Returns bias, variance, noise estimates.
    Parallel bootstrap training using joblib.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)
    y_test = np.asarray(y_test)

    def _bootstrap(seed):
        rng = np.random.RandomState(seed)
        idx = rng.randint(0, X_train.shape[0], X_train.shape[0])
        Xs = X_train[idx]
        ys = y_train[idx]
        m = clone(model)
        m.fit(Xs, ys)
        preds = m.predict(X_test)
        return preds

    preds_all = Parallel(n_jobs=n_jobs)(delayed(_bootstrap)(i) for i in range(n_bootstraps))
    preds_all = np.array(preds_all)  # shape (n_bootstraps, n_samples)

    avg_pred = np.mean(preds_all, axis=0)
    variance = np.mean(np.var(preds_all, axis=0))
    if problem_type == "regression":
        bias = np.mean((y_test - avg_pred) ** 2)
        noise = np.mean((y_test - np.mean(y_test)) ** 2) - bias - variance
    else:
        # For classification approximate via predicted probabilities if available else via majority
        # Here we use 0/1 average pred rounding
        avg_pred_class = np.round(avg_pred).astype(int)
        bias = np.mean((y_test - avg_pred_class) ** 2)
        noise = None
    return float(bias), float(variance), float(noise) if noise is not None else None

def evaluate_model_performance(model, X_test, y_test, problem_type="regression"):
    preds = model.predict(X_test)
    if problem_type == "regression":
        mse = mean_squared_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        return {"mse": float(mse), "r2": float(r2)}
    else:
        acc = accuracy_score(y_test, preds)
        return {"accuracy": float(acc)}
