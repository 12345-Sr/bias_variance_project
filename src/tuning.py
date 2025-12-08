from sklearn.model_selection import RandomizedSearchCV
import numpy as np

def tune_model(model, X_train, y_train, param_distributions=None, n_iter=6, cv=2, scoring=None, random_state=42):
    """
    Lightweight RandomizedSearchCV wrapper to keep tuning fast in UI.
    """
    if not param_distributions:
        # no-tune
        return model, {}
    search = RandomizedSearchCV(model, param_distributions=param_distributions, n_iter=n_iter, cv=cv, scoring=scoring, n_jobs=-1, random_state=random_state)
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_
