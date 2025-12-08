import pandas as pd
import numpy as np
from typing import Tuple, Union, Any, List
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_csv(path_or_buffer: Union[str, Any]) -> pd.DataFrame:
    """
    Load CSV from path or file-like object
    """
    return pd.read_csv(path_or_buffer)

def identify_feature_types(df: pd.DataFrame):
    numeric = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = df.select_dtypes(exclude=["number"]).columns.tolist()
    return numeric, categorical

def split_features_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise ValueError(f"target column '{target_col}' not found in dataframe")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y

def is_classification(y: Union[pd.Series, np.ndarray]) -> bool:
    """
    Heuristic: if unique values <= 20 and dtype not float, treat as classification.
    """
    s = pd.Series(y)
    uniques = s.nunique(dropna=True)
    dtype = s.dtype
    if uniques <= 20 and (not np.issubdtype(dtype, np.floating) or uniques < 10):
        return True
    return False

def build_preprocessor(X: pd.DataFrame, scale: bool = True):
    numeric_features, categorical_features = identify_feature_types(X)
    transformers = []
    if numeric_features:
        num_pipeline_steps = [('imputer', SimpleImputer(strategy='median'))]
        if scale:
            num_pipeline_steps.append(('scaler', StandardScaler()))
        num_pipeline = Pipeline(num_pipeline_steps)
        transformers.append(('num', num_pipeline, numeric_features))

    if categorical_features:
        cat_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        transformers.append(('cat', cat_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers, remainder='drop')
    return preprocessor

def train_test_preprocess(
    X: pd.DataFrame,
    y: Union[pd.Series, np.ndarray],
    test_size: float = 0.2,
    random_state: int = 42,
    scale: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """
    Returns X_train, X_test, y_train, y_test, fitted_preprocessor
    """
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if is_classification(y) else None
    )
    preprocessor = build_preprocessor(X, scale=scale)
    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)
    return X_train, X_test, y_train.values, y_test.values, preprocessor
