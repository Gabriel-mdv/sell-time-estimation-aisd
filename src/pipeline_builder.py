"""Factories for training-fitted preprocessing and diagnostic pipelines."""

from __future__ import annotations

from typing import Sequence

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from .transformers import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    CropMedianImputer,
    IQRCapper,
)


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
    cap_numeric_inputs: bool = False,
) -> Pipeline:
    """Create the final tree-model preprocessor.

    Medians, missingness indicators, clipping bounds (if selected), and one-hot
    categories are all learned only when this object is fitted on a training
    partition. Tree models intentionally receive unscaled numeric features.
    """

    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    indicator_features = [f"{feature}_was_missing" for feature in numeric_features]
    numeric_steps = [("fallback_imputer", SimpleImputer(strategy="median", add_indicator=False))]
    if cap_numeric_inputs:
        numeric_steps.append(("capper", IQRCapper()))
    numeric_pipeline = Pipeline(numeric_steps)
    categorical_pipeline = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    columns = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features + indicator_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("crop_median_imputer", CropMedianImputer(numeric_features=numeric_features)),
            ("columns", columns),
        ]
    )


def build_xgboost_pipeline(
    random_state: int = 42,
    cap_numeric_inputs: bool = False,
    objective: str = "reg:squarederror",
) -> Pipeline:
    """Return the reproducible tabular XGBoost candidate used for diagnostics."""

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(cap_numeric_inputs=cap_numeric_inputs)),
            (
                "model",
                XGBRegressor(
                    n_estimators=220,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    objective=objective,
                    eval_metric="mae",
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )


def build_ridge_pipeline(random_state: int = 42) -> Pipeline:
    """An interpretable, regularized reference pipeline for later model work."""

    indicator_features = [f"{feature}_was_missing" for feature in NUMERIC_FEATURES]
    columns = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    [
                        ("fallback_imputer", SimpleImputer(strategy="median", add_indicator=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES) + indicator_features,
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=True), list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    preprocessor = Pipeline(
        [
            ("crop_median_imputer", CropMedianImputer(numeric_features=NUMERIC_FEATURES)),
            ("columns", columns),
        ]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", Ridge(alpha=1.0, random_state=random_state))])


def build_pca_diagnostic_pipeline() -> Pipeline:
    """Training-only imputation and scaling for numerical PCA diagnostics."""

    indicator_features = [f"{feature}_was_missing" for feature in NUMERIC_FEATURES]
    columns = ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("fallback_imputer", SimpleImputer(strategy="median", add_indicator=False)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES) + indicator_features,
            )
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("crop_median_imputer", CropMedianImputer(numeric_features=NUMERIC_FEATURES)),
            ("columns", columns),
            ("pca", PCA(random_state=42)),
        ]
    )


def transformed_feature_names(preprocessor: Pipeline) -> list[str]:
    """Expose retained design-matrix names after fitting a preprocessor."""

    return list(preprocessor.named_steps["columns"].get_feature_names_out())
