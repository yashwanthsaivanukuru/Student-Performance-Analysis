import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 1. Prepare dataset

def prepare_features(df, include_previous_grades=True):

    data = df.copy()

    drop_columns = ["G3", "performance"]

    if not include_previous_grades:
        drop_columns.extend(["G1", "G2"])

    X = data.drop(
        columns=drop_columns,
        errors="ignore"
    )

    y = data["G3"]

    return X, y


# 2. Prepare categorical and numerical features

def create_preprocessor(X):

    categorical_columns = X.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include="number"
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="first",
                    sparse_output=False
                ),
                categorical_columns
            ),
            (
                "numerical",
                "passthrough",
                numerical_columns
            )
        ]
    )

    return preprocessor


# 3. Evaluate model performance

def evaluate_model(y_test, predictions):

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }


# 4. Train machine learning models

def train_models(
    df,
    include_previous_grades=True,
    test_size=0.20,
    random_state=42
):

    X, y = prepare_features(
        df,
        include_previous_grades
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state
        )
    )

    models = {
        "Baseline": DummyRegressor(
            strategy="mean"
        ),

        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1
        )
    }

    results = []
    cv_rows = []
    trained_models = {}
    model_predictions = {}

    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(X_train)
                ),
                (
                    "model",
                    model
                )
            ]
        )

        cv = cross_validate(pipeline, X_train, y_train,
                            cv=KFold(n_splits=5, shuffle=True, random_state=random_state),
                            scoring={"MAE":"neg_mean_absolute_error", "RMSE":"neg_root_mean_squared_error", "R2":"r2"},
                            error_score="raise")
        row = {"Model": model_name}
        for metric in ["MAE", "RMSE", "R2"]:
            values = cv[f"test_{metric}"] * (-1 if metric != "R2" else 1)
            row[f"{metric} Mean"] = values.mean()
            row[f"{metric} SD"] = values.std(ddof=1)
        cv_rows.append(row)
        pipeline.fit(
            X_train,
            y_train
        )

        predictions = pipeline.predict(
            X_test
        )

        metrics = evaluate_model(
            y_test,
            predictions
        )

        results.append({
            "Model": model_name,
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "R2": metrics["R2"]
        })

        trained_models[model_name] = pipeline

        model_predictions[model_name] = (
            predictions
        )

    results_df = pd.DataFrame(results)

    return {
        "results": results_df,
        "cv_results": pd.DataFrame(cv_rows),
        "permutation": pd.DataFrame({"Feature": X_test.columns, "Importance": (pi := permutation_importance(trained_models["Random Forest"], X_test, y_test, scoring="neg_mean_absolute_error", n_repeats=5, random_state=random_state)).importances_mean, "SD": pi.importances_std}).sort_values("Importance", ascending=False),
        "models": trained_models,
        "predictions": model_predictions,
        "y_test": y_test,
        "training_size": len(X_train),
        "testing_size": len(X_test),
        "feature_count": X.shape[1]
    }


# 5. Compare both prediction scenarios

def compare_prediction_scenarios(df):

    full_results = train_models(
        df,
        include_previous_grades=True
    )

    early_results = train_models(
        df,
        include_previous_grades=False
    )

    full_table = full_results["results"].copy()

    full_table.insert(
        0,
        "Scenario",
        "With Previous Grades"
    )

    early_table = early_results["results"].copy()

    early_table.insert(
        0,
        "Scenario",
        "Without Previous Grades"
    )

    comparison = pd.concat(
        [full_table, early_table],
        ignore_index=True
    )

    return {
        "comparison": comparison,
        "full_results": full_results,
        "early_results": early_results
    }


# 6. Actual vs predicted grades visualization

def create_prediction_plot(
    y_test,
    predictions,
    model_name
):

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    ax.scatter(
        y_test,
        predictions,
        alpha=0.6,
        color="royalblue",
        edgecolors="black",
        linewidths=0.3
    )

    lower = min(
        y_test.min(),
        predictions.min()
    )

    upper = max(
        y_test.max(),
        predictions.max()
    )

    ax.plot(
        [lower, upper],
        [lower, upper],
        color="red",
        linestyle="--",
        label="Perfect Prediction"
    )

    ax.set_xlabel("Actual Final Grade")

    ax.set_ylabel("Predicted Final Grade")

    ax.set_title(
        f"Actual vs Predicted Grades: {model_name}"
    )

    ax.legend()

    fig.tight_layout()

    return fig


# 7. Random Forest feature importance

def get_feature_importance(trained_pipeline):

    preprocessor = trained_pipeline.named_steps[
        "preprocessor"
    ]

    model = trained_pipeline.named_steps[
        "model"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance["Feature"] = (
        importance["Feature"]
        .str.replace(
            "categorical__",
            "",
            regex=False
        )
        .str.replace(
            "numerical__",
            "",
            regex=False
        )
    )

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    return importance


# 8. Feature importance visualization

def create_feature_importance_plot(
    importance,
    top_n=10
):

    top_features = importance.head(
        top_n
    ).sort_values("Importance")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.barh(
        top_features["Feature"],
        top_features["Importance"],
        color="seagreen"
    )

    ax.set_xlabel("Feature Importance")

    ax.set_ylabel("Student Factors")

    ax.set_title(
        f"Top {top_n} Random Forest Features"
    )

    fig.tight_layout()

    return fig


# 9. Residual analysis

def create_residual_plot(
    y_test,
    predictions,
    model_name
):

    residuals = np.asarray(
        y_test
    ) - predictions

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    ax.scatter(
        predictions,
        residuals,
        alpha=0.6,
        color="darkorange"
    )

    ax.axhline(
        y=0,
        color="red",
        linestyle="--"
    )

    ax.set_xlabel("Predicted Final Grade")

    ax.set_ylabel("Residual Error")

    ax.set_title(
        f"Residual Analysis: {model_name}"
    )

    fig.tight_layout()

    return fig