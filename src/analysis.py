import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_correlations(df):
    numeric_df = df.select_dtypes(include="number")

    correlation_matrix = numeric_df.corr()

    grade_correlations = (
        correlation_matrix["G3"]
        .drop("G3")
        .sort_values(ascending=False)
    )

    return correlation_matrix, grade_correlations


def create_correlation_heatmap(df):
    correlation_matrix, _ = calculate_correlations(df)

    fig, ax = plt.subplots(figsize=(14, 10))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Correlation Between Numerical Variables")

    fig.tight_layout()

    return fig


def create_grade_correlation_chart(df):
    _, grade_correlations = calculate_correlations(df)

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = [
        "seagreen" if value >= 0 else "indianred"
        for value in grade_correlations
    ]

    ax.barh(
        grade_correlations.index,
        grade_correlations.values,
        color=colors
    )

    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Pearson Correlation Coefficient")
    ax.set_ylabel("Student Factors")
    ax.set_title("Correlation with Final Grade (G3)")
    ax.invert_yaxis()

    fig.tight_layout()

    return fig