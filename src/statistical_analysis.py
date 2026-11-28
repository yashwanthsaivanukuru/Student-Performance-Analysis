import pandas as pd
import numpy as np
from scipy import stats


# 1. Outlier detection using IQR

def detect_outliers(df):

    results = []

    columns = ["age", "absences", "G1", "G2", "G3"]

    for column in columns:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = df[
            (df[column] < lower_bound) |
            (df[column] > upper_bound)
        ]

        results.append({
            "Variable": column,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower Bound": lower_bound,
            "Upper Bound": upper_bound,
            "Outlier Count": len(outliers),
            "Outlier Percentage": round(
                len(outliers) / len(df) * 100, 2
            )
        })

    return pd.DataFrame(results)


# 2. Group-by and aggregation analysis

def create_group_summary(df, column):

    summary = df.groupby(column)["G3"].agg(
        Student_Count="count",
        Average_Grade="mean",
        Median_Grade="median",
        Standard_Deviation="std",
        Minimum_Grade="min",
        Maximum_Grade="max"
    )

    pass_rates = df.groupby(column)["G3"].apply(
        lambda grades: (grades >= 10).mean() * 100
    )

    summary["Pass_Rate_Percentage"] = pass_rates

    return summary.round(3).reset_index()


def generate_group_analyses(df):

    return {
        "Study Time": create_group_summary(
            df, "studytime"
        ),
        "Previous Failures": create_group_summary(
            df, "failures"
        ),
        "Gender": create_group_summary(
            df, "sex"
        ),
        "School": create_group_summary(
            df, "school"
        ),
        "Internet Access": create_group_summary(
            df, "internet"
        ),
        "Mother's Education": create_group_summary(
            df, "Medu"
        ),
        "Father's Education": create_group_summary(
            df, "Fedu"
        )
    }


# 3. Formal hypothesis testing

def perform_hypothesis_tests(df, alpha=0.05):

    results = []

    def add_result(
        hypothesis,
        test_name,
        null_hypothesis,
        alternative_hypothesis,
        statistic,
        p_value
    ):

        if not np.isfinite(p_value):
            decision = "Test inconclusive"
        elif p_value < alpha:
            decision = "Reject H0"
        else:
            decision = "Fail to reject H0"

        results.append({
            "Hypothesis": hypothesis,
            "Statistical Test": test_name,
            "Null Hypothesis (H0)": null_hypothesis,
            "Alternative Hypothesis (H1)": alternative_hypothesis,
            "Test Statistic": statistic,
            "P-Value": p_value,
            "Significance Level": alpha,
            "Decision": decision
        })

    # Hypothesis 1: Study time and final grades

    study_groups = [
        group["G3"].dropna().values
        for _, group in df.groupby("studytime")
    ]

    statistic, p_value = stats.f_oneway(
        *study_groups
    )

    add_result(
        "H1: Study Time",
        "One-Way ANOVA",
        "Mean final grades are equal across study time groups.",
        "At least one study time group has a different mean final grade.",
        statistic,
        p_value
    )

    # Hypothesis 2: Absences and final grades

    paired_data = df[["absences", "G3"]].dropna()

    statistic, p_value = stats.pearsonr(
        paired_data["absences"],
        paired_data["G3"]
    )

    add_result(
        "H2: Absences",
        "Pearson Correlation Test",
        "There is no linear correlation between absences and final grades.",
        "There is a linear correlation between absences and final grades.",
        statistic,
        p_value
    )

    # Hypothesis 3: Previous failures and final grades

    failure_groups = [
        group["G3"].dropna().values
        for _, group in df.groupby("failures")
    ]

    statistic, p_value = stats.kruskal(
        *failure_groups
    )

    add_result(
        "H3: Previous Failures",
        "Kruskal-Wallis Test",
        "Final grade distributions are equal across failure groups.",
        "At least one failure group has a different final grade distribution.",
        statistic,
        p_value
    )

    # Hypothesis 4: Gender and final grades

    female_grades = df.loc[
        df["sex"] == "F", "G3"
    ].dropna()

    male_grades = df.loc[
        df["sex"] == "M", "G3"
    ].dropna()

    statistic, p_value = stats.ttest_ind(
        female_grades,
        male_grades,
        equal_var=False
    )

    add_result(
        "H4: Gender",
        "Welch's Independent T-Test",
        "Mean final grades are equal between gender groups.",
        "Mean final grades differ between gender groups.",
        statistic,
        p_value
    )

    # Hypothesis 5: Internet access and final grades

    internet_yes = df.loc[
        df["internet"] == "yes", "G3"
    ].dropna()

    internet_no = df.loc[
        df["internet"] == "no", "G3"
    ].dropna()

    statistic, p_value = stats.ttest_ind(
        internet_yes,
        internet_no,
        equal_var=False
    )

    add_result(
        "H5: Internet Access",
        "Welch's Independent T-Test",
        "Mean final grades are equal regardless of internet access.",
        "Mean final grades differ based on internet access.",
        statistic,
        p_value
    )

    return pd.DataFrame(results)


# 4. Numerical verification of AI findings

def verify_dataset_statistics(df):

    return {
        "Total Students": len(df),
        "Average Final Grade": df["G3"].mean(),
        "Pass Rate": (df["G3"] >= 10).mean() * 100,
        "Average Absences": df["absences"].mean(),
        "Study Time Correlation": df["studytime"].corr(df["G3"]),
        "Absences Correlation": df["absences"].corr(df["G3"]),
        "Failures Correlation": df["failures"].corr(df["G3"]),
        "G1 Correlation": df["G1"].corr(df["G3"]),
        "G2 Correlation": df["G2"].corr(df["G3"]),
        "Mother's Education Correlation": df["Medu"].corr(df["G3"]),
        "Father's Education Correlation": df["Fedu"].corr(df["G3"])
    }